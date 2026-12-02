"""E-IO 训练 / 演化引擎。

每一代（generation）：
  * 每个智能体在自己的 CPU 进程里工作：从硬盘读知识库和自己的权重，训练若干轮，再写回硬盘；
  * 每道题：从词组池里自选自拼 →（可选）混入随机信息、篡改 → 评审打分（意思 / 可读 / 风格）；
  * 看自己的成功（强化学习），看别人的成功（按差距模仿最好的输出）；
  * 代与代之间：汇总成功档案和差距，落后太多的被淘汰，由最强者的"变异后代"接替；
  * 篡改后得分变高的新句子可以写回知识库（--keep-mutations），成为下一代的"信息"。
"""
import csv
import itertools
import json
import os
import pickle
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .agent import Agent, BOS_ID, EOS_ID
from .judge import Readability, make_judge
from .mutate import mutate
from .guard import Auditor, hack_flags
from .rowstore import PhraseDisk, PhraseIndex
from .text import BOS, EOS, join, units

_CLAUSE_SPLIT = re.compile(r"[，,。；;！!？?\n：:]")
_CJK = re.compile(r"[\u3400-\u9fff]")

DEFAULTS = dict(
    generations=20, gen_epochs=10, agents=3, threshold=0.45, read_threshold=0.5, max_len=12,
    w_meaning=1.0, w_read=0.5, w_style=0.3, clauses=True, max_clauses=1500, clause_bonus=1.0, peer=0.5, grab=0, lr=0.1, judge="ngram", seed=7,
    chunk=2, jieba=False, shape=0.5,
    free=False, wild=0.0, wild_k=30, mutate=0.0, keep_mutations=False,
    focus=None, workers=0, cpu=1.0, max_vocab=3000, max_items=400, max_docs=3000, select=True, pool_cap=300,
    guard=True, holdout=0.12, hack_penalty=0.5, reason_mid=True, mature=0.0, tools=(), save_every=5,
    disk=True, ram_mb=256,
)


# ---------------- 数据来源：jsonl 题目 + 语料文件夹 + 硬盘知识库 ----------------
def load_jsonl(path):
    items = []
    if not path or not os.path.exists(path):
        return items
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            d = json.loads(line)
            items.append({"id": f"d{d.get('id', i)}", "category": d.get("category", "默认"),
                          "prompt": d.get("prompt", ""), "target": d["target"]})
    return items


def load_corpus(corpus_dir):
    corpus = {}
    if corpus_dir and os.path.isdir(corpus_dir):
        for fn in sorted(os.listdir(corpus_dir)):
            if fn.endswith(".txt"):
                with open(os.path.join(corpus_dir, fn), encoding="utf-8") as f:
                    corpus[fn[:-4]] = [l.strip() for l in f if l.strip()]
    return corpus


def self_quiz(sid, text, U, rng_seed=0):
    """把抓来的一句话变成一道"自测题"：题目 = 这句话里随机抽的几个词组，答案 = 原句。"""
    us = U(text)
    r = random.Random(f"{rng_seed}-{sid}")
    k = min(len(us), max(1, len(us) // 4))
    picks = sorted(r.sample(range(len(us)), k)) if us else []
    return " ".join(us[i] for i in picks)


def gather(cfg, data_path, corpus_dir, store_path, topics=None):
    U = lambda t: units(t, cfg["chunk"], cfg["jieba"])
    items = load_jsonl(data_path)
    docs = {}
    for c, lines in load_corpus(corpus_dir).items():
        docs.setdefault(c, []).extend(lines)
    for it in items:
        docs.setdefault(it["category"], []).append(it["target"])
    store_items = []
    if store_path and os.path.exists(store_path):
        from .store import Store
        st = Store(store_path)
        for t in st.topics():
            if topics and t not in topics:
                continue
            rows = st.sentences(t, limit=cfg["max_docs"])
            kws = (cfg.get("focus") or {}).get(t)
            if kws:  # 只学和题目相关的知识（检索），不相关的先放着
                hit = [r for r in rows if any(k in r[1] for k in kws)]
                if len(hit) >= 20:
                    rows = hit
            docs.setdefault(t, []).extend(r[1] for r in rows)
            for sid, text, src in rows:
                # 长句切成短分句当自测题（太长的句子靠拼词组很难拼出来）
                for k, cl in enumerate(c for c in re.split(r"[，,、：:（）()]", text) if 4 <= len(c.strip()) <= 24):
                    cl = cl.strip()
                    store_items.append({"id": f"s{sid}_{k}", "category": t, "prompt": self_quiz(f"{sid}_{k}", cl, U, cfg["seed"]),
                                        "target": cl, "source": src})
        st.close()
    return items, docs, store_items


# ---------------- 世界：词表、类型、词组池 ----------------
class World:
    def __init__(self, docs, prompts, cfg, base_vocab=None, base_cats=None):
        self.cfg = cfg
        self.categories = list(base_cats or [])
        for c in sorted(docs):
            if c not in self.categories:
                self.categories.append(c)
        self.cat_id = {c: i for i, c in enumerate(self.categories)}
        self.vocab = list(base_vocab or [EOS, BOS])
        self.idx = {u: i for i, u in enumerate(self.vocab)}
        freq = {}
        for ds in docs.values():
            for t in ds:
                for u in self.U(t):
                    freq[u] = freq.get(u, 0) + 1
        for p in prompts:
            for u in self.U(p):
                freq[u] = freq.get(u, 0) + 1
        for u, _ in sorted(freq.items(), key=lambda x: -x[1]):
            if len(self.vocab) >= cfg["max_vocab"]:
                break
            if u not in self.idx:
                self.idx[u] = len(self.vocab)
                self.vocab.append(u)
        self.docs = {c: list(docs.get(c, [])) for c in self.categories}
        self.doc_ids = {c: [[self.idx[u] for u in self.U(t) if u in self.idx] for t in ds]
                        for c, ds in self.docs.items()}
        self.pool = {c: np.array([EOS_ID] + sorted({u for d in self.doc_ids[c] for u in d}), dtype=np.int64)
                     for c in self.categories}
        self.all_ids = np.arange(2, len(self.vocab), dtype=np.int64)
        # 倒排索引：词组 -> 出现在哪些资料里（词组池太大时，先按题目找相关资料）
        self.inv = {}
        for c, dl in self.doc_ids.items():
            inv = {}
            for k, d in enumerate(dl):
                for u in set(d):
                    inv.setdefault(u, []).append(k)
            self.inv[c] = inv
        # 完整分句扶上主位：把资料里的完整分句也当成可以直接挑的"大词组"
        self.clause_ids, self.doc_clauses = set(), {c: [[] for _ in ds] for c, ds in self.docs.items()}
        if cfg.get("clauses", True):
            per = max(50, cfg.get("max_clauses", 1500) // max(1, len(self.docs)))
            for c, ds in self.docs.items():
                cnt, where = {}, {}
                for k, t in enumerate(ds):
                    for cl in _CLAUSE_SPLIT.split(t):
                        cl = cl.strip()
                        if 5 <= len(cl) <= 26 and len(_CJK.findall(cl)) >= 0.6 * len(cl):
                            cnt[cl] = cnt.get(cl, 0) + 1
                            where.setdefault(cl, []).append(k)
                for cl, _ in sorted(cnt.items(), key=lambda x: (-x[1], len(x[0])))[:per]:
                    if cl not in self.idx:
                        self.idx[cl] = len(self.vocab)
                        self.vocab.append(cl)
                    i = self.idx[cl]
                    self.clause_ids.add(i)
                    for k in where[cl]:
                        self.doc_clauses[c][k].append(i)
                ids = sorted({i for lst in self.doc_clauses[c] for i in lst})
                if ids:
                    self.pool[c] = np.unique(np.concatenate([self.pool[c], np.array(ids, dtype=np.int64)]))
            self.all_ids = np.arange(2, len(self.vocab), dtype=np.int64)
        self.charset = sorted({ch for u in self.vocab[2:] if len(u) <= 4 for ch in u}) or list("的了是")
        self._prep = None

    def expand(self, us):
        """可读性按小词组算：完整分句拆开再算。"""
        out = []
        for u in us:
            out.extend(self.U(u) if len(u) > 4 and self.idx.get(u) in getattr(self, "clause_ids", ()) else [u])
        return out

    def clause_prior(self, a, bonus):
        """给智能体一个先验：完整分句排在前面（只抬到 bonus，不会重复叠加）。"""
        for c, ci in self.cat_id.items():
            ids = sorted({i for lst in self.doc_clauses.get(c, []) for i in lst})
            if ids and ci < a.theta.shape[0]:
                ids = [i for i in ids if i < a.theta.shape[1]]
                a.theta[ci, ids] = np.maximum(a.theta[ci, ids], bonus)

    def U(self, t):
        return units(t, self.cfg["chunk"], self.cfg["jieba"])

    def prepare(self):
        if self._prep is None:
            texts = [t for ds in self.docs.values() for t in ds]
            self.judge = make_judge(self.cfg["judge"], texts)
            self.readability = Readability([self.U(t) for t in texts])
            self._prep = True
        return self

    def __getstate__(self):
        d = dict(self.__dict__)
        for k in ("judge", "readability"):
            d.pop(k, None)
        d["_prep"] = None
        return d

    def prompt_ids(self, prompt):
        return np.array([self.idx[u] for u in self.U(prompt) if u in self.idx], dtype=np.int64)

    def text(self, seq):
        return join(self.vocab[i] for i in seq)

    def to_disk(self, run_dir):
        """词组表搬到硬盘：内存里只留最近用过的词组。"""
        if isinstance(self.vocab, PhraseDisk):
            return
        self.vocab = PhraseDisk.write(os.path.join(run_dir, "phrases.db"), self.vocab)
        self.idx = PhraseIndex(self.vocab)

    def save(self, run_dir):
        with open(os.path.join(run_dir, "world.pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(run_dir):
        with open(os.path.join(run_dir, "world.pkl"), "rb") as f:
            w = pickle.load(f)
        if isinstance(w.vocab, PhraseDisk):
            w.vocab.relocate(run_dir)        # 模型文件夹搬过地方也能找到词组表
            w.idx = PhraseIndex(w.vocab)
        return w.prepare()


# ---------------- 一道题 ----------------
def episode(w, a, it, cfg, own_c, other_c, mut_cap):
    j = w.judge
    c = it["category"]
    ci = w.cat_id[c]
    pid = w.prompt_ids(it["prompt"])
    tlen = max(len(w.U(it["target"])), 1)
    tv = j.vec(it["target"])
    chosen = None
    pool = w.pool[c]
    if cfg["grab"]:   # 自己抓取信息：自己从该类型的资料里挑几份组成词组池
        n = len(w.doc_ids[c])
        sw = a.src_w.get(ci)
        if sw is None or len(sw) != n:
            sw = np.zeros(n, np.float32) if sw is None else np.resize(sw, n)
            a.src_w[ci] = sw
        cand = a.rng.choice(n, size=min(n, 200), replace=False)
        rel = np.array([j.sim(it["prompt"], w.docs[c][k]) for k in cand])
        l = sw[cand] + a.src_focus * rel
        p = np.exp(l - l.max()); p /= p.sum()
        chosen = a.rng.choice(cand, size=min(cfg["grab"], len(cand)), replace=False, p=p)
        dc = getattr(w, "doc_clauses", {}).get(c) or [[] for _ in w.doc_ids[c]]
        pool = np.array([EOS_ID] + sorted({u for k in chosen for u in w.doc_ids[c][k] + dc[k]}), dtype=np.int64)
    elif len(pool) > cfg["pool_cap"]:   # 信息太多：先按题目检索相关资料，缩小词组池
        hits = {}
        for u in set(pid.tolist()):
            for k in w.inv[c].get(u, ()):
                hits[k] = hits.get(k, 0) + 1
        ranked = sorted(hits, key=lambda k: -hits[k])
        sel = set()
        dc = getattr(w, "doc_clauses", {}).get(c)
        for k in ranked:
            sel.update(w.doc_ids[c][k])
            if dc:
                sel.update(dc[k])
            if len(sel) >= cfg["pool_cap"]:
                break
        if sel:
            pool = np.array([EOS_ID] + sorted(sel), dtype=np.int64)
    if cfg["wild"] > 0 and a.rng.random() < cfg["wild"] and len(w.all_ids):  # 不限制：混入随机信息
        extra = a.rng.choice(w.all_ids, size=min(cfg["wild_k"], len(w.all_ids)), replace=False)
        pool = np.unique(np.concatenate([pool, extra]))
    a.prefetch(pid, np.concatenate([[BOS_ID], pool]))   # CPU 先把这道题要用的联想从硬盘调进内存
    seq, trace = a.generate(ci, pid, pool, cfg["max_len"])
    base_units = [w.vocab[i] for i in seq]

    def score(us):
        txt = join(us)
        v = j.vec(txt)
        meaning = j.cos(v, tv)
        read = w.readability.score(w.expand(us), tlen)
        style = 0.0
        if own_c is not None and other_c is not None:
            style = j.cos(v, own_c) - 0.5 * j.cos(v, other_c)
        reward = cfg["w_meaning"] * meaning + cfg["w_read"] * read + cfg["w_style"] * style
        hack = 0.0
        if cfg.get("guard"):   # 防骗评审：作弊特征直接从奖励里扣
            hack, _ = hack_flags(txt, it["prompt"], it["target"], us)
            reward -= cfg.get("_hp", cfg["hack_penalty"]) * hack
        return dict(text=txt, v=v, meaning=meaning, read=read, style=style, reward=reward, hack=hack)

    base = score(base_units)
    final, event = base, None
    if a.mut > 0:   # 篡改：改字、删字、换位、插入随机、嫁接……看会发生什么
        mus, ops = mutate(base_units, a.mut, a.rng, w.charset, w.vocab)
        if ops:
            final = score(mus)
            delta = final["reward"] - base["reward"]
            a.mut_gain = 0.95 * a.mut_gain + 0.05 * delta
            a.mut = float(np.clip(a.mut * (1.03 if delta > 0 else 0.99), 0.01, mut_cap))
            event = dict(item=it["id"], category=c, target=it["target"], before=base["text"],
                         after=final["text"], ops=ops, before_reward=round(base["reward"], 3),
                         after_reward=round(final["reward"], 3), delta=round(delta, 3))
    ok = final["meaning"] >= cfg["threshold"] and final["read"] >= cfg["read_threshold"] and final["hack"] < 0.25
    if event:
        event["ok"] = bool(ok)
    # 看自己的成功
    adv = final["reward"] - a.baseline[ci]
    a.baseline[ci] = 0.9 * a.baseline[ci] + 0.1 * final["reward"]
    a.adv_var[ci] = 0.95 * a.adv_var[ci] + 0.05 * adv * adv
    nadv = float(np.clip(adv / (float(a.adv_var[ci]) ** 0.5 + 1e-6), -3, 3))
    ushape = [j.cos(j.vec(u), tv) for u in base_units]
    step_adv = [nadv + cfg["shape"] * (x - 0.1) * 5 for x in ushape] + [nadv]
    a.reinforce(ci, pid, pool, trace, step_adv[:len(trace)])
    if chosen is not None:
        a.src_w[ci][chosen] += 0.3 * nadv
    return dict(ok=ok, seq=seq, pool=pool, pid=pid, ci=ci, event=event, **final)


# ---------------- 一个 CPU 进程里的工作 ----------------
_WORLD_CACHE = {}


def _work(job):
    run_dir, name, items, cfg, peer_best, own_texts, other_texts, epochs, gap = job
    cfg = dict(cfg, _hp=(cfg.get("hack_pen_by") or {}).get(name, cfg["hack_penalty"]))
    key = (run_dir, os.path.getmtime(os.path.join(run_dir, "world.pkl")))
    if key not in _WORLD_CACHE:
        _WORLD_CACHE.clear()
        _WORLD_CACHE[key] = World.load(run_dir)        # CPU 从硬盘读知识库
    w = _WORLD_CACHE[key]
    a = Agent.load(os.path.join(run_dir, "agents", f"{name}.npz"), ram_mb=cfg.get("ram_mb", 256) / max(1, cfg["agents"]))
    a.temp = float(np.clip(a.temp * (1.05 if gap > 0.1 else 0.99), 0.6, 1.5))  # 落后就多探索
    mut_cap = 0.9 if cfg["free"] else 0.3
    j = w.judge
    own_c = j.mean([j.vec(t) for t in own_texts]) if own_texts else None
    other_c = j.mean([j.vec(t) for t in other_texts]) if other_texts else None
    best = dict(peer_best)
    new_best, succ, events, per_epoch = {}, [], [], []
    for ep in range(epochs):
        order = list(items)
        a.rng.shuffle(order)
        s = dict(n=0, ok=0, meaning=0.0, read=0.0, style=0.0, reward=0.0)
        for it in order:
            r = episode(w, a, it, cfg, own_c, other_c, mut_cap)
            s["n"] += 1; s["ok"] += r["ok"]
            for k in ("meaning", "read", "style", "reward"):
                s[k] += r[k]
            if r["event"]:
                events.append(r["event"])
            if r["ok"]:
                succ.append(r["text"])
                b = best.get(it["id"])
                if b is None or r["reward"] > b["reward"]:
                    rec = dict(agent=name, reward=float(r["reward"]), seq=[int(x) for x in r["seq"]],
                               text=r["text"], meaning=float(r["meaning"]), read=float(r["read"]))
                    best[it["id"]] = new_best[it["id"]] = rec
            b = best.get(it["id"])   # 看别人的成功：差距越大学得越多
            if b and b["agent"] != name and cfg["peer"] > 0:
                g = b["reward"] - r["reward"]
                if g > 0:
                    a.imitate(r["ci"], r["pid"], r["pool"], b["seq"], cfg["peer"] * min(g, 1.0))
        n = max(s["n"], 1)
        per_epoch.append({k: (s[k] / n if k != "n" else s[k]) for k in s})
    a.save(os.path.join(run_dir, "agents", f"{name}.npz"))  # 写回硬盘
    a.close()
    return dict(name=name, epochs=per_epoch, best=new_best, succ=succ[-80:], events=events, ram=a.ram_stats(),
                mut=a.mut, mut_gain=a.mut_gain, temp=a.temp, lineage=a.lineage)


# ---------------- 训练 / 演化主循环 ----------------
def train(data_path=None, corpus_dir=None, out_dir="runs/eio", store_path=None, topics=None,
          resume=False, log=print, **kw):
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in kw.items() if v is not None})
    if cfg["free"]:
        cfg["wild"] = cfg["wild"] or 0.3
        cfg["mutate"] = cfg["mutate"] or 0.15
    rnd = random.Random(cfg["seed"])
    items, docs, store_items = gather(cfg, data_path, corpus_dir, store_path, topics)
    if not items and not store_items:
        raise SystemExit("没有可训练的数据：先 `eio init` 生成示例数据，或 `eio crawl` 抓一些信息。")
    os.makedirs(os.path.join(out_dir, "agents"), exist_ok=True)
    meta_p = os.path.join(out_dir, "meta.json")
    old = None
    if resume and os.path.exists(meta_p):
        with open(meta_p, encoding="utf-8") as f:
            old = json.load(f)
        ow = World.load(out_dir)
        w = World(docs, [i["prompt"] for i in items], cfg, list(ow.vocab), ow.categories)
        if isinstance(ow.vocab, PhraseDisk):
            ow.vocab.close()
        cfg_keep = {k: old["cfg"][k] for k in ("chunk", "jieba") if k in old["cfg"]}
        cfg.update(cfg_keep)
    else:
        w = World(docs, [i["prompt"] for i in items], cfg)
    w.cfg = cfg
    V, C = len(w.vocab), len(w.categories)
    if cfg["disk"]:
        w.to_disk(out_dir)
    w.save(out_dir)
    names = [f"E-IO-{chr(65 + i)}" for i in range(cfg["agents"])]
    for i, n in enumerate(names):
        p = os.path.join(out_dir, "agents", f"{n}.npz")
        rp = os.path.join(out_dir, "agents", f"{n}.rows.db")
        if old and os.path.exists(p):
            a = Agent.load(p, disk=cfg["disk"])     # 旧的整块模型会自动搬到硬盘
            a.grow(V, C)
            if cfg["mutate"] and a.mut == 0:
                a.mut = cfg["mutate"]
        else:
            from .rowstore import close_all
            close_all(rp)
            for suf in ("", "-wal", "-shm", "-journal"):
                if os.path.exists(rp + suf):
                    os.remove(rp + suf)
            a = Agent(n, V, C, seed=cfg["seed"] + i, temperature=0.8 + 0.25 * i, lr=cfg["lr"], mut=cfg["mutate"],
                      disk=rp if cfg["disk"] else None)
        w.clause_prior(a, cfg["clause_bonus"])
        a.save(p)
        a.close()
    workers = cfg["workers"] or max(1, min(len(names), int(round((os.cpu_count() or 1) * cfg["cpu"]))))
    best = {b["id"]: b for b in (old or {}).get("best", []) if "seq" in b}
    item_info = {}
    succ = {n: [] for n in names}
    history = list((old or {}).get("history", []))
    gen0 = history[-1]["gen"] if history else 0
    gaps = {n: 0.0 for n in names}
    mut_log = open(os.path.join(out_dir, "mutations.jsonl"), "a", encoding="utf-8")
    st = None
    if cfg["keep_mutations"] and store_path:
        from .store import Store
        st = Store(store_path)
    log(f"[E-IO] 题目 {len(items)} + 知识库自测题 {len(store_items)} · 类型 {C} · 词组 {V} · 智能体 {len(names)} · "
        f"CPU 进程 {workers}/{os.cpu_count()} · 评审={cfg['judge']}")
    flags = []
    if cfg["wild"]: flags.append(f"随机信息 {cfg['wild']:.0%}")
    if cfg["mutate"]: flags.append(f"篡改率起点 {cfg['mutate']:.0%}{'（不设限）' if cfg['free'] else ''}")
    if cfg["grab"]: flags.append(f"自己抓取 {cfg['grab']} 份资料")
    if flags:
        log("[E-IO] 开启：" + " · ".join(flags))
    t0 = time.time()
    ex = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        # 这次训练要练的题：全部手写题 + 从知识库里抽一批自测题（每次运行重新抽，循环演化时会换新题）
        rnd = random.Random(cfg["seed"] + gen0)
        sample = rnd.sample(store_items, min(len(store_items), max(0, cfg["max_items"] - len(items))))
        batch = items + sample
        auditor = evolver = None
        holdout = []
        if cfg["guard"] and len(batch) >= 10:   # 留出隐藏考题：智能体永远不在上面训练
            hr = random.Random(cfg["seed"] + 991)
            hold_ids = set(it["id"] for it in hr.sample(batch, max(3, min(40, int(len(batch) * cfg["holdout"])))))
            holdout = [it for it in batch if it["id"] in hold_ids]
            batch = [it for it in batch if it["id"] not in hold_ids]
            w.prepare()
            auditor = Auditor([t for ds in w.docs.values() for t in ds], holdout, seed=cfg["seed"])
            log(f"[E-IO] 防骗评审：留出 {len(holdout)} 道隐藏考题（不参与训练），用另一套意思模型当考官")
        cfg.setdefault("hack_pen_by", {})
        guard_events = []
        unlimited = not cfg["generations"] or cfg["generations"] <= 0
        if unlimited:
            log(f"[E-IO] 轮数不限制：一直练下去。每 {cfg.get('save_every', 5)} 代存一次；按 Ctrl+C 或在 {out_dir} 里放一个 STOP 文件就停（会先存好）。")
        gens = itertools.count(1) if unlimited else range(1, cfg["generations"] + 1)
        for g in gens:
            if os.path.exists(os.path.join(out_dir, "STOP")):
                os.remove(os.path.join(out_dir, "STOP"))
                log("[E-IO] 看到 STOP，停下来存档。")
                break
            if unlimited and g > 1 and (g - 1) % cfg.get("save_every", 5) == 0:
                save_meta(out_dir, cfg, names, best, item_info, history)
            gen = gen0 + g
            for it in batch:
                item_info[it["id"]] = (it["prompt"], it["target"])
            peer = {it["id"]: best[it["id"]] for it in batch if it["id"] in best}
            jobs = []
            for n in names:
                own = succ[n][-60:]
                others = [t for m in names if m != n for t in succ[m][-30:]]
                jobs.append((out_dir, n, batch, cfg, peer, own, others, cfg["gen_epochs"], gaps[n]))
            results = list(ex.map(_work, jobs)) if ex else [_work(jb) for jb in jobs]
            row = {"gen": gen, "epochs": gen * cfg["gen_epochs"]}
            rates = {}
            n_ev = n_up = 0
            for r in results:
                n = r["name"]
                succ[n].extend(r["succ"])
                for k, b in r["best"].items():
                    if k not in best or b["reward"] > best[k]["reward"]:
                        best[k] = b
                for e in r["events"]:
                    e.update(gen=gen, agent=n)
                    mut_log.write(json.dumps(e, ensure_ascii=False) + "\n")
                    n_ev += 1
                    n_up += e["delta"] > 0
                    if st and e["ok"] and e["delta"] > 0:   # 篡改出来、而且更好的句子 → 写回知识库
                        st.add_sentences(e["category"], [e["after"]], source="mutation")
                last = r["epochs"][-1]
                rates[n] = last["ok"]
                row.update({f"{n}_success": round(last["ok"], 3), f"{n}_meaning": round(last["meaning"], 3),
                            f"{n}_read": round(last["read"], 3), f"{n}_style": round(last["style"], 3),
                            f"{n}_mut": round(r["mut"], 3), f"{n}_mut_gain": round(r["mut_gain"], 3)})
            top = max(rates.values())
            parts = []
            for n in names:
                gaps[n] = top - rates[n]
                row[f"{n}_gap"] = round(gaps[n], 3)
                m = next(r for r in results if r["name"] == n)
                s = f"{n[-1]} 成功{rates[n]:.0%} 意思{m['epochs'][-1]['meaning']:.2f} 差距{gaps[n]:+.0%}"
                if cfg["mutate"]:
                    s += f" 篡改{m['mut']:.0%}"
                parts.append(s)
            mut_log.flush()
            exam = {}
            if auditor:   # 隐藏考官考一遍，看谁在骗评审
                ags = {n: Agent.load(os.path.join(out_dir, "agents", f"{n}.npz")) for n in names}
                exam = auditor.exam(w, ags)
                for a_ in ags.values():
                    a_.close()
                parts.append("考官 " + " ".join(f"{n[-1]}{exam[n]['audit']:.2f}" for n in names))
                for n in names:
                    row[f"{n}_audit"] = round(exam[n]["audit"], 3)
                    row[f"{n}_hack"] = round(exam[n]["hack"], 3)
            history.append(row)
            msg = f"第{gen:>3}代 | " + " | ".join(parts)
            if n_ev:
                msg += f" | 篡改 {n_ev} 次，{n_up / n_ev:.0%} 变好"
            log(msg)
            rams = [r.get("ram") for r in results if r.get("ram", {}).get("mode") == "硬盘+缓存"]
            if rams:
                ld = sum(x["W"]["load"] + x["T"]["load"] for x in rams)
                ht = sum(x["W"]["hit"] + x["T"]["hit"] for x in rams)
                log(f"         ↳ 词组联想在硬盘：每个智能体内存缓存 {max(x['cache_mb'] for x in rams):.1f}MB，"
                    f"本代从硬盘调入 {ld} 行，内存命中 {ht / max(1, ht + ld):.0%}")
                row["ram_cache_mb"] = max(x["cache_mb"] for x in rams)
            for n in exam:
                ev = auditor.check(n, exam[n], out_dir, gen, log=log)
                if ev:
                    cfg["hack_pen_by"][n] = min(2.0, cfg["hack_pen_by"].get(n, cfg["hack_penalty"]) * 1.5)
                    guard_events.append(ev)
                    with open(os.path.join(out_dir, "guard.jsonl"), "a", encoding="utf-8") as gf:
                        gf.write(json.dumps(ev, ensure_ascii=False) + "\n")
            flagged = {e["agent"] for e in guard_events if e["gen"] == gen}
            # 成熟一半：智能体 + 自己拼推理，用距离评分演化自己的推理
            if auditor and cfg["reason_mid"] and max(rates.values()) >= cfg["mature"]:  # v0.6 默认 0：没有门槛，第 1 代就推理
                if evolver is None:
                    from .reason import ReasonEvolver
                    log("         ↳ 推理开启（没有门槛）：智能体拼 + 自己拼 + 随机方向迭代，按离目标的距离选")
                    evolver = ReasonEvolver(out_dir, w.docs, auditor, [h["target"] for h in holdout],
                                            cfg["chunk"], cfg["jieba"], seed=cfg["seed"] + gen, log=log)
                lead = max((n for n in names if n not in flagged), key=lambda n: rates[n], default=names[0])
                pa = os.path.join(out_dir, "agents", f"{lead}.npz")
                la = Agent.load(pa)
                tb = random.Random(gen).sample(batch, min(20, len(batch)))
                d, taught = evolver.step(holdout[:10], gen, w, la, tb)
                if taught:
                    la.save(pa)
                row["reason_dist"] = round(d, 4)
            for n in flagged:   # 被判在骗评审的，不能当别人的父母
                rates[n] = -1.0
            # 自然选择：每 3 代，落后太多的被最强者的变异后代取代
            if cfg["select"] and len(names) > 1 and g % 3 == 0 and (unlimited or g < cfg["generations"]):
                lo = min(names, key=lambda n: rates[n])
                hi = max(names, key=lambda n: rates[n])
                if rates[hi] - rates[lo] > 0.25:
                    pa = os.path.join(out_dir, "agents", f"{lo}.npz")
                    weak, strong = Agent.load(pa), Agent.load(os.path.join(out_dir, "agents", f"{hi}.npz"))
                    weak.clone_from(strong)
                    weak.save(pa)
                    succ[lo] = list(succ[hi][-30:])
                    gaps[lo] = 0.0
                    log(f"         ↳ 演化：{lo} 落后 {rates[hi] - rates[lo]:.0%}，被淘汰，由 {hi} 的变异后代接替")
    except KeyboardInterrupt:
        log("[E-IO] 收到停止，存档中……")
    finally:
        if ex:
            ex.shutdown()
        mut_log.close()
        if st:
            st.close()
    log(f"[E-IO] 完成，用时 {time.time() - t0:.1f}s，累计解决 {len(best)} 道题。")
    save_meta(out_dir, cfg, names, best, item_info, history)
    return best, history


def save_meta(out_dir, cfg, names, best, item_info, history):
    agents = []
    for n in names:
        a = Agent.load(os.path.join(out_dir, "agents", f"{n}.npz"))
        agents.append(dict(name=n, temp=a.temp, mut=a.mut, mut_gain=a.mut_gain, lineage=a.lineage))
    bl = []
    for k, b in best.items():
        p, t = item_info.get(k, (b.get("prompt", ""), b.get("target", "")))
        bl.append(dict(id=k, prompt=p, target=t, **{x: y for x, y in b.items() if x not in ("id", "prompt", "target")}))
    meta = dict(version=2, cfg=cfg, agents=agents, best=bl, history=history)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=float)
    if history:
        keys = []
        for r in history:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(out_dir, "history.csv"), "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader(); wr.writerows(history)


# ---------------- 生成 ----------------
_GEN_CACHE = {}
_CJK = re.compile(r"[\u3400-\u9fff]")

def generate(out_dir, category, prompt, n=5, samples=24, agent=None, ref=None, mutate_rate=None):
    key = (out_dir, os.path.getmtime(os.path.join(out_dir, "meta.json")))
    if key not in _GEN_CACHE:   # 只从硬盘读一次，API 反复调用时很快
        _GEN_CACHE.clear()
        with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        _GEN_CACHE[key] = (World.load(out_dir), meta,
                           {ad["name"]: Agent.load(os.path.join(out_dir, "agents", f"{ad['name']}.npz")) for ad in meta["agents"]})
    w, meta, agents = _GEN_CACHE[key]
    if category not in w.cat_id:
        raise SystemExit(f"没有这个类型：{category}。可选：{'、'.join(w.categories)}")
    ci = w.cat_id[category]
    pid = w.prompt_ids(prompt)
    tlen = max(1, round(float(np.mean([len(d) for d in w.doc_ids[category]] or [6]))))
    cand = {}
    for ad in meta["agents"]:
        if agent and ad["name"] != agent:
            continue
        a = agents[ad["name"]]
        rate = a.mut if mutate_rate is None else mutate_rate
        for s in range(samples):
            seq, _ = a.generate(ci, pid, w.pool[category], w.cfg["max_len"], greedy=(s == 0), temp=0.7)
            us = [w.vocab[i] for i in seq]
            ops = []
            if rate > 0 and s > 0:
                us, ops = mutate(us, rate, a.rng, w.charset, w.vocab)
            out = join(us)
            read = w.readability.score(w.expand(us), tlen)
            topical = w.judge.sim(out, prompt)
            meaning = w.judge.sim(out, ref) if ref else None
            score = read + 1.0 * topical + (meaning or 0)
            if _CJK.search(prompt) and len(_CJK.findall(out)) < 2:
                score -= 1.0   # 中文题目却只回了数字 / 英文，降分
            if out not in cand or cand[out]["score"] < score:
                cand[out] = dict(text=out, agent=a.name, score=score, read=read, topical=topical,
                                 meaning=meaning, ops=ops)
    res = sorted(cand.values(), key=lambda d: -d["score"])[:n]
    if "math" in (meta.get("cfg", {}).get("tools") or w.cfg.get("tools") or []):
        from .mathdata import solve
        sv = solve(prompt)
        if sv:   # 计算工具算出来的推理句放第一条；智能体拼的照样列在后面
            out = sv[1]
            res.insert(0, dict(text=out, agent="计算工具", score=9.0, read=w.readability.score(units(out, w.cfg["chunk"]), tlen),
                               topical=w.judge.sim(out, prompt), meaning=w.judge.sim(out, ref) if ref else None, ops=[]))
            res = res[:n]
    return res
