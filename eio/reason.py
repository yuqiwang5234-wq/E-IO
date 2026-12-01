"""推理：看别人怎么说（比如别人怎么评价 Claude）→ 自己拼 → 自己篡改（允许加入别的字）
→ 和原句配比 → 自己找原因：为什么同一种语言、字差不多，意思却开始不一样了。

每个例子的推理链：
 ① 原句（别人的说法）与它的褒贬
 ② 我拼的：和原句比字面 / 意思
 ③ 篡改后：字面变了多少、意思掉了多少
 ④ 找原因：把每一处改动单独撤回，看意思回升多少 → 回升最多的那一处就是"罪魁"
 ⑤ 结论：这一处属于什么（否定词 / 褒贬词 / 转折词 / 内容词），记进硬盘

推理会演化：每次找出的"敏感字"记进知识库 drift 表，意思模型下次给它更高权重，
所以推理越多，它对"改一个字意思就变"越敏感；结论按累计统计重新排。
"""
import difflib
import json
import os
import re

import numpy as np

from .meaning import CONTRAST, NEG_SEED, NEGATORS, POS_SEED, Meaning, surface
from .guard import hack_flags
from .mutate import mutate
from .text import units, join

_CJK = re.compile(r"[\u3400-\u9fff]")


def kind_of(op, a, b, mm):
    """判断这一处改动属于哪类，返回 (类型, 关键字, 说明)。"""
    tag, i1, i2, j1, j2 = op
    x, y = a[i1:i2], b[j1:j2]
    for n in NEGATORS:
        if n in y and n not in x:
            return "否定词", n, f"加进来的「{n}」是否定词，把后面的意思反过来了"
        if n in x and n not in y:
            return "否定词", n, f"原来的否定词「{n}」没了，意思反过来了"
    for c in CONTRAST:
        if c in x or c in y:
            return "转折词", c, f"「{c}」是转折，重点挪到了另一半句"
    ctx_a, ctx_b = a[max(0, i1 - 2):i2 + 2], b[max(0, j1 - 2):j2 + 2]
    strong = lambda w: abs(mm.pol.get(w, 0)) >= 0.45
    for w in sorted(mm.pol, key=len, reverse=True):
        if strong(w) and w in ctx_a and w not in ctx_b:
            return "褒贬词", w, f"把带{'褒' if mm.pol[w] > 0 else '贬'}义的「{w}」弄坏了，态度跟着变"
        if strong(w) and w in ctx_b and w not in ctx_a:
            return "褒贬词", w, f"加进来的「{w}」带{'褒' if mm.pol[w] > 0 else '贬'}义，态度跟着变"
    tok = y or x
    return "内容词", tok, f"「{tok}」是内容词，换了它说的事就偏了"


def _ops(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [op for op in sm.get_opcodes() if op[0] != "equal"]


def _apply_except(a, b, ops, skip):
    """从 a 出发应用除第 skip 个以外的所有改动（= 只撤回那一处）。"""
    out, last = [], 0
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        out.append(a[last:i1])
        out.append(a[i1:i2] if k == skip else b[j1:j2])
        last = i2
    out.append(a[last:])
    return "".join(out)


def describe(op, a, b):
    tag, i1, i2, j1, j2 = op
    x, y = a[i1:i2], b[j1:j2]
    if tag == "replace":
        return f"把「{x}」改成「{y}」", y or x
    if tag == "insert":
        return f"加了「{y}」", y
    return f"删了「{x}」", x


class Reasoner:
    def __init__(self, store, topic, run=None, chunk=2, jieba=False, embed=None, log=print):
        self.store, self.topic, self.run, self.log = store, topic, run, log
        self.chunk, self.jieba = chunk, jieba
        sents = [r[1] for r in store.sentences(topic)]
        others = [r[1] for t in store.topics() if t != topic for r in store.sentences(t, limit=500)]
        self.mm = Meaning(sents + others, embed=embed)
        for d in store.drift(topic):  # 以前推理学到的敏感度
            self.mm.weight[d["token"]] = min(3.0, 1 + 3 * max(0.0, d["drop"]))
        self.sents = sents
        # 篡改可以加入"别的字"：从所有知识里按出现频率抽（常用字、常用词组更容易被加进来）
        from collections import Counter
        cc = Counter(c for s in sents + others for c in s if _CJK.match(c))
        self.charset = [c for c, k in cc.most_common(1500) for _ in range(min(k, 40))] or list("的了是不")
        uc = Counter(u for s in sents[:1500] for u in units(s, chunk, jieba) if _CJK.search(u))
        self.vocab = ["<s>", "</s>"] + [u for u, k in uc.most_common(3000) for _ in range(min(k, 20))]
        self.rng = np.random.default_rng(7)

    def pick(self, n, must=None):
        cand = []
        for s in self.sents:
            if not (8 <= len(s) <= 45) or len(_CJK.findall(s)) < len(s) * 0.4:
                continue
            if must and not any(m.lower() in s.lower() for m in must):
                continue
            p, _ = self.mm.polarity(s)
            cand.append((abs(p), s))
        cand.sort(key=lambda x: -x[0])  # 优先选有态度（褒贬明显）的评价句
        return [s for _, s in cand[:n]]

    def self_assemble(self, orig, extra=40):
        """按意思自拼：候选词组 = 原句的词组 + 知识库里相关句子的词组；
        一次加一个，挑让"和原句意思更像"涨得最多的那个，涨不动就停。"""
        own_units = units(orig, self.chunk, self.jieba)
        rel = self.store.search([u for u in own_units if len(u) >= 2][:6], topic=self.topic, limit=20)
        pool = list(dict.fromkeys(own_units + [u for r in rel for u in units(r[1] if isinstance(r, (list, tuple)) else str(r), self.chunk, self.jieba)][:extra]))
        seq, best = [], 0.0
        for _ in range(len(own_units) + 2):
            cand = None
            for u in pool:
                if u in seq:
                    continue
                if u not in own_units:   # 防骗评审：原句外的词最多占 20%，单独的褒贬字不准拿来凑分
                    if u in POS_SEED or u in NEG_SEED or (sum(1 for x in seq if x not in own_units) + 1) > 0.2 * (len(seq) + 1):
                        continue
                # 只试两种位置：接在后面，或按它在原句里的位置插进去
                pos = len(seq)
                if u in own_units:
                    k = own_units.index(u)
                    pos = sum(1 for x in seq if x in own_units and own_units.index(x) < k)
                t = seq[:pos] + [u] + seq[pos:]
                sc = self.mm.sim(orig, join(t)) - 0.01 * len(t)
                if cand is None or sc > cand[0]:
                    cand = (sc, t)
            if not cand or cand[0] <= best + 0.003:
                break
            best, seq = cand
        return join(seq) or orig

    def assemble(self, orig):
        """① 自己拼：先让训练好的智能体以原句为题拼；拼得意思太远（<0.6）或太短就改用"按意思自拼"。"""
        if self.run and os.path.exists(os.path.join(self.run, "meta.json")):
            try:
                from .trainer import generate
                r = generate(self.run, self.topic, orig, n=1, ref=orig, mutate_rate=0.0)
                if r and r[0]["text"]:   # v0.6：没有门槛，智能体拼什么都先用；再和"按意思自拼"比，谁近用谁
                    own = self.self_assemble(orig)
                    if self.mm.sim(orig, own) > self.mm.sim(orig, r[0]["text"]):
                        return own, "按意思自拼"
                    return r[0]["text"], r[0]["agent"]
            except SystemExit:
                pass
            except Exception:
                pass
        return self.self_assemble(orig), "按意思自拼"

    def one(self, orig, variants=24, rate=0.3, learn=True):
        own, agent = self.assemble(orig)
        base = self.mm.compare(orig, own)
        tries = []
        for _ in range(variants):
            mus, used = mutate(units(own, self.chunk, self.jieba), rate, self.rng, self.charset, self.vocab)
            v = join(mus)
            if not v or v == own:
                continue
            c = self.mm.compare(orig, v)
            c.update(text=v, ops=used, change=1 - surface(own, v), drop=base["meaning"] - c["meaning"])
            tries.append(c)
        if not tries:
            return None
        worst = max(tries, key=lambda c: c["drop"] - c["change"])  # 改得少、意思掉得多 = 最值得推理
        ops = _ops(own, worst["text"])
        blame = []
        for k, op in enumerate(ops):
            back = _apply_except(own, worst["text"], ops, k)
            rec = self.mm.sim(orig, back) - worst["meaning"]
            desc, _ = describe(op, own, worst["text"])
            kind, tok, note = kind_of(op, own, worst["text"], self.mm)
            blame.append(dict(desc=desc, token=tok, kind=kind, note=note, recover=rec))
        blame.sort(key=lambda b: -b["recover"])
        top = blame[0] if blame else None
        flip = base["pol_orig"] * worst["pol_new"] < 0 and abs(base["pol_orig"] - worst["pol_new"]) > 0.4
        same_lang = worst["change"] <= 0.3
        if worst["drop"] > 0.12 and same_lang:
            verdict = "字面几乎一样，意思开始不一样了"
        elif worst["drop"] > 0.12:
            verdict = "改得多，意思也跑了"
        elif worst["change"] > 0.3:
            verdict = "换了说法，意思基本没变"
        else:
            verdict = "小改动，意思没变"
        kind = top["kind"] if top else ""
        why = []
        if top and top["recover"] > 0.02:
            why.append(f"主要是{top['desc']}：单独撤回这一处，意思能回升 {top['recover']:.2f}")
            why.append(top["note"])
        if flip:
            why.append(f"褒贬从 {base['pol_orig']:+.2f} 变成 {worst['pol_new']:+.2f}，态度反了")
        if not why:
            why.append("没有哪一处单独起决定作用，是多处小改动叠起来的")
        if learn and top and top["recover"] > 0.02:
            self.store.drift_add(self.topic, top["token"], top["recover"], flip, kind)
            self.mm.weight[top["token"]] = min(3.0, self.mm.weight[top["token"]] + top["recover"])
        return dict(orig=orig, own=own, agent=agent, own_surface=base["surface"], own_meaning=base["meaning"],
                    pol_orig=base["pol_orig"], tampered=worst["text"], ops=worst["ops"],
                    change=worst["change"], meaning_after=worst["meaning"], drop=worst["drop"],
                    pol_new=worst["pol_new"], verdict=verdict, why=why, blame=blame[:3], kind=kind)

    def run_all(self, n=10, must=None, variants=24, rate=0.3, out=None):
        cases = []
        for i, s in enumerate(self.pick(n, must), 1):
            c = self.one(s, variants, rate)
            if not c:
                continue
            cases.append(c)
            self.log(f"\n[推理 {i}] ① 原句：{c['orig']}   （褒贬 {c['pol_orig']:+.2f}）")
            self.log(f"         ② 我拼的：{c['own']}   （{c['agent']}；和原句 字面 {c['own_surface']:.2f} · 意思 {c['own_meaning']:.2f}）")
            self.log(f"         ③ 篡改后：{c['tampered']}   （{'/'.join(c['ops'])}；字面只变了 {c['change']:.0%} · "
                     f"意思 {c['own_meaning']:.2f}→{c['meaning_after']:.2f}）")
            self.log(f"         ④ 为什么：{'；'.join(c['why'])}")
            self.log(f"         ⑤ 判断：{c['verdict']}")
        self.store.db.commit()
        concl = self.conclusions()
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "a", encoding="utf-8") as f:
                for c in cases:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
        return cases, concl

    def conclusions(self, top=8):
        """把累计的推理结果总结成规律（会随推理次数演化）。"""
        rows = [d for d in self.store.drift(self.topic) if d["n"] >= 1]
        rows.sort(key=lambda d: -(d["drop"] * min(d["n"], 5)))
        lines = []
        by_kind = {}
        for d in rows:
            by_kind.setdefault(d["kind"], []).append(d)
        def avg_of(ds):
            return sum(d["drop"] * d["n"] for d in ds) / max(1, sum(d["n"] for d in ds))
        for k, ds in sorted(by_kind.items(), key=lambda x: -avg_of(x[1])):  # 最伤意思的类型排前面
            n = sum(d["n"] for d in ds)
            avg = sum(d["drop"] * d["n"] for d in ds) / n
            fl = sum(d["flips"] for d in ds)
            ex = "、".join(f"「{d['token']}」" for d in ds[:4])
            lines.append(f"{k}：出事 {n} 次，平均让意思掉 {avg:.2f}，其中 {fl} 次褒贬反了。例如 {ex}")
        return dict(rules=lines, tokens=rows[:top])


# ---------------- 训练中途：智能体 + 自己拼推理 + 距离评分 + 演化自己的推理 ----------------
DEFAULT_PARAMS = dict(k_docs=6, w_know=0.6, w_ctx=0.65, step_pen=0.01, min_gain=0.003, max_units=10, keep_agent=0.5)


def refine(prompt, start, docs, mm, P, chunk=2, jieba=False):
    """自己拼推理（看不到答案）：
    1. 按题目找最相关的几句资料（"知识说这类答案长什么样"）；
    2. 从智能体自己拼的词组出发，候选 = 它的词组 + 资料里的词组；
    3. 一个个挑，让"像资料里的答案（w_know）+ 贴题（1-w_know）"涨得最多；涨不动就停。
    返回 (句子, 推理步骤)。"""
    old = mm.w_ctx
    mm.w_ctx = P["w_ctx"]
    try:
        if len(docs) > 300:
            docs = docs[:: max(1, len(docs) // 300)]
        ranked = sorted(docs, key=lambda d: -mm.sim(prompt, d))[: int(P["k_docs"])]
        start = list(dict.fromkeys(start))
        pool = list(dict.fromkeys(start + [u for d in ranked for u in units(d, chunk, jieba)]))[:50]

        def obj(t):
            txt = join(t)
            know = max((mm.sim(d, txt) for d in ranked), default=0.0)
            return P["w_know"] * know + (1 - P["w_know"]) * mm.sim(prompt, txt) - P["step_pen"] * len(t)

        seq = [u for k, u in enumerate(start) if k < len(start) * P["keep_agent"] + 1]   # 保留智能体拼的一部分
        best = obj(seq) if seq else 0.0
        steps = [f"保留智能体的「{join(seq)}」"] if seq else []
        for _ in range(int(P["max_units"])):
            cand = None
            for u in pool:
                if u in seq:
                    continue
                for pos in {0, len(seq)}:
                    t = seq[:pos] + [u] + seq[pos:]
                    sc = obj(t)
                    if cand is None or sc > cand[0]:
                        cand = (sc, t, u)
            if not cand or cand[0] <= best + P["min_gain"]:
                break
            best, seq = cand[0], cand[1]
            steps.append(f"+「{cand[2]}」")
        return join(seq), steps
    finally:
        mm.w_ctx = old


def wander(start_pool, dist, rng, iters=40, temp=0.02, max_units=10):
    """随机方向推理：
    1. 从资料里随便抽 2~4 个词组当起点（随便一个方向）；
    2. 每一步随机改一下：加一个 / 换一个 / 删一个 / 换顺序；
    3. 量一次"离目标多远"（dist），变近就留下，变远偶尔也留（温度 temp，避免卡死）；
    4. 记下每一步的距离，返回最近的那一句。"""
    pool = list(dict.fromkeys(u for u in start_pool if u))
    if not pool:
        return "", 1.0, 1.0, []
    k = int(rng.integers(2, min(4, len(pool)) + 1)) if len(pool) >= 2 else 1
    cur = [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
    dc = dist(join(cur))
    d0, best, bestd, path = dc, list(cur), dc, [round(dc, 3)]
    for _ in range(iters):
        t = list(cur)
        op = int(rng.integers(4))
        if op == 0 and len(t) < max_units:
            t.insert(int(rng.integers(len(t) + 1)), pool[int(rng.integers(len(pool)))])
        elif op == 1 and t:
            t[int(rng.integers(len(t)))] = pool[int(rng.integers(len(pool)))]
        elif op == 2 and len(t) > 1:
            t.pop(int(rng.integers(len(t))))
        elif len(t) > 1:
            i, j = rng.choice(len(t), size=2, replace=False)
            t[i], t[j] = t[j], t[i]
        t = list(dict.fromkeys(t))
        d = dist(join(t))
        if d < dc or rng.random() < np.exp(-(d - dc) / max(temp, 1e-6)) * 0.1:
            cur, dc = t, d
            if d < bestd:
                best, bestd = list(t), d
                path.append(round(d, 3))
    return join(best), d0, bestd, path


class ReasonEvolver:
    """模型成熟一半后启动：
    - 智能体先拼 → 推理在它基础上自己拼（看不到答案）；
    - 隐藏考官按"离目标还有多远"打距离分（推理看不到答案，考官看得到）；
    - 推理参数随机变一点，"开发题"距离变小才留下；再到"验证题"复查，开发题变好、验证题变差 = 在骗考官，不采纳；
    - 训练题上，推理拼得比智能体好的，让智能体模仿（推理教智能体）。"""

    def __init__(self, out_dir, docs, auditor, hidden_targets, chunk=2, jieba=False, seed=0, log=print):
        self.path = os.path.join(out_dir, "reason_params.json")
        self.P = dict(DEFAULT_PARAMS)
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.P.update(json.load(f).get("params", {}))
        hid = [t for t in hidden_targets if t]
        # 推理能翻的资料里去掉隐藏考题的答案，防止"偷看答案"
        self.docs = {c: [d for d in ds if not any(h in d for h in hid)] for c, ds in docs.items()}
        self.auditor, self.chunk, self.jieba, self.log = auditor, chunk, jieba, log
        self.mm = Meaning([d for ds in self.docs.values() for d in ds][:4000])   # 推理用自己的意思模型，和考官分开
        self.rng = np.random.default_rng(seed)
        self.trace = []
        self.est_gap, self.wander_log = [], []

    def _estimator(self, prompt, docs, P):
        """智能体自己估计"离答案多近"（看不到答案）：像资料里相关的句子 + 贴题。"""
        if len(docs) > 300:
            docs = docs[:: max(1, len(docs) // 300)]
        ranked = sorted(docs, key=lambda d: -self.mm.sim(prompt, d))[: int(P["k_docs"])]

        def est(t):
            if not t:
                return 0.0
            know = max((self.mm.sim(d, t) for d in ranked), default=0.0)
            return P["w_know"] * know + (1 - P["w_know"]) * self.mm.sim(prompt, t)
        return est

    def _pool(self, prompt, us, docs):
        if len(docs) > 300:
            docs = docs[:: max(1, len(docs) // 300)]
        near = sorted(docs, key=lambda d: -self.mm.sim(prompt, d))[:4]
        rnd = [docs[int(i)] for i in self.rng.integers(0, len(docs), size=min(3, len(docs)))] if docs else []
        return list(us) + [u for d in near + rnd for u in units(d, self.chunk, self.jieba)]

    def _agent_units(self, w, a, it):
        c = it["category"]
        seq, _ = a.generate(w.cat_id[c], w.prompt_ids(it["prompt"]), w.pool[c], w.cfg["max_len"], greedy=True)
        return [w.vocab[i] for i in seq]

    def distance(self, items, P, w, a):
        raw_d, ds, ex = [], [], []
        for it in items:
            docs = self.docs.get(it["category"]) or []
            if not docs or it["category"] not in w.cat_id:
                continue
            us = self._agent_units(w, a, it)
            raw, _ = self.auditor.score(join(us), it["prompt"], it["target"], us)
            out, steps = refine(it["prompt"], us, docs, self.mm, P, self.chunk, self.jieba)
            # 看不到答案时：随机方向出发，用"自己估计的距离"迭代；最后三条候选里挑自己估计最近的
            est = self._estimator(it["prompt"], docs, P)
            wout, _, _, _ = wander(self._pool(it["prompt"], us, docs), lambda t: 1 - est(t), self.rng, iters=25)
            cands = [(join(us), "智能体"), (out, "自己拼"), (wout, "随机方向")]
            out, how = max(cands, key=lambda c: est(c[0]) if c[0] else -1)
            steps = [f"自己选：{how}（自估距离 {1 - est(out):.2f}）"] + (steps if how == "自己拼" else [])
            sc, flags = self.auditor.score(out, it["prompt"], it["target"])
            self.est_gap.append(abs((1 - est(out)) - (1 - sc)))
            raw_d.append(1 - raw)
            ds.append(1 - sc)
            if len(ex) < 2:
                ex.append(dict(prompt=it["prompt"][:30], agent=join(us), out=out, steps=steps[:6],
                               dist=round(1 - sc, 3), agent_dist=round(1 - raw, 3), flags=flags))
        m = lambda x: float(np.mean(x)) if x else 1.0
        return m(ds), m(raw_d), ex

    def teach(self, w, a, items):
        """训练题上：推理拼的比智能体自己拼的离目标近（这里用训练评审），就让智能体模仿。"""
        n = 0
        for it in items:
            docs = self.docs.get(it["category"]) or []
            if not docs or it["category"] not in w.cat_id:
                continue
            us = self._agent_units(w, a, it)
            out, _ = refine(it["prompt"], us, docs, self.mm, self.P, self.chunk, self.jieba)
            # 训练题能看到答案：从随机方向出发，每步量"离目标多远"，迭代变近
            pool = self._pool(it["prompt"], us, docs) + units(it["prompt"], self.chunk, self.jieba)
            pool = [u for u in pool if u in w.idx]
            wout, d0, d1, path = wander(pool, lambda t: 1 - w.judge.sim(t, it["target"]), self.rng, iters=40)
            self.wander_log.append((d0, d1, len(path) - 1))
            if wout and w.judge.sim(wout, it["target"]) > w.judge.sim(out, it["target"]):
                out = wout
            ids = [w.idx[u] for u in units(out, self.chunk, self.jieba) if u in w.idx]
            if not ids or w.judge.sim(out, it["target"]) <= w.judge.sim(join(us), it["target"]) + 0.03:
                continue
            if hack_flags(out, it["prompt"], it["target"])[0] > 0:
                continue
            try:   # 随机方向拼出来的必须还能读，否则不教（防止教会它碎片）
                if w.readability.score(w.expand(units(out, self.chunk, self.jieba)), len(it["target"])) < 0.45:
                    continue
            except Exception:
                pass
            c = it["category"]
            pool = np.unique(np.concatenate([w.pool[c], np.array(ids + [0], dtype=np.int64)]))
            a.imitate(w.cat_id[c], w.prompt_ids(it["prompt"]), pool, ids, 0.3)
            n += 1
        return n

    def step(self, holdout, gen, w, a, train_items=(), tries=3):
        half = max(1, len(holdout) // 2)
        dev, test = holdout[:half], holdout[half:] or holdout[:half]
        d0, _, _ = self.distance(dev, self.P, w, a)
        t0, raw0, ex0 = self.distance(test, self.P, w, a)
        best, bestd = self.P, d0
        for _ in range(tries):
            Q = dict(best)
            k = list(DEFAULT_PARAMS)[int(self.rng.integers(len(DEFAULT_PARAMS)))]
            if k in ("k_docs", "max_units"):
                Q[k] = int(max(2, Q[k] + self.rng.choice([-2, -1, 1, 2])))
            else:
                Q[k] = float(max(0.0, Q[k] * float(np.exp(self.rng.normal(0, 0.3)))))
                if k in ("w_ctx", "w_know", "keep_agent"):
                    Q[k] = min(Q[k], 1.0)
            d, _, _ = self.distance(dev, Q, w, a)
            if d < bestd - 1e-4:
                best, bestd = Q, d
        msg = f"         ↳ 推理：离目标距离 智能体自己 {raw0:.3f} → 加推理 {t0:.3f}"
        if best is not self.P:
            t1, raw1, ex1 = self.distance(test, best, w, a)
            if t1 <= t0 + 1e-4:
                self.P = best
                msg += f" → 演化后 {t1:.3f}（开发题、验证题都变近，采纳新推理方式）"
                t0, ex0 = t1, ex1
            else:
                msg += f"（新推理开发题变近 {d0:.3f}→{bestd:.3f}，验证题却变远 {t0:.3f}→{t1:.3f}：像在骗考官，不采纳）"
        self.wander_log = []
        taught = self.teach(w, a, list(train_items)[:20]) if train_items else 0
        if self.wander_log:
            a0 = float(np.mean([x[0] for x in self.wander_log]))
            a1 = float(np.mean([x[1] for x in self.wander_log]))
            st = float(np.mean([x[2] for x in self.wander_log]))
            msg += f"；随机方向出发 距离 {a0:.2f}→{a1:.2f}（平均变近 {st:.1f} 步）"
        if self.est_gap:
            msg += f"；自估距离误差 {float(np.mean(self.est_gap[-20:])):.2f}"
        if taught:
            msg += f"；推理教会智能体 {taught} 题"
        self.log(msg)
        if ex0:
            e = ex0[0]
            self.log(f"           例：题「{e['prompt']}」 智能体「{e['agent']}」→ 推理「{e['out']}」 距离 {e['agent_dist']:.2f}→{e['dist']:.2f}")
        self.trace.append(dict(gen=gen, dist=round(t0, 4), agent_dist=round(raw0, 4), params=self.P, examples=ex0))
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(dict(params=self.P, trace=self.trace[-50:]), f, ensure_ascii=False, indent=1)
        return t0, taught
