"""知识放硬盘，神经元放内存（E-IO v0.9）

想法（来自用户）：内存不该拿来存词汇，而该给"神经元"负责思考：调用、拼接、评估。像人脑：
记忆在别处，皮层负责调取和组合。

  硬盘  DiskKnowledge：所有句子（知识库 sentences + 临时调用区 cache）+ 二字倒排索引（kidx 表）。
        知识再多也只占硬盘，调用时按索引取几十句进内存。
  内存  NeuroCore：固定大小的神经元（--mb，默认 400MB），大小和词汇量无关。
        特征哈希：字 1~3-gram → D 个输入神经元（哈希桶）→ H 个隐藏神经元（tanh）
        三组连接（H×H）：
          调用神经元  A：问题 → 该从硬盘调哪句
          拼接神经元  B：上一句 → 下一句接什么
          评估神经元  V：问题 ↔ 候选，是否贴题、是不是同一个东西
训练数据全从硬盘读：自问自答（关键词→原句）、文章里相邻句子（上一句→下一句）、
同字面不同主题的句子（防语义污染）。对比学习（1 正 + K 负，softmax）。

如实说明：这是一个很小的浅层网络，不是大模型；哈希表那部分本质上仍是"特征 → 向量"，
但它的大小是你定的，知识增加不用变大。保存时只存练过的行，没练过的行由种子重新生成。"""
import os
import random
import re
import time
import zlib

import numpy as np

from .learn import keywords

_CJK = re.compile(r"[\u4e00-\u9fff]")


def _grams2(text):
    t = re.sub(r"\s+", "", text)
    return {t[i:i + 2] for i in range(len(t) - 1)}


# ───────────────────────── 硬盘知识 ─────────────────────────
class DiskKnowledge:
    def __init__(self, store):
        self.store, self.db = store, store.db
        self.db.execute("CREATE TABLE IF NOT EXISTS kidx(gram TEXT, sid INTEGER)")
        self.db.execute("CREATE INDEX IF NOT EXISTS kidx_g ON kidx(gram)")
        self.db.execute("CREATE TABLE IF NOT EXISTS kidx_meta(k TEXT PRIMARY KEY, v INTEGER)")
        self.db.commit()

    def sync(self, log=print):
        """增量建索引：只处理新句子。cache 里的临时知识用负 id。"""
        last = dict(self.db.execute("SELECT k, v FROM kidx_meta").fetchall())
        n = 0
        for name, sql, sign in (("sent", "SELECT id, text FROM sentences WHERE id > ?", 1),
                                ("cache", "SELECT id, text FROM cache WHERE id > ?", -1)):
            mx = last.get(name, 0)
            rows = self.db.execute(sql, (mx,)).fetchall()
            for i, t in rows:
                self.db.executemany("INSERT INTO kidx VALUES (?, ?)", [(g, sign * i) for g in _grams2(t)])
                mx = max(mx, i)
                n += 1
            self.db.execute("INSERT OR REPLACE INTO kidx_meta VALUES (?, ?)", (name, mx))
        self.db.commit()
        if n:
            log(f"[硬盘知识] 新编入索引 {n} 句")
        return n

    def text(self, sid):
        if sid > 0:
            r = self.db.execute("SELECT text, topic, doc_id FROM sentences WHERE id=?", (sid,)).fetchone()
        else:
            r = self.db.execute("SELECT text, topic, NULL FROM cache WHERE id=?", (-sid,)).fetchone()
        return r

    def search(self, query, k=60, terms=None):
        gs = set()
        for w in (terms or keywords(query) or [query]):
            gs |= _grams2(w)
        gs |= _grams2(query) if not gs else set()
        if not gs:
            return []
        q = ",".join("?" * len(gs))
        rows = self.db.execute(f"SELECT sid, COUNT(*) c FROM kidx WHERE gram IN ({q}) GROUP BY sid ORDER BY c DESC LIMIT ?",
                               (*gs, k)).fetchall()
        out = []
        for sid, c in rows:
            r = self.text(sid)
            if r:
                out.append(dict(sid=sid, text=r[0], topic=r[1], doc=r[2], lex=c / len(gs)))
        return out

    def count(self):
        return self.db.execute("SELECT COUNT(DISTINCT sid) FROM kidx").fetchone()[0]


# ───────────────────────── 内存神经元 ─────────────────────────
class NeuroCore:
    HEADS = ("A", "B", "V")   # 调用 / 拼接 / 评估

    def __init__(self, mb=400, H=256, seed=0):
        self.H, self.seed, self.mb = H, seed, mb
        self.D = max(1024, int((mb * 2 ** 20 / 4 - 3 * H * H) // H))
        rng = np.random.default_rng(seed)
        self.E = rng.standard_normal((self.D, H), dtype=np.float32)
        self.E *= 0.01                    # 没练过的神经元几乎不发声（原地乘，不多占一份内存）
        for h in self.HEADS:
            setattr(self, h, (np.eye(H, dtype=np.float32) + rng.standard_normal((H, H), dtype=np.float32) * 0.01))
        self.touched = np.zeros(self.D, bool)
        self.wb = {h: 4.0 for h in self.HEADS}   # 字面相似度（硬盘索引那一路）的权重，也一起学
        self.drop = 0.0
        self.mix = {h: 1.0 for h in self.HEADS}   # 神经元那一路占多少；训练后在验证集上自己定（帮不上就关小）
        self._fc = {}
        self.stats = {}

    @property
    def params(self):
        return self.D * self.H + 3 * self.H * self.H

    MODES = {}           # 试过句尾/句头单独编码：训练命中 79% 但考试掉到 43%（背句子），关掉
    FROZEN = {"B"}   # 拼接：上一句看"句尾"，候选看"句头"（接得上主要看交界处）

    def feats(self, text, mode=None):
        key = (text, mode)
        f = self._fc.get(key)
        if f is None:
            t = re.sub(r"\s+", "", text)[:200]
            s = {t[i:i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)}
            if mode == "tail":     # 句尾 8 个字单独编码（带标记，和普通字组用不同的神经元）
                e = t[-8:]
                s |= {"尾\x00" + e[i:i + n] for n in (1, 2) for i in range(len(e) - n + 1)}
            elif mode == "head":
                e = t[:8]
                s |= {"头\x00" + e[i:i + n] for n in (1, 2) for i in range(len(e) - n + 1)}
            f = np.fromiter((zlib.crc32(g.encode("utf-8")) % self.D for g in s), np.int64, len(s))
            if len(self._fc) < 200000:
                self._fc[key] = f
        return f

    def enc(self, text, mode=None):
        f = self.feats(text, mode)
        if self.drop and len(f) > 4:      # 训练时随机丢掉一部分特征，逼神经元学规律而不是背句子
            f = f[np.random.random(len(f)) > self.drop]
        if len(f) == 0:
            return f, np.zeros(self.H, np.float32), 1.0
        sc = 1.0 / np.sqrt(len(f))
        return f, np.tanh(self.E[f].sum(0) * sc), sc

    def score(self, head, a, cands, base=None):
        """神经元分 + 学到的权重 × 字面分（base 不给就自动算二字相似度）"""
        M = getattr(self, head)
        ma, mc = self.MODES.get(head, (None, None))
        _, ha, _ = self.enc(a, ma)
        hs = np.stack([self.enc(c, mc)[1] for c in cands])
        if base is None:
            base = [_bigram_cos(a, c) for c in cands]
        return self.mix[head] * (hs @ (M.T @ ha)) + self.wb[head] * np.asarray(base, np.float32)

    def neuro_only(self, head, a, cands):
        M = getattr(self, head)
        ma, mc = self.MODES.get(head, (None, None))
        _, ha, _ = self.enc(a, ma)
        return np.stack([self.enc(c, mc)[1] for c in cands]) @ (M.T @ ha)

    # 一步对比学习：a 对 cands（cands[0] 是正例）
    def step(self, head, a, cands, lr=0.05):
        M = getattr(self, head)
        ma, mc = self.MODES.get(head, (None, None))
        fa, ha, sa = self.enc(a, ma)
        encs = [self.enc(c, mc) for c in cands]
        hs = np.stack([e[1] for e in encs])
        Mh = M.T @ ha                          # (H,)
        base = np.asarray([_bigram_cos(a, c) for c in cands], np.float32)
        s = hs @ Mh + self.wb[head] * base
        p = np.exp(s - s.max())
        p /= p.sum()
        g = p.copy()
        g[0] -= 1.0                            # dL/ds
        loss = -np.log(p[0] + 1e-9)
        # 梯度
        gM = np.outer(ha, g @ hs)              # dL/dM = ha (Σ g_i h_i)^T
        gha = M @ (g @ hs)
        ghs = np.outer(g, Mh)
        M -= lr * gM
        self.wb[head] -= lr * float(g @ base)
        if head not in self.FROZEN:     # 拼接只练交界矩阵 B，不动共享的输入神经元（否则会背句子、还拖累调用）
            self._back(fa, ha, sa, gha, lr)
            for (fc, hc, scc), gh in zip(encs, ghs):
                self._back(fc, hc, scc, gh, lr)
        return float(loss), int(np.argmax(s) == 0)

    def _back(self, f, h, sc, gh, lr):
        if len(f) == 0:
            return
        gv = gh * (1 - h * h) * sc
        np.subtract.at(self.E, f, lr * 4 * gv)    # 输入层用大一点的步长（稀疏）
        self.touched[f] = True

    # 只存练过的行
    def save(self, path):
        os.makedirs(path, exist_ok=True)
        idx = np.nonzero(self.touched)[0].astype(np.int64)
        R = self.E[idx]
        scale = (np.abs(R).max(1) / 127.0 + 1e-12).astype(np.float32)   # 每行一个缩放：int8 存，体积约减半
        q = np.clip(np.rint(R / scale[:, None]), -127, 127).astype(np.int8)
        np.savez_compressed(os.path.join(path, "neuro.npz"), idx=idx.astype(np.int32), rows_q=q, scale=scale,
                            A=self.A, B=self.B, V=self.V, wb=np.array([self.wb[h] for h in self.HEADS], np.float32),
                            mix=np.array([self.mix[h] for h in self.HEADS], np.float32),
                            meta=np.array([self.mb, self.H, self.seed, self.D], np.int64))
        import json
        with open(os.path.join(path, "neuro.json"), "w", encoding="utf-8") as fp:
            json.dump(dict(mb=self.mb, H=self.H, D=self.D, params=self.params, trained_rows=int(len(idx)),
                           stats=self.stats), fp, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        z = np.load(os.path.join(path, "neuro.npz"))
        mb, H, seed, D = (int(x) for x in z["meta"])
        n = cls(mb=mb, H=H, seed=seed)
        assert n.D == D
        idx = z["idx"].astype(np.int64)
        if "rows_q" in z:
            n.E[idx] = z["rows_q"].astype(np.float32) * z["scale"][:, None]
        else:   # 旧格式（fp16）
            n.E[idx] = z["rows"].astype(np.float32)
        n.touched[idx] = True
        n.A, n.B, n.V = z["A"].copy(), z["B"].copy(), z["V"].copy()
        if "wb" in z:
            n.wb = dict(zip(cls.HEADS, (float(x) for x in z["wb"])))
        if "mix" in z:
            n.mix = dict(zip(cls.HEADS, (float(x) for x in z["mix"])))
        jp = os.path.join(path, "neuro.json")
        if os.path.exists(jp):
            import json
            with open(jp, encoding="utf-8") as fp:
                n.stats = json.load(fp).get("stats", {})
        return n


# ───────────────────────── 从硬盘造训练题 ─────────────────────────
def _query_of(text, rng):
    kws = keywords(text, max_n=4)
    if kws and rng.random() < 0.7:
        return " ".join(rng.sample(kws, min(len(kws), rng.randint(1, 3))))
    t = re.sub(r"\s+", "", text)
    if len(t) < 6:
        return t
    L = rng.randint(4, min(12, len(t)))
    i = rng.randint(0, len(t) - L)
    return t[i:i + L]


def build_tasks(dk, rng, holdout=0.15, max_sent=20000):
    rows = dk.db.execute("SELECT id, doc_id, topic, text FROM sentences WHERE length(text) >= 8 AND source!='mutation' "
                         "ORDER BY id LIMIT ?", (max_sent,)).fetchall()
    snip_docs = {d for (d,) in dk.db.execute("SELECT id FROM docs WHERE url LIKE 'search:%'")}
    ids = [r[0] for r in rows]
    test_ids = set(rng.sample(ids, int(len(ids) * holdout))) if ids else set()
    by_doc, by_topic = {}, {}
    for r in rows:
        by_doc.setdefault(r[1], []).append(r)
        by_topic.setdefault(r[2], []).append(r)
    # 相邻句对：同一篇文章里前后挨着的句子。搜索摘要拼成的"文章"不算（前后两条来自不同网页，接不上）
    pairs = [(a, b) for doc, d in by_doc.items() if doc is not None and doc not in snip_docs
             for a, b in zip(d, d[1:]) if b[0] - a[0] == 1]
    return rows, test_ids, pairs, by_topic


_NB = {}


def _hard_negs(dk, q, pos_id, k, rng, rows, other_topic_of=None):
    if pos_id not in _NB:      # 每句的"字面邻居"只查一次硬盘
        r = dk.text(pos_id)
        _NB[pos_id] = dk.search(r[0] if r else q, k=40)
    hits = [h for h in _NB[pos_id] if h["sid"] != pos_id]
    rng.shuffle(hits)
    if other_topic_of is not None:
        hits = [h for h in hits if h["topic"] != other_topic_of]
    negs = [h["text"] for h in hits[:k // 2]]
    while len(negs) < k:
        negs.append(rng.choice(rows)[3])
    return negs


def train(store, out, mb=400, H=256, epochs=4, K=12, lr=0.05, seed=0, log=print, time_limit=None):
    rng = random.Random(seed)
    dk = DiskKnowledge(store)
    dk.sync(log)
    rows, test_ids, pairs, by_topic = build_tasks(dk, rng)
    if len(rows) < 20:
        raise SystemExit("[神经元] 硬盘知识太少（< 20 句），先 E-IO local / crawl / search 加资料")
    t0 = time.time()
    nc = NeuroCore.load(out) if os.path.exists(os.path.join(out, "neuro.npz")) else NeuroCore(mb=mb, H=H, seed=seed)
    log(f"[神经元] 内存 {nc.mb}MB：输入神经元 {nc.D:,} × 隐藏 {nc.H} + 调用/拼接/评估 3×{nc.H}²，共 {nc.params:,} 个参数")
    log(f"[神经元] 硬盘知识 {dk.count()} 句；训练句 {len(rows) - len(test_ids)}，留作考试 {len(test_ids)}；相邻句对 {len(pairs)}")
    train_rows = [r for r in rows if r[0] not in test_ids]
    nc.drop = 0.3
    train_pairs = [p for p in pairs if p[0][0] not in test_ids and p[1][0] not in test_ids]
    topics = list(by_topic)
    for ep in range(1, epochs + 1):
        rng.shuffle(train_rows)
        rng.shuffle(train_pairs)
        L = {h: [0, 0, 0] for h in "ABV"}
        per = max(1, round(len(train_pairs) / max(1, len(train_rows)) * 2))   # 拼接和调用/评估交替练，时间上限也公平分

        def splice_step(a, b):
            pool = by_topic[a[2]]
            same = [x[3] for x in rng.sample(pool, min(K + 2, len(pool))) if x[0] not in (a[0], b[0])]
            l, acc = nc.step("B", a[3], [b[3]] + same[:K], lr * 0.4)
            L["B"][0] += l; L["B"][1] += acc; L["B"][2] += 1

        pi = 0
        for r in train_rows:
            for _ in range(per):
                if pi < len(train_pairs):
                    splice_step(*train_pairs[pi])
                    pi += 1
            sid, _, topic, text = r
            q = _query_of(text, rng)
            l, acc = nc.step("A", q, [text] + _hard_negs(dk, q, sid, K, rng, train_rows), lr)
            L["A"][0] += l; L["A"][1] += acc; L["A"][2] += 1
            if len(topics) > 1:
                qv = topic + " " + q
                negs = _hard_negs(dk, q, sid, K, rng, train_rows, other_topic_of=topic)
                l, acc = nc.step("V", qv, [text] + negs, lr)
                L["V"][0] += l; L["V"][1] += acc; L["V"][2] += 1
            if time_limit and time.time() - t0 > time_limit:
                break
        for a, b in train_pairs[pi:]:
            if time_limit and time.time() - t0 > time_limit:
                break
            splice_step(a, b)
        msg = "，".join(f"{n} 损失 {v[0] / max(1, v[2]):.3f} 命中 {v[1] / max(1, v[2]):.0%}"
                       for n, v in zip(("调用", "拼接", "评估"), (L["A"], L["B"], L["V"])) if v[2])
        log(f"[神经元] 第 {ep}/{epochs} 轮（{time.time() - t0:.0f}s）：{msg}")
        if time_limit and time.time() - t0 > time_limit:
            log("[神经元] 到时间上限，停")
            break
    nc.drop = 0.0
    # 验证集（留出句的一半）上挑神经元的分量；考试只用另一半，不偷看
    ids = sorted(test_ids)
    random.Random(seed + 7).shuffle(ids)
    val_ids, exam_ids = set(ids[: len(ids) // 2]), set(ids[len(ids) // 2:])
    nc.mix = calibrate(nc, dk, rows, val_ids, pairs, by_topic, seed)
    log(f"[神经元] 验证集定下的神经元分量：调用 {nc.mix['A']}，拼接 {nc.mix['B']}，评估 {nc.mix['V']}（0 = 这一路帮不上，关掉）")
    test_ids = exam_ids
    nc.stats = dict(trained_at=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1),
                    sentences=len(rows), test=len(test_ids), exam=exam(nc, dk, rows, test_ids, pairs, by_topic, seed))
    nc.save(out)
    log(f"[神经元] 已保存到 {out}/neuro.npz（只存练过的 {int(nc.touched.sum()):,} 行）")
    return nc


# ───────────────────────── 考试：和不用神经元的方法比 ─────────────────────────
def calibrate(nc, dk, rows, val_ids, pairs, by_topic, seed=0):
    best = {}
    for h, key in (("A", "调用 top1"), ("B", "拼接 top1(10选1)"), ("V", "评估 同主题优先")):
        scores = {}
        for m in (0.0, 0.25, 0.5, 1.0):
            nc.mix[h] = m
            r = exam(nc, dk, rows, val_ids, pairs, by_topic, seed + 1, n=80)[key]
            scores[m] = r["字面+神经元"]
        best[h] = max(scores, key=lambda m: (scores[m], -abs(m - 0.5)))
        nc.mix[h] = best[h]
    return best


def _bigram_cos(a, b):
    A, B = _grams2(a), _grams2(b)
    return len(A & B) / (np.sqrt(len(A) * len(B)) + 1e-9)


def exam(nc, dk, rows, test_ids, pairs, by_topic, seed=0, n=150):
    rng = random.Random(seed + 99)
    test = [r for r in rows if r[0] in test_ids][:n]
    res = {}
    # 1) 调用：用留出句的关键词去硬盘调，能不能把原句排第一
    hit = {"字面": 0, "只用神经元": 0, "字面+神经元": 0}
    for sid, _, topic, text in test:
        q = _query_of(text, rng)
        cands = dk.search(q, k=30)
        if not any(c["sid"] == sid for c in cands):
            cands = cands[:29] + [dict(sid=sid, text=text, lex=0.0)]
        ct = [c["text"] for c in cands]
        lex = np.array([_bigram_cos(q, c) for c in ct])
        for name, s in (("字面", lex), ("只用神经元", nc.neuro_only("A", q, ct)), ("字面+神经元", nc.score("A", q, ct))):
            hit[name] += int(cands[int(np.argmax(s))]["sid"] == sid)
    res["调用 top1"] = {k: round(v / max(1, len(test)), 3) for k, v in hit.items()}
    # 2) 拼接：留出的相邻句对，在同主题 10 句里挑真正的下一句
    tp = [p for p in pairs if p[0][0] in test_ids or p[1][0] in test_ids][:n]
    hit = {"字面": 0, "只用神经元": 0, "字面+神经元": 0}
    for a, b in tp:
        others = [x[3] for x in rng.sample(by_topic[a[2]], min(10, len(by_topic[a[2]]))) if x[0] not in (a[0], b[0])][:9]
        cands = [b[3]] + others
        hit["字面"] += int(np.argmax([_bigram_cos(a[3], c) for c in cands]) == 0)
        hit["只用神经元"] += int(np.argmax(nc.neuro_only("B", a[3], cands)) == 0)
        hit["字面+神经元"] += int(np.argmax(nc.score("B", a[3], cands)) == 0)
    res["拼接 top1(10选1)"] = {k: round(v / max(1, len(tp)), 3) for k, v in hit.items()}
    res["拼接 随机水平"] = 0.1
    # 3) 评估：同样字面、不同主题的句子能不能排到后面（防语义污染）
    hit = {"字面": 0, "字面+神经元": 0}
    m = 0
    for sid, _, topic, text in test:
        q = _query_of(text, rng)
        negs = [h["text"] for h in dk.search(q, k=20) if h["topic"] != topic][:5]
        if not negs:
            continue
        m += 1
        cands = [text] + negs
        hit["字面"] += int(np.argmax([_bigram_cos(q, c) for c in cands]) == 0)
        hit["字面+神经元"] += int(np.argmax(nc.score("V", topic + " " + q, cands)) == 0)
    res["评估 同主题优先"] = {k: round(v / max(1, m), 3) for k, v in hit.items()}
    res["评估 题数"] = m
    return res


_CACHE = {}


def load_core(run_dir):
    p = os.path.join(run_dir, "neuro")
    if not os.path.exists(os.path.join(p, "neuro.npz")):
        return None
    k = (p, os.path.getmtime(os.path.join(p, "neuro.npz")))
    if k not in _CACHE:
        _CACHE.clear()
        _CACHE[k] = NeuroCore.load(p)
    return _CACHE[k]
