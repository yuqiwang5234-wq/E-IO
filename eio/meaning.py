"""意思模型：把"字面像不像"和"意思像不像"分开算。

- 字面相似 surface：逐字比对（difflib），只看用了哪些字、顺序对不对。
- 意思相似 meaning：
  1. 语境向量：从知识库句子里统计"哪些字/词常一起出现"（PPMI + SVD，纯 numpy），
     句子的意思 = 词向量按重要度加权平均。同义换说法仍然靠得近。
  2. 褒贬倾向：从少量种子词（好/强/差/慢…）出发，按知识库里的共现自己扩展出褒贬词表；
     遇到否定词（不/没/无/非…）会翻转后面几个字的褒贬；"但/却/然而"后面那半句更重要。
  3. 敏感词权重：推理时发现"改一个字意思就大变"的字，会被记下来，权重调高（越推理越敏感）。
- 装了 sentence-transformers 时，语境部分可以换成它（EmbeddingJudge）。
"""
import difflib
import math
import re
from collections import Counter, defaultdict

import numpy as np

POS_SEED = ["好", "强", "优秀", "出色", "准确", "安全", "稳定", "聪明", "流畅", "严谨", "喜欢", "推荐", "满意",
            "厉害", "领先", "清晰", "可靠", "高效", "便宜", "免费", "友好", "细致", "擅长", "优势", "优点", "靠谱"]
NEG_SEED = ["差", "弱", "糟", "错误", "危险", "慢", "贵", "限制", "封号", "抱怨", "不满", "失望", "垃圾", "缺点", "崩溃", "拒绝", "排斥", "敌视", "幻觉", "偏见", "风险", "麻烦", "难用", "卡顿", "耗尽", "遗漏", "不足"]
NEGATORS = ["并非", "不是", "没有", "难以", "无法", "不", "没", "无", "非", "未", "别", "莫"]
CONTRAST = ["但是", "然而", "不过", "可是", "但", "却"]
_CJK = re.compile(r"[\u3400-\u9fff]")
NOT_POL = {"差异", "差距", "差别", "好像", "只好", "正好", "好几", "强调", "强制", "勉强", "慢慢", "不同", "无论", "无需", "非常", "未来", "并且"}


def toks(s):
    """字 + 相邻两字。英文单词整体算一个。"""
    s = s.lower()
    out = re.findall(r"[a-z][a-z0-9\-\.]+", s)
    cs = _CJK.findall(s)
    out += cs + [a + b for a, b in zip(cs, cs[1:])]
    return out


def surface(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


class Meaning:
    def __init__(self, sentences, dim=48, min_count=2, embed=None, max_vocab=2500):
        self.embed = embed
        cnt = Counter()
        docs = [toks(s) for s in sentences]
        for d in docs:
            cnt.update(set(d))
        self.vocab = [t for t, c in cnt.most_common(max_vocab) if c >= min_count]
        self.idx = {t: i for i, t in enumerate(self.vocab)}
        n = max(1, len(docs))
        self.idf = {t: math.log((n + 1) / (cnt[t] + 1)) + 1 for t in self.vocab}
        self.weight = defaultdict(lambda: 1.0)  # 推理学到的敏感度
        self.w_ctx = 0.65                       # 语境 vs 褒贬 的比重（推理会自己演化它）
        self.V = self._vectors(docs, dim) if self.vocab else None
        self.pol = self._polarity(docs, cnt)

    def _vectors(self, docs, dim):
        V = len(self.vocab)
        M = np.zeros((V, V), dtype=np.float32)
        for d in docs:
            ids = sorted({self.idx[t] for t in d if t in self.idx})
            if len(ids) > 60:
                ids = ids[:60]
            for i in ids:
                M[i, ids] += 1
        np.fill_diagonal(M, 0)
        tot = M.sum() + 1e-9
        r = M.sum(1, keepdims=True) + 1e-9
        c = M.sum(0, keepdims=True) + 1e-9
        M *= tot                      # 原地算 PPMI，少占内存
        M /= r
        M /= c
        M += 1e-9
        np.log(M, out=M)
        np.maximum(M, 0, out=M)
        P = M
        k = min(dim, V - 1) if V > 2 else 1
        try:
            # 只要前 k 维：随机投影求近似 SVD（v0.10，内存从 ~500MB 降到几十 MB）
            rng = np.random.default_rng(0)
            Y = P @ rng.standard_normal((V, min(V, k + 16))).astype(np.float32)
            for _ in range(3):
                Y, _ = np.linalg.qr(Y)
                Y = P @ (P.T @ Y)
            Q, _ = np.linalg.qr(Y)
            Ub, S, _ = np.linalg.svd(Q.T @ P, full_matrices=False)
            U = Q @ Ub
            E = U[:, :k] * np.sqrt(S[:k])
        except Exception:
            E = np.random.default_rng(0).normal(size=(V, k)).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        return E

    def _polarity(self, docs, cnt):
        """种子词 + 共现扩展：和褒义种子一起出现得多 → 偏褒，反之偏贬。"""
        pol = {w: 1.0 for w in POS_SEED}
        pol.update({w: -1.0 for w in NEG_SEED})
        pos_df, neg_df, co_p, co_n = 0, 0, Counter(), Counter()
        for d in docs:
            s = set(d)
            hp, hn = any(w in s for w in POS_SEED), any(w in s for w in NEG_SEED)
            pos_df += hp
            neg_df += hn
            for t in s:
                if hp:
                    co_p[t] += 1
                if hn:
                    co_n[t] += 1
        for t in self.vocab:
            if t in pol or len(t) < 2 or cnt[t] < 4 or t[0] in "的了是和在与及或也都就" or t[-1] in "的了是和在与":
                continue
            a = (co_p[t] + 0.5) / (pos_df + 1)
            b = (co_n[t] + 0.5) / (neg_df + 1)
            v = math.log(a / b)
            if abs(v) > 0.7:
                pol[t] = max(-0.6, min(0.6, v / 3))
        return pol

    # ---------- 句子 ----------
    def vec(self, s):
        if self.embed is not None:
            return self.embed.vec(s)
        if self.V is None:
            return None
        acc, w = np.zeros(self.V.shape[1]), 0.0
        for t in toks(s):
            i = self.idx.get(t)
            if i is None:
                continue
            ww = self.idf[t] * self.weight[t]
            acc += ww * self.V[i]
            w += ww
        return acc / w if w else None

    def polarity(self, s):
        """返回 (褒贬分 -1..1, 命中的词)。否定词翻转后面 4 个字；转折词后面的半句权重 ×2。"""
        s2 = s.lower()
        score, hits, i = 0.0, [], 0
        flip_until, boost = -1, 1.0
        while i < len(s2):
            hit = None
            for w in CONTRAST:
                if s2.startswith(w, i):
                    boost, hit = 2.0, w
                    break
            if hit:
                i += len(hit)
                continue
            if s2[i:i + 2] in NOT_POL:   # 差异、好像、非常…不是褒贬/否定
                i += 2
                continue
            for w in NEGATORS:
                if s2.startswith(w, i) and not any(s2.startswith(p, i) for p in POS_SEED + NEG_SEED if len(p) > len(w)):
                    flip_until, hit = i + len(w) + 4, w
                    hits.append(("否定", w))
                    break
            if hit:
                i += len(hit)
                continue
            for L in (2, 1):
                w = s2[i:i + L]
                if len(w) == L and w in self.pol:
                    v = self.pol[w] * boost * self.weight[w]
                    if i < flip_until:
                        v = -v
                    score += v
                    hits.append(("褒" if v > 0 else "贬", w))
                    i += L
                    break
            else:
                i += 1
        npol = sum(1 for k, _ in hits if k != "否定")
        return math.tanh(score / (1 + 0.6 * math.sqrt(npol))), hits

    def sim(self, a, b):
        va, vb = self.vec(a), self.vec(b)
        ctx = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9)) if va is not None and vb is not None else 0.0
        ctx = max(0.0, ctx)
        pa, _ = self.polarity(a)
        pb, _ = self.polarity(b)
        agree = 1 - abs(pa - pb) / 2
        m = self.w_ctx * ctx + (1 - self.w_ctx) * agree
        if pa * pb < 0 and abs(pa - pb) > 0.5:  # 褒贬反了：意思几乎相反
            m *= 0.5
        return m

    def compare(self, orig, other):
        pa, ha = self.polarity(orig)
        pb, hb = self.polarity(other)
        return dict(surface=surface(orig, other), meaning=self.sim(orig, other), pol_orig=pa, pol_new=pb)
