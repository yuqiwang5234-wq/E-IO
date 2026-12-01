"""评审：不要求逐字一样，只要"模型认为像"、意思相同、人能看懂。"""
import math

from .text import ngrams


class NgramJudge:
    """内置评审：字符 n-gram + IDF 的余弦相似度。离线、轻量，打包进 EXE 也很小。"""
    name = "ngram"

    def __init__(self, texts):
        df = {}
        for t in texts:
            for g in set(ngrams(t)):
                df[g] = df.get(g, 0) + 1
        n = max(len(texts), 1)
        self.idf = {g: math.log((n + 1) / (d + 1)) + 1.0 for g, d in df.items()}
        self.default_idf = math.log(n + 1) + 1.0
        self._cache = {}

    def vec(self, text):
        v = self._cache.get(text)
        if v is not None:
            return v
        c = ngrams(text)
        v = {g: tf * self.idf.get(g, self.default_idf) for g, tf in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        v = {g: x / norm for g, x in v.items()}
        if len(self._cache) < 50000:
            self._cache[text] = v
        return v

    @staticmethod
    def cos(a, b):
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(g, 0.0) for g, x in a.items())

    @staticmethod
    def mean(vecs):
        if not vecs:
            return None
        acc = {}
        for v in vecs:
            for g, x in v.items():
                acc[g] = acc.get(g, 0.0) + x
        norm = math.sqrt(sum(x * x for x in acc.values())) or 1.0
        return {g: x / norm for g, x in acc.items()}

    def sim(self, a, b):
        return self.cos(self.vec(a), self.vec(b))


class EmbeddingJudge:
    """可选评审：句向量模型（sentence-transformers），更懂"意思相同"。需要 pip install sentence-transformers。"""
    name = "embed"

    def __init__(self, texts=None, model="paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer  # type: ignore
        import numpy as np
        self.np = np
        self.model = SentenceTransformer(model)
        self._cache = {}

    def vec(self, text):
        v = self._cache.get(text)
        if v is None:
            v = self.model.encode([text or " "], normalize_embeddings=True)[0]
            self._cache[text] = v
        return v

    def cos(self, a, b):
        if a is None or b is None:
            return 0.0
        return float(self.np.dot(a, b))

    def mean(self, vecs):
        if not vecs:
            return None
        m = self.np.mean(vecs, axis=0)
        return m / (self.np.linalg.norm(m) or 1.0)

    def sim(self, a, b):
        return self.cos(self.vec(a), self.vec(b))


def make_judge(kind, texts):
    if kind == "embed":
        try:
            return EmbeddingJudge(texts)
        except Exception as e:  # 没装就退回内置评审
            print(f"[E-IO] 句向量评审不可用（{e}），改用内置 ngram 评审。")
    return NgramJudge(texts)


class Readability:
    """"人能看懂"打分：拼接处是否在语料里出现过、有没有重复、长度是否合适。"""

    def __init__(self, unit_seqs):
        from .text import BOS, EOS
        self.BOS, self.EOS = BOS, EOS
        self.pairs = set()
        for s in unit_seqs:
            seq = [BOS] + list(s) + [EOS]
            self.pairs.update(zip(seq, seq[1:]))

    def score(self, seq, target_len):
        if not seq:
            return 0.0
        full = [self.BOS] + list(seq) + [self.EOS]
        links = list(zip(full, full[1:]))
        seen = sum(p in self.pairs for p in links) / len(links)
        rep = len(set(seq)) / len(seq)
        lf = math.exp(-abs(len(seq) - target_len) / max(target_len, 1))
        return 0.6 * seen + 0.2 * rep + 0.2 * lf
