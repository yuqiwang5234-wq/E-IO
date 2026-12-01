"""文本处理：把句子切成"词组"单元，再把单元拼回句子。"""
import re
from collections import Counter

BOS = "<s>"
EOS = "</s>"

_SPLIT = re.compile(r"[\s，。！？、；：,\.!\?;:\"'“”‘’（）\(\)\[\]【】《》<>…—~～\-]+")
_TOKEN = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+")

try:  # 可选：装了 jieba 就用真正的中文分词
    import jieba  # type: ignore
    jieba.setLogLevel(60)
except Exception:  # pragma: no cover
    jieba = None


def units(text, chunk=2, use_jieba=False):
    """把文本切成词组单元。中文默认每 chunk 个字一组，英文按单词。"""
    out = []
    for clause in _SPLIT.split(text or ""):
        if not clause:
            continue
        for m in _TOKEN.finditer(clause):
            s = m.group()
            if s[0].isascii():
                out.append(s.lower())
            elif use_jieba and jieba is not None:
                out.extend(w for w in jieba.lcut(s) if w.strip())
            else:
                out.extend(s[k:k + chunk] for k in range(0, len(s), chunk))
    return out


def join(seq):
    """把词组单元拼回句子（英文单词之间补空格）。"""
    res = ""
    for u in seq:
        if res and res[-1].isascii() and res[-1].isalnum() and u[:1].isascii() and u[:1].isalnum():
            res += " "
        res += u
    return res


def ngrams(text, ns=(1, 2, 3)):
    """字符 n-gram 计数，用来让"评审模型"判断两句话像不像。"""
    t = re.sub(r"[\W_]+", "", (text or "").lower())
    c = Counter()
    for n in ns:
        for i in range(len(t) - n + 1):
            c[t[i:i + n]] += 1
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        c["w:" + w] += 1
    return c
