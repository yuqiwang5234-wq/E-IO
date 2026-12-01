"""模块 B：语义关系识别。

classify(a, b)   两个片段之间是什么关系：因果 / 对比 / 条件 / 解释 / 相关 / 无关
entail(前提, 结论)  前提能不能推出结论：能推出 / 矛盾 / 以偏概全 / 信息不足

做法是规则 + 字符 n-gram 相似度，可解释、可复查；不是学出来的语义理解，判断不了时就说"信息不足"。"""
import math
import re
from collections import Counter

CONNECTIVES = {
    "因果": r"因为|由于|所以|因此|导致|造成|使得|从而|于是|以致",
    "对比": r"但是|但|然而|却|而是|相反|不过|反之|虽然|尽管",
    "条件": r"如果|若|只要|只有|假如|一旦|则|那么|除非|在.{0,6}的前提下",
    "解释": r"即|也就是|是指|指的是|意思是|换句话说|就是说|称为|被称为",
}
NEG = r"不再|不是|并非|没有|不会|不能|不|无|非|未"
UNIVERSAL = r"完全|一切|所有|全部|总是|永远|任何|都"
PARTIAL = r"某些|部分|一些|有时|有的|可以|能够|可能|在.{0,8}中"
_STOPC = set("的了是在和与及或就也很还又吧吗呢啊这那其之")


def grams(s, ns=(1, 2)):
    s = re.sub(r"\s+", "", s or "")
    c = Counter()
    for n in ns:
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            if n == 1 and (g in _STOPC or not g.strip()):
                continue
            c[g] += 1
    return c


def cos(a, b):
    ga, gb = (grams(a) if isinstance(a, str) else a), (grams(b) if isinstance(b, str) else b)
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


def classify(a, b):
    """返回 (关系, 依据)。"""
    joined = (a or "") + "｜" + (b or "")
    for rel in ("条件", "因果", "对比", "解释"):
        m = re.search(CONNECTIVES[rel], b or "") or (re.search(CONNECTIVES[rel], a or "") if rel != "解释" else None)
        if m and cos(grams(a, (2,)), grams(b, (2,))) >= 0.03:
            return rel, f"连接词「{m.group(0)}」"
    s = cos(grams(a, (2,)), grams(b, (2,)))
    if s < 0.03:
        return "无关", f"几乎没有共同内容（相似度 {s:.2f}）"
    return "相关", f"有共同内容但没有明确连接词（相似度 {s:.2f}）"


def _parse(st):
    st = re.sub(r"[。！？!?；;，,\s]+$", "", st.strip())
    neg = bool(re.search(NEG, st))
    q = "全称" if re.search(UNIVERSAL, st) else ("部分" if re.search(PARTIAL, st) else "一般")
    core = re.sub(f"{UNIVERSAL}|{PARTIAL}|{NEG}", "", st)
    return dict(text=st, neg=neg, quant=q, core=core)


def _overlap(a, b):
    """核心谓语有多重合：最长公共子串长度 / 较短者长度。"""
    best = 0
    for i in range(len(a)):
        for j in range(i + 2, len(a) + 1):
            if a[i:j] in b:
                best = max(best, j - i)
            else:
                break
    return best / max(1, min(len(a), len(b)))


def entail(premises, hypothesis):
    """返回 dict(verdict, reasons, steps)。"""
    ps, h = [_parse(p) for p in premises], _parse(hypothesis)
    steps, reasons = [], []
    steps.append(f"结论：「{h['text']}」→ {'否定' if h['neg'] else '肯定'}，量词 {h['quant']}，核心「{h['core']}」")
    hits = []
    for i, p in enumerate(ps, 1):
        ov = _overlap(p["core"], h["core"])
        steps.append(f"前提{i}：「{p['text']}」→ {'否定' if p['neg'] else '肯定'}，量词 {p['quant']}，核心「{p['core']}」，和结论重合 {ov:.2f}")
        if ov >= 0.4:
            hits.append((i, p, ov))
    verdict = "信息不足"
    for i, p, ov in hits:
        if p["neg"] != h["neg"] and p["quant"] != "部分":
            verdict = "矛盾"
            reasons.append(f"前提{i}说「{p['text']}」，结论说「{h['text']}」，一个肯定一个否定，说的是同一件事，所以互相矛盾。")
    if verdict != "矛盾":
        for i, p, ov in hits:
            if p["neg"] == h["neg"]:
                if h["quant"] == "全称" and p["quant"] != "全称":
                    verdict = "以偏概全"
                    reasons.append(f"前提{i}只说「{p['text']}」（{p['quant']}），推不出结论里的「全部/完全」。")
                elif verdict == "信息不足":
                    verdict = "能推出"
                    reasons.append(f"前提{i}直接说了同样的意思。")
    part = [i for i, p in enumerate(ps, 1) if p["quant"] == "部分"]
    if h["quant"] == "全称" and part and verdict in ("信息不足", "矛盾"):
        reasons.append("、".join(f"前提{i}" for i in part) + "只说「某些 / 可以」，是部分情况，不能扩大成「完全」。")
    if verdict == "信息不足":
        reasons.append("前提里没有和结论直接相关的内容。")
    return dict(verdict=verdict, can_infer=verdict == "能推出", reasons=reasons, steps=steps)
