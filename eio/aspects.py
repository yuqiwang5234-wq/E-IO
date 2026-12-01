"""视角推理：大家都在讨论同一个问题，为什么 A 谈"价值"、B 谈"未来风险"？
明明都是在谈价值，为什么"价值"会长出一大堆子内容？

做法（全部从知识库里的真实句子统计出来）：
① 是不是同一个问题：A 组句子（含"价值"）和 B 组句子（含"风险"）的语境向量有多近、共享哪些核心词。
② 角度差在哪：两组的褒贬、"未来"词比例、"现在"词比例、关心的对象（人类 / 用户 / AI 自身 / 公司）。
③ 风险算不算价值：B 组里有多少句同时出现"价值类"的词（损失、代价、安全、利益……）。
④ 为什么会长出子内容：以"价值"为根，找和它一起出现最多的词当子节点，再往下找一层，
   并按 对象 × 时间 × 方向（得到 / 失去）统计它被拆成了多少种。
⑤ 结论：用这些数字拼成一段推理。
"""
import math
import re
from collections import Counter

import numpy as np

from .meaning import Meaning, toks

FUTURE = ["未来", "将来", "将会", "可能", "长期", "以后", "潜在", "一旦", "失控", "威胁", "风险", "隐患", "后果"]
NOW = ["现在", "目前", "当前", "已经", "正在", "今天", "实际", "如今", "眼下"]
GAIN = ["好处", "收益", "利益", "提升", "帮助", "效率", "便利", "创造", "增长", "优势", "价值"]
LOSS = ["损失", "代价", "伤害", "危害", "风险", "威胁", "失控", "滥用", "失业", "破坏", "隐患"]
VALUE_WORDS = sorted(set(GAIN + LOSS + ["安全", "成本", "意义", "道德", "伦理", "责任", "信任"]))
SUBJECTS = {"人类/社会": ["人类", "人们", "社会", "公众", "世界"], "用户/企业": ["用户", "使用者", "开发者", "企业", "客户"],
            "AI 自身": ["模型", "ai", "claude", "系统", "智能体"], "公司/监管": ["anthropic", "公司", "厂商", "政府", "监管"]}
STOP = set("的了是在和与及或也都就而但被把对这那其之为以于中上下个我你他她它们有很更最还会能要".strip())


def _has(s, ws):
    s = s.lower()
    return any(w in s for w in ws)


def _ratio(ss, ws):
    return sum(_has(s, ws) for s in ss) / max(1, len(ss))


def _bigrams(s):
    cs = re.findall(r"[\u3400-\u9fff]", s)
    return {a + b for a, b in zip(cs, cs[1:]) if a not in STOP and b not in STOP}


def co_terms(group, allsents, exclude, k=6, min_n=2):
    """和这一组一起出现得特别多的词（PMI），当子节点。"""
    N = len(allsents)
    df = Counter(t for s in allsents for t in _bigrams(s))
    g = Counter(t for s in group for t in _bigrams(s))
    out = []
    for t, n in g.items():
        if n < min_n or any(ch in e for e in exclude for ch in t):   # 和根词共用字的碎片（值观、类价）不算
            continue
        pmi = math.log((n / max(1, len(group))) / (df[t] / max(1, N)) + 1e-9)
        out.append((pmi * math.log(1 + n), t, n))
    out.sort(reverse=True)
    return [(t, n) for _, t, n in out[:k]]


def analyze(sents, a="价值", b="风险", mm=None, depth=2, k=5):
    sents = [s for s in dict.fromkeys(sents) if 6 <= len(s) <= 200]
    mm = mm or Meaning(sents)
    A = [s for s in sents if a in s]
    B = [s for s in sents if b in s]
    AB = [s for s in sents if a in s and b in s]
    if len(A) < 3 or len(B) < 3:
        return None

    def centroid(ss):
        vs = [v for v in (mm.vec(s) for s in ss[:300]) if v is not None]
        return np.mean(vs, 0) if vs else None

    ca, cb = centroid(A), centroid(B)
    rng = np.random.default_rng(0)
    rand = [sents[i] for i in rng.choice(len(sents), size=min(len(sents), 300), replace=False)]
    cr = centroid(rand)
    cos = lambda x, y: float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
    same = cos(ca, cb) if ca is not None and cb is not None else 0.0
    base = (cos(ca, cr) + cos(cb, cr)) / 2 if cr is not None else 0.0
    ta, tb = Counter(t for s in A for t in _bigrams(s)), Counter(t for s in B for t in _bigrams(s))
    shared = [t for t, _ in (ta & tb).most_common(40) if not any(ch in a + b for ch in t)][:6]

    # 统计时去掉 A、B 这两个词本身，不然"含风险的句子 100% 讲失去"就是循环论证
    lx = lambda ws: [w for w in ws if w not in (a, b) and a not in w and b not in w]
    FUT, NW, GN, LS, VW = lx(FUTURE), lx(NOW), lx(GAIN), lx(LOSS), lx(VALUE_WORDS)

    def profile(ss):
        pol = [mm.polarity(s.replace(a, "").replace(b, ""))[0] for s in ss]
        return dict(n=len(ss), pol=float(np.mean(pol)), future=_ratio(ss, FUT), now=_ratio(ss, NW),
                    gain=_ratio(ss, GN), loss=_ratio(ss, LS),
                    subj={k2: _ratio(ss, v) for k2, v in SUBJECTS.items()})

    pa, pb = profile(A), profile(B)
    b_is_value = _ratio(B, VW + [a])

    # 价值树：根 → 子 → 孙
    tree = []
    for t, n in co_terms(A, sents, [a], k=k):
        sub = [s for s in A if t in s]
        kids = co_terms(sub, A, [a, t], k=3, min_n=2) if depth > 1 and len(sub) >= 3 else []
        tree.append(dict(term=t, n=n, kids=kids))
    # 价值被拆成多少种：对象 × 时间 × 方向
    combos = Counter()
    for s in A:
        subj = [k2 for k2, v in SUBJECTS.items() if _has(s, v)] or ["未说明"]
        tm = "未来" if _has(s, FUT) else ("现在" if _has(s, NW) else "未说明")
        dr = "失去" if _has(s, LS) else ("得到" if _has(s, GN) else "未说明")
        for sj in subj:
            combos[(sj, tm, dr)] += 1
    n_kinds = sum(1 for c in combos.values() if c >= 1)

    lines = []
    lines.append(f"① 是不是同一个问题：谈「{a}」的 {len(A)} 句和谈「{b}」的 {len(B)} 句，语境相似度 {same:.2f}"
                 f"（这批资料随便抽一组大约 {base:.2f}），还有 {len(AB)} 句两个都提到；"
                 f"共享的核心词：{'、'.join(shared) or '无'}。→ " +
                 ("是在讨论同一个问题。" if same >= base - 0.05 or len(AB) >= 3 else "关系不大，可能只是碰巧都出现。"))
    lines.append(f"② 角度差在哪（统计时去掉「{a}」「{b}」两个词本身）：「{a}」组 褒贬 {pa['pol']:+.2f}，未来词 {pa['future']:.0%}，现在词 {pa['now']:.0%}，"
                 f"讲得到 {pa['gain']:.0%} / 讲失去 {pa['loss']:.0%}；「{b}」组 褒贬 {pb['pol']:+.2f}，未来词 {pb['future']:.0%}，"
                 f"现在词 {pb['now']:.0%}，讲得到 {pb['gain']:.0%} / 讲失去 {pb['loss']:.0%}。")
    fa = max(pa["subj"], key=pa["subj"].get)
    fb = max(pb["subj"], key=pb["subj"].get)
    lines.append(f"   关心的对象：「{a}」组最多提到 {fa}（{pa['subj'][fa]:.0%}），「{b}」组最多提到 {fb}（{pb['subj'][fb]:.0%}）。")
    lines.append(f"③ {b}算不算价值：「{b}」组里 {b_is_value:.0%} 的句子同时出现「{a}」或价值类的词（损失、代价、安全、利益……）。"
                 + (f"→ {b}就是「未来可能失去的价值」，A 和 B 谈的是同一个价值的两个时间方向。"
                    if b_is_value >= 0.3 else f"→ 这批资料里{b}和价值的直接联系不强。"))
    tree_txt = "；".join(f"{t['term']}({t['n']})" + (" → " + "/".join(k2 for k2, _ in t["kids"]) if t["kids"] else "")
                         for t in tree)
    lines.append(f"④ 为什么「{a}」会长出大量子内容：「{a}」本身是个抽象词，要落地就得说清 谁的 × 什么时候 × 得到还是失去。"
                 f"资料里它被拆成了 {n_kinds} 种组合；和它一起出现最多的子话题：{tree_txt or '（资料太少）'}。")
    top = combos.most_common(3)
    lines.append("   最常见的拆法：" + "；".join(f"{sj}·{tm}·{dr}（{c} 句）" for (sj, tm, dr), c in top))
    gap_f = pb["future"] - pa["future"]
    gap_l = pb["loss"] - pa["loss"]
    if pa["gain"] - pa["loss"] >= 0.05:
        av = "现在能得到的"
    elif pa["loss"] - pa["gain"] >= 0.05:
        av = "价值会怎样被拿走"
    else:
        av = "价值本身（得失没有明显偏向）"
    bv = "未来可能失去的" if gap_f >= 0.05 or gap_l >= 0.05 else "同一件事的另一面（和 A 差别不明显）"
    unclear = sum(c for (sj, tm, dr), c in combos.items() if tm == "未说明") / max(1, sum(combos.values()))
    lines.append(f"⑤ 结论：A 和 B {'都在谈价值' if a == '价值' else '在谈同一件事'}。A 看的是{av}，B 看的是{bv}"
                 f"（B 的未来词比 A {'多' if gap_f >= 0 else '少'} {abs(gap_f):.0%}，讲失去的{'多' if gap_l >= 0 else '少'} {abs(gap_l):.0%}）。"
                 f"「{a}」是根，换一个对象、换一个时间、换一个方向就长出一个新分支；"
                 f"而且 {unclear:.0%} 的句子没说清是哪个时间，别人一接话补上时间或对象，就又多出一个分支，所以讨论会越分越多。")
    return dict(a=a, b=b, nA=len(A), nB=len(B), nAB=len(AB), same=same, base=base, shared=shared,
                A=pa, B=pb, b_is_value=b_is_value, tree=tree, kinds=n_kinds,
                top_combos=[dict(subject=s, time=t, dir=d, n=c) for (s, t, d), c in top], lines=lines)
