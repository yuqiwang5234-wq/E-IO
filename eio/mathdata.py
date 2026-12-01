"""PO-1max 数学推理：题库生成器 + 计算工具。

题库：加减 / 乘除 / 应用题 / 方程 / 规律 五类，每道题的答案都写成"推理步骤 + 结论"的短句，
E-IO 的智能体从里面挑词组和完整分句来拼推理过程。

计算工具（solve）：词组拼句子本身不会真的算数，所以 PO-1max 带一个小计算器：
看懂算式 / 简单应用题 / 一元一次方程 → 算出结果，写成同样风格的推理句，
和智能体拼的放在一起，由"自己估计离答案多近"来选。"""
import json
import os
import random
import re
from fractions import Fraction

CN_OP = {"+": "加", "-": "减", "*": "乘", "/": "除以"}


def _n(x):
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{float(x):.4g}"


def gen_items(n=400, seed=0):
    r = random.Random(seed)
    items = []
    names = ["小明", "小红", "小刚", "小丽", "妈妈", "老师", "小王"]
    things = [("苹果", "个"), ("铅笔", "支"), ("书", "本"), ("糖", "颗"), ("球", "个"), ("花", "朵")]
    for i in range(n):
        k = i % 5
        a, b = r.randint(2, 30), r.randint(2, 20)
        if k == 0:
            op = r.choice("+-")
            if op == "-" and b > a:
                a, b = b, a
            v = a + b if op == "+" else a - b
            items.append(("加减", f"{a}{CN_OP[op]}{b}等于多少", f"{a}{CN_OP[op]}{b}等于{v}，答案是{v}"))
        elif k == 1:
            a, b = r.randint(2, 12), r.randint(2, 12)
            if r.random() < 0.5:
                items.append(("乘除", f"{a}乘{b}等于多少", f"{a}乘{b}等于{a * b}，答案是{a * b}"))
            else:
                items.append(("乘除", f"{a * b}除以{a}等于多少", f"因为{a}乘{b}等于{a * b}，所以答案是{b}"))
        elif k == 2:
            nm, (th, q) = r.choice(names), r.choice(things)
            if r.random() < 0.5:
                items.append(("应用题", f"{nm}有{a}{q}{th}，又买了{b}{q}，一共有几{q}",
                              f"原来{a}{q}加上{b}{q}，一共{a + b}{q}"))
            else:
                a, b = max(a, b) + 1, min(a, b)
                items.append(("应用题", f"{nm}有{a}{q}{th}，送出{b}{q}，还剩几{q}",
                              f"用{a}减去{b}，还剩{a - b}{q}"))
        elif k == 3:
            x, m, c = r.randint(1, 12), r.randint(2, 9), r.randint(1, 20)
            items.append(("方程", f"解方程{m}x加{c}等于{m * x + c}",
                          f"两边减{c}得{m}x等于{m * x}，所以x等于{x}"))
        else:
            s, d = r.randint(1, 9), r.randint(2, 6)
            seq = [s + d * j for j in range(4)]
            items.append(("规律", f"找规律{'，'.join(map(str, seq))}，下一个是几",
                          f"每次多{d}，下一个是{seq[-1] + d}"))
    return items


CORPUS = {
    "加减": ["加法是把两个数合起来", "减法是从一个数里去掉一部分", "先算个位再算十位", "满十要进一", "不够减要借一",
           "加法和减法互为逆运算", "检查时可以用减法验算加法"],
    "乘除": ["乘法是几个相同的数连加", "除法是平均分", "除法可以用乘法验算", "乘法口诀要背熟", "被除数等于除数乘商"],
    "应用题": ["先找出已知条件和问题", "一共有多少用加法", "还剩多少用减法", "每份多少用除法", "几个几用乘法",
            "最后要写上单位", "读题时要圈出关键数字"],
    "方程": ["方程两边同时加减同一个数，等式不变", "方程两边同时乘除同一个不为零的数，等式不变",
           "先把常数移到另一边", "再把x前面的系数除掉", "解出x后要代回去检验"],
    "规律": ["先看相邻两个数差多少", "差相同就是等差数列", "也可能是每次乘同一个数", "找到规律再往后推一个"],
}


def write(d, n=400, seed=0):
    os.makedirs(os.path.join(d, "corpus"), exist_ok=True)
    items = gen_items(n, seed)
    with open(os.path.join(d, "train.jsonl"), "w", encoding="utf-8") as f:
        for i, (c, p, t) in enumerate(items):
            f.write(json.dumps({"id": i, "category": c, "prompt": p, "target": t}, ensure_ascii=False) + "\n")
    for c, lines in CORPUS.items():
        with open(os.path.join(d, "corpus", f"{c}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return len(items)


# ---------------- 计算工具 ----------------
_CN_NUM = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _norm(t):
    t = t.replace("×", "*").replace("÷", "/").replace("＋", "+").replace("－", "-").replace("＝", "=")
    t = t.replace("乘以", "*").replace("乘", "*").replace("除以", "/").replace("加上", "+").replace("加", "+")
    t = t.replace("减去", "-").replace("减", "-").replace("等于", "=").replace("（", "(").replace("）", ")")
    return t


def solve(prompt):
    """能算就返回 (类别, 推理句)；算不了返回 None。"""
    p = prompt.strip()
    m = re.search(r"([\d\.]+)\s*[xX]\s*([+\-])\s*([\d\.]+)\s*=\s*([\d\.]+)", _norm(p))
    if m:
        a, op, c, rhs = Fraction(m.group(1)), m.group(2), Fraction(m.group(3)), Fraction(m.group(4))
        mid = rhs - c if op == "+" else rhs + c
        x = mid / a
        return "方程", f"两边{'减' if op == '+' else '加'}{_n(c)}得{_n(a)}x等于{_n(mid)}，所以x等于{_n(x)}"
    seq = [int(v) for v in re.findall(r"-?\d+", p)] if "规律" in p or "下一个" in p else []
    if len(seq) >= 3:
        ds = {seq[i + 1] - seq[i] for i in range(len(seq) - 1)}
        if len(ds) == 1:
            d = ds.pop()
            return "规律", f"每次多{d}，下一个是{seq[-1] + d}"
        if all(seq[i] and seq[i + 1] % seq[i] == 0 for i in range(len(seq) - 1)):
            qs = {seq[i + 1] // seq[i] for i in range(len(seq) - 1)}
            if len(qs) == 1:
                q = qs.pop()
                return "规律", f"每次乘{q}，下一个是{seq[-1] * q}"
    e = re.search(r"[\d\.\(\)\s+\-*/]{3,}", _norm(p))
    if e and "**" not in e.group(0) and re.search(r"\d\s*[+\-*/]\s*[\d(]", e.group(0)):
        ex = e.group(0).strip().rstrip("=")
        try:
            v = eval(compile(ex, "<expr>", "eval"), {"__builtins__": {}}, {})
            v = Fraction(v).limit_denominator(10000)
        except Exception:
            return None
        cn = ex
        for k, w in CN_OP.items():
            cn = cn.replace(k, w)
        cn = cn.replace(" ", "")
        return ("乘除" if re.search(r"[*/]", ex) else "加减"), f"{cn}等于{_n(v)}，答案是{_n(v)}"
    nums = [int(v) for v in re.findall(r"\d+", p)]
    if len(nums) == 2:
        a, b = nums
        unit = (re.findall(r"几(\w)", p) or [""])[0]
        if re.search(r"又|再|一共|总共|合起来|加起来", p):
            return "应用题", f"原来{a}{unit}加上{b}{unit}，一共{a + b}{unit}"
        if re.search(r"还剩|剩下|送出|用掉|吃了|少", p):
            return "应用题", f"用{a}减去{b}，还剩{a - b}{unit}"
        if re.search(r"平均|每人|每份|分给", p) and b:
            return "应用题", f"{a}除以{b}，每份{_n(Fraction(a, b))}{unit}"
        if re.search(r"每\w*有|倍", p):
            return "应用题", f"{a}乘{b}，一共{a * b}{unit}"
    return None
