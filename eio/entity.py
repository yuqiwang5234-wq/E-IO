"""模块 A：实体消歧。

同一个词（比如 Claude）可能指 AI 模型、人名、画家……先给每个片段判断"它说的是哪一类东西"，
回答问题时只用和问题同一类的片段；判断不了就标"未知"，不硬塞。

做法：看词附近的提示词（类型线索），线索不够就标未知；问题本身没线索时，用资料里占多数的那一类，并标明是推断。"""
import re
from collections import Counter

TYPES = {
    "AI/软件": r"模型|人工智能|AI|聊天机器人|Anthropic|OpenAI|API|语言模型|程序|软件|训练|上下文|词元|编程|终端|订阅|助手|算法",
    "名字": r"人名|名字|姓名|男女通用|名为|取名|姓",
    "人物": r"画家|作家|诗人|历史人物|人物|出生|去世|逝世|政治家|演员|将军|国王|皇帝|艺术家|数学家|哲学家|音乐家",
    "数学": r"函数|零点|猜想|定理|证明|素数|质数|数论|临界线|实部|方程|级数|复数|ζ",
    "物理": r"空气|电荷|磁|引力|粒子|能量|物质|原子",
    "地点/语言": r"国家|城市|省|语言|方言|粤语|巴厘语|意大利|法国|冰岛",
}

PRIORITY = ["AI/软件", "人物", "数学", "物理", "地点/语言", "名字"]


def type_of(sentence, term=None, window=18):
    """返回 (类型, 置信度, 命中的线索)。"""
    s = sentence or ""
    spans = [s]
    if term and term in s:
        spans = [s[max(0, m.start() - window): m.end() + window] for m in re.finditer(re.escape(term), s)] + [s]
    for k, span in enumerate(spans):
        cnt = Counter()
        hit = {}
        for t, pat in TYPES.items():
            ms = re.findall(pat, span)
            if ms:
                cnt[t] = len(ms) * (2 if k < len(spans) - 1 else 1)
                hit[t] = ms[:3]
        if cnt:
            ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], PRIORITY.index(kv[0])))
            (top, n), rest = ranked[0], ranked[1:]
            second = rest[0][1] if rest else 0
            conf = n / (n + second)
            # 平手时按优先级：说"某人物的名字"时，指的是那个人物
            if conf > 0.5 or (conf == 0.5 and PRIORITY.index(top) < PRIORITY.index(rest[0][0])):
                return top, round(conf, 2), hit.get(top, [])
            if k == len(spans) - 1:
                return "未知", round(conf, 2), []
    return "未知", 0.0, []


def same_entity(statements, term):
    """几条材料是不是在说同一个实体。返回 dict(same, groups, detail)。"""
    detail = []
    for st in statements:
        t, c, cues = type_of(st, term)
        detail.append(dict(text=st, type=t, conf=c, cues=cues))
    known = [d["type"] for d in detail if d["type"] != "未知"]
    groups = {}
    for i, d in enumerate(detail, 1):
        groups.setdefault(d["type"], []).append(i)
    if len(set(known)) > 1:
        same = False
    elif len(known) == len(detail):
        same = True
    else:
        same = None   # 有的判断不了
    return dict(same=same, groups=groups, detail=detail)


def target_type(question, sentences, term):
    """问题问的是哪一类。问题里有线索就用；没有就看资料里含这个词的句子哪一类最多（推断）。"""
    t, c, cues = type_of(question, term)
    if t != "未知":
        return t, "问题里的线索：" + "、".join(cues)
    cnt = Counter(type_of(s, term)[0] for s in sentences if term and term in s)
    cnt.pop("未知", None)
    if cnt:
        top, n = cnt.most_common(1)[0]
        return top, f"推断：资料里含「{term}」的句子 {sum(cnt.values())} 句，{n} 句是这一类"
    return "未知", "没有线索"


def filter_by(sentences, term, want):
    """按实体类型过滤：留同类的；不含这个词的句子按整句判断类型，不同类的去掉，未知的留着但标出来。"""
    keep, drop = [], []
    for s in sentences:
        t, c, _ = type_of(s, term)
        if want == "未知" or t in (want, "未知"):
            keep.append((s, t))
        else:
            drop.append((s, t))
    return keep, drop
