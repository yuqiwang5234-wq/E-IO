"""模块 C：答案结构生成（+ 每个环节单独打分、整条过程存档）。

步骤：
 1. 要求  看问题要什么：看法 / 怎么办 / 是什么 / 能否推出 / 是否同一 / 计算
 2. 候选  从知识库找候选句，记下来源
 3. 完整  只要完整句子，丢掉"等价于下式""【补充2】"这类残句
 4. 实体  模块 A：只留和问题同一类实体的句子
 5. 证据  按贴题程度挑几句，去重
 6. 状态  标出 已证明 / 未证明（猜想、声称）/ 一般事实
 7. 关系  模块 B：相邻证据之间是什么关系，无关的不连在一起
 8. 组织  按问题类型套结构写答案；证据不够就明说"不知道"

注意：这一步是"挑完整句子 + 按结构组织"，不是智能体拼词组。智能体拼的旧答案也会存进 trace 方便对比。"""
import json
import os
import re
import time

from . import entity, relation
from .learn import keywords

QTYPES = [
    ("能否推出", r"能否推出|能不能推出|推出|推得出"),
    ("是否同一", r"同一个|同一实体|是不是同一"),
    ("怎么办", r"怎么办|如何应对|怎么处理|该怎么"),
    ("看法", r"怎么想|怎么看|如何评价|看法|观点|你认为"),
    ("是否", r"能.{0,8}吗|可以.{0,8}吗|会不会|是不是|能不能|可不可以|要不要|该不该|.吗[？?]?$"),
    ("说明", r"说明|解释|核心内容|是什么|什么是|介绍"),
    ("计算", r"等于多少|多少|几个|解方程|下一个是几"),
]
PROVEN = r"已被证明|已证明|被证明|证明了|得证|已知"
UNPROVEN = r"猜想|假设|未解决|未解|尚未|未被证明|声称|候选证明|悬而未决|未证"
FRAGMENT = r"下式|如下|【|】|\[|\]|：$|:$|^[，、的和与及或而且]|[，、（(“\"]$|英语$|^\W|…|\.\.\.|\.$"
PREDICATE = r"是|为|有|在|会|能|可|被|将|指|称|等于|证明|关心|成立|位于|认为|表明|发现|提出|导致|使|让|要求|建议|出现|属于|包括|用于|进行|具有|没有"


def qtype(q):
    for t, pat in QTYPES:
        if re.search(pat, q):
            return t
    return "说明"


def is_complete(s):
    s = s.strip()
    if len(s) < 8 or len(s) > 140:
        return False
    if re.search(FRAGMENT, s):
        return False
    ends = bool(re.search(r"[。！？!?]$", s))
    if len(s) < 12 and not re.search(PREDICATE, s) and not ends:
        return False   # 像标题（"证明黎曼猜想的尝试"），不是完整的话
    if not re.search(PREDICATE, s) and not (ends and re.search(r"要|应|需|能|会|可以|注意|不|别|让|使|在|有", s)):
        return False
    if not re.search(r"[。！？；;!?]$", s) and len(s) < 16:
        return False   # 没有句末标点又很短，多半是标题
    if re.match(r"^(这|此|该|它|其|他|她|自己)", s) and len(s) < 30:
        return False   # 指代不明：不知道"这"指什么
    if s.count("（") != s.count("）") or s.count("(") != s.count(")") or s.count("“") != s.count("”"):
        return False
    return True


def status_of(s, term=None):
    if term:
        s = s.replace(term, "X")          # 名字里带"猜想"不算
    if re.search(r"^X?.{0,4}是.{0,30}的(猜想|假设)", s) and not re.search(r"未解决|尚未|声称|候选", s):
        return "事实/定义"
    if re.search(r"声称|候选证明", s):
        return "未证实（只是声称）"
    if re.search(UNPROVEN, s):
        return "未证明"
    if re.search(PROVEN, s):
        return "已证明"
    return "事实/描述"


def candidates(store, q, term=None, limit=400):
    kws = keywords(q) + ([term] if term and term not in keywords(q) else [])
    if not kws:
        return [], kws
    cond = " OR ".join("s.text LIKE ?" for _ in kws)
    rows = store.db.execute(
        f"SELECT s.text, s.topic, COALESCE(d.url, s.source) FROM sentences s LEFT JOIN docs d ON s.doc_id=d.id "
        f"WHERE ({cond}) AND s.source!='mutation' LIMIT {int(limit)}", [f"%{k}%" for k in kws]).fetchall()
    seen, out = set(), []
    for t, tp, src in rows:
        if t not in seen:
            seen.add(t)
            out.append(dict(text=t, topic=tp, source=src or ""))
    return out, kws


def main_term(q, kws):
    m = re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}", q)
    if m:
        return m[0]
    m = re.search(r"([\u3400-\u9fff]{2,6}(猜想|定理|函数|模型|问题))", q)
    if m:
        return m.group(1)
    return kws[0] if kws else None


def build(q, store=None, materials=None, term=None, k=5, legacy=None):
    """返回 (answer_text, trace)。materials：直接给的材料（测试用），不查知识库。"""
    t0 = time.time()
    tr = dict(question=q, time=time.strftime("%Y-%m-%d %H:%M:%S"), stages={}, scores={})
    qt = qtype(q)
    tr["stages"]["1_要求"] = qt
    # 2 候选
    if materials:
        cands, kws = [dict(text=m, topic="材料", source=f"材料{i + 1}") for i, m in enumerate(materials)], keywords(q)
    else:
        cands, kws = candidates(store, q, term)
    term = term or main_term(q, kws)
    tr["term"] = term
    tr["stages"]["2_候选"] = dict(keywords=kws, n=len(cands), sample=cands[:30])
    # 3 完整
    comp = [c for c in cands if materials or is_complete(c["text"])]
    tr["stages"]["3_完整"] = dict(kept=len(comp), dropped=len(cands) - len(comp),
                                 dropped_sample=[c["text"] for c in cands if c not in comp][:10])
    # 4 实体
    want, why = entity.target_type(q, [c["text"] for c in comp], term)
    keep = []
    dropped = []
    for c in comp:
        t, conf, cues = entity.type_of(c["text"], term)
        c = dict(c, etype=t)
        (keep if want == "未知" or t in (want, "未知") else dropped).append(c)
    tr["stages"]["4_实体"] = dict(target=want, why=why, kept=len(keep), dropped=len(dropped),
                                 dropped_sample=[(c["text"], c["etype"]) for c in dropped][:10])
    # 5 证据
    qg = relation.grams(q + " " + " ".join(kws))
    for c in keep:
        hits = sum(1 for w in kws if w in c["text"])
        c["rel"] = round(relation.cos(qg, c["text"]) + 0.15 * hits + (0.1 if c["etype"] == want else 0), 3)
    keep.sort(key=lambda c: -c["rel"])
    for c in keep:
        c["status"] = status_of(c["text"], term)
    ev = []
    if qt in ("看法", "说明"):   # 要区分已证明 / 未证明：两类各至少放一句最贴题的
        for want_st in ("已证明", "未证明"):
            c = next((c for c in keep if c["status"] == want_st), None)
            if c and c["rel"] >= 0.3:
                ev.append(c)
    for c in keep:
        if c not in ev and all(relation.cos(c["text"], e["text"]) < 0.55 for e in ev):
            ev.append(c)
        if len(ev) >= k:
            break
    # 6 状态
    for e in ev:
        e["status"] = status_of(e["text"], term)
    tr["stages"]["5_证据"] = ev
    # 7 关系
    rels = []
    for a, b in zip(ev, ev[1:]):
        r, basis = relation.classify(a["text"], b["text"])
        rels.append(dict(a=a["text"][:30], b=b["text"][:30], rel=r, basis=basis))
    tr["stages"]["7_关系"] = rels
    # 8 组织
    ans = organize(q, qt, ev, rels, want, term, materials)
    tr["answer"] = ans
    if legacy:
        tr["legacy_outputs"] = legacy
    # 各环节独立评分
    top = [e["rel"] for e in ev]
    tr["scores"] = dict(
        检索=round(min(1.0, sum(top) / max(1, len(top)) / 0.8), 3) if top else 0.0,
        完整度=round(len(comp) / max(1, len(cands)), 3),
        实体纯度=round(sum(1 for e in ev if e["etype"] in (want, "未知")) / max(1, len(ev)), 3) if ev else 0.0,
        关系连贯=round(sum(1 for r in rels if r["rel"] != "无关") / max(1, len(rels)), 3) if rels else 0.0,
        结构=structure_score(ans, qt),
    )
    tr["seconds"] = round(time.time() - t0, 2)
    return ans, tr


def structure_score(ans, qt):
    need = ["问题要求", "依据"]
    if qt in ("看法", "说明"):
        need += ["已确定", "未证明"]
    if qt in ("怎么办", "看法", "说明"):
        need += ["结论"]
    got = sum(1 for n in need if n in ans)
    return round(got / len(need), 3)


def organize(q, qt, ev, rels, want, term, materials):
    L = [f"问题要求：{ {'看法': '说出对它的看法', '是否': '回答能不能 / 是不是', '说明': '说明它的核心内容', '怎么办': '给出应对办法', '能否推出': '判断能否推出', '是否同一': '判断是不是同一个实体', '计算': '算出结果'}.get(qt, qt)}"
         + (f"（「{term}」按「{want}」理解）" if term and want != "未知" else "")]
    if not ev:
        L.append("依据：知识库里没有找到和这个问题直接相关的完整句子。")
        L.append("结论：不知道。")
        return "\n".join(L)
    L.append("依据：")
    for i, e in enumerate(ev, 1):
        L.append(f"  {i}. {e['text']}（{e['status']}；来源 {short(e['source'])}）")
    if qt in ("看法", "说明"):
        done = [i for i, e in enumerate(ev, 1) if e["status"] == "已证明"]
        notyet = [i for i, e in enumerate(ev, 1) if e["status"].startswith("未")]
        L.append("已确定的：" + ("依据 " + "、".join(map(str, done)) if done else "依据里没有标明已被证明的内容"))
        L.append("未证明 / 只是声称的：" + ("依据 " + "、".join(map(str, notyet)) if notyet else "依据里没有"))
        core = max(ev, key=lambda e: (e["status"] == "事实/定义",
                                      bool(re.search(r"是关于|断言|是指|是.{0,12}的猜想|是.{0,10}问题", e["text"])), e.get("rel", 0)))
        claimed = [i for i, e in enumerate(ev, 1) if e["status"].startswith("未证实")]
        L.append(f"结论：按资料，最核心的一句是「{core['text']}」。"
                 + (f"其中依据 {'、'.join(map(str, done))} 是已证明的结果，" if done else "")
                 + (f"依据 {'、'.join(map(str, notyet))} 属于还没证明的部分。" if notyet else "")
                 + (f"依据 {'、'.join(map(str, claimed))} 里的\"证明\"只是声称。" if claimed else ""))
        if qt == "看法":
            L.append("说明：E-IO 没有自己的立场，以上只是把资料里的完整句子按\"已证明 / 未证明\"分好类。")
    elif qt == "怎么办":
        direct = [e for e in ev if re.search(r"应该|建议|需要|办法|方法|措施|防止|避免|对齐|监管|控制|纠正|删除|检查", e["text"])]
        core = [w for w in keywords(q) if 2 <= len(w) <= 4 and w != term and not (term and w in term)
                and not re.search(r"[它时又但就也吗呢]", w)]
        covered = [w for w in core if any(w in e["text"] for e in ev)]
        missing = [w for w in core if w not in covered]
        if missing:
            L.append(f"没覆盖到的：资料里没有讲到「{'、'.join(missing)}」这种情况。")
        if direct:
            L.append("结论：资料里只有和应对方式间接相关的内容，见 " + "、".join(f"依据 {ev.index(e) + 1}" for e in direct)
                     + ("；对问题里假设的情况本身，不知道。" if missing else "。"))
        else:
            L.append("结论：不知道。资料只介绍了它是什么，没有讲遇到这种情况该怎么办。")
    elif qt == "是否":
        acts = [w for w in keywords(q) if 2 <= len(w) <= 4 and w != term and not (term and w in term)]
        neg, pos = [], []
        for i, e in enumerate(ev, 1):
            for w in acts:
                k = e["text"].find(w)
                if k < 0:
                    continue
                before = e["text"][max(0, k - 6):k]
                (neg if re.search(r"不要|别|不能|不可|禁止|避免|尽量不|不宜|不应", before) else pos).append(i)
        if neg and not pos:
            L.append(f"结论：最好不要。依据 {'、'.join(map(str, sorted(set(neg))))} 明确这样说。")
        elif pos and not neg:
            L.append(f"结论：可以。见依据 {'、'.join(map(str, sorted(set(pos))))}。")
        elif pos and neg:
            L.append(f"结论：资料说法不一（依据 {'、'.join(map(str, sorted(set(neg))))} 说不要，依据 {'、'.join(map(str, sorted(set(pos))))} 没反对），要看具体情况。")
        else:
            L.append("结论：不知道。资料里没有直接回答「能不能」，只有相关内容。")
    else:
        L.append(f"结论：见依据 1。")
    bad = [r for r in rels if r["rel"] == "无关"]
    if bad:
        L.append(f"注意：有 {len(bad)} 处相邻依据彼此无关，不能连成一段话来读。")
    return "\n".join(L)


def short(u):
    u = u or ""
    if u.startswith("search:"):
        return "搜索摘要"
    m = re.match(r"https?://([^/]+)", u)
    return m.group(1) if m else (u[:24] or "未知")


def save_trace(tr, run_dir, name=None):
    d = os.path.join(run_dir, "traces")
    os.makedirs(d, exist_ok=True)
    slug = re.sub(r"[^\w\u3400-\u9fff]+", "_", name or tr["question"])[:24]
    p = os.path.join(d, f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(tr, f, ensure_ascii=False, indent=1)
    return p
