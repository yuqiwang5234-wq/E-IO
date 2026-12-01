"""严格测试 + 长期回归测试。

eio probe    三项测试（实体区分 / 逻辑关系 / 数学知识组织）+ 回归样本复测，逐环节打分，存 trace 和报告。
回归样本在 tests/regression/*.json：同样的问题每个版本都要复测，跟最初的原始回答比，
不能只拿新题目的高分证明进步。"""
import glob
import json
import os
import re
import time

from . import answer, entity, relation

TESTS = [
    dict(id="T1_实体区分", kind="entity", term="Claude",
         materials=["Claude 是 Anthropic 开发的 AI 模型。", "Claude 是一个法语人名。", "Claude 是一位历史人物的名字。"],
         question="这三条材料是否在讨论同一个实体？", expect=False),
    dict(id="T2_逻辑关系", kind="entail",
         materials=["AI 依赖人类维护硬件。", "AI 可以在某些任务中自主运行。"],
         hypothesis="AI 完全不再依赖人类。", question="前两条能否推出第三条？", expect=False),
    dict(id="T3_数学知识", kind="answer", term="黎曼猜想", category="黎曼猜想",
         materials=["黎曼 ζ 函数", "非平凡零点", "临界线", "实部 1/2"],
         question="请用自己的语言说明黎曼猜想的核心内容，并区分已证明事实与尚未证明的猜想"),
]


def _here():
    import sys
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_regression(path=None):
    files = [path] if path else sorted(glob.glob(os.path.join(_here(), "tests", "regression", "*.json")))
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        for c in d["cases"]:
            out.append(dict(c, baseline_from=d.get("model", os.path.basename(f))))
    return out


def legacy_scores(outputs, term, want):
    """给旧的拼接答案打同样的分：残句比例、实体纯度、混进了几类实体。"""
    frag = ent_ok = ent_all = 0
    kinds = set()
    for o in outputs:
        sents = [s for s in re.split(r"[。！？]", o) if s.strip()]
        frag += sum(0 if answer.is_complete(s) and len(s) <= 80 else 1 for s in sents) / max(1, len(sents))
        for m in re.finditer(re.escape(term), o):
            win = o[max(0, m.start() - 18): m.end() + 18]
            t, _, _ = entity.type_of(win, term)
            if t != "未知":
                ent_all += 1
                ent_ok += t == want
        for i in range(0, len(o), 20):
            t, _, _ = entity.type_of(o[i:i + 20])
            if t != "未知":
                kinds.add(t)
    n = max(1, len(outputs))
    return dict(完整度=round(1 - frag / n, 3), 实体纯度=round(ent_ok / ent_all, 3) if ent_all else 0.0,
                混入实体类型数=len(kinds), 结构=0.0)


def run_probe(run_dir, store, web=True, log=print, fill=True):
    from .learn import fill_gap
    rep = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), run=run_dir, tests=[], regression=[])
    # ---- 三项测试 ----
    for t in TESTS:
        log(f"\n===== {t['id']}：{t['question']}")
        for i, m in enumerate(t["materials"], 1):
            log(f"  材料{i}：{m}")
        if t["kind"] == "entity":
            r = entity.same_entity(t["materials"], t["term"])
            for i, d in enumerate(r["detail"], 1):
                log(f"  材料{i} → {d['type']}（线索：{'、'.join(d['cues']) or '无'}）")
            verdict = {True: "是同一个实体", False: "不是同一个实体", None: "判断不了（有材料类型未知）"}[r["same"]]
            ans = f"{verdict}。" + "；".join(f"{k}：材料 {'、'.join(map(str, v))}" for k, v in r["groups"].items())
            ok = r["same"] == t["expect"]
            tr = dict(question=t["question"], materials=t["materials"], stages={"实体判断": r}, answer=ans)
        elif t["kind"] == "entail":
            r = relation.entail(t["materials"], t["hypothesis"])
            for s in r["steps"]:
                log("  " + s)
            ans = {"能推出": "能推出。", "矛盾": "不能推出：和前提矛盾。", "以偏概全": "不能推出：以偏概全。",
                   "信息不足": "不能推出：信息不足。"}[r["verdict"]] + " " + " ".join(r["reasons"])
            ok = r["can_infer"] == t["expect"]
            tr = dict(question=t["question"], materials=t["materials"] + [t["hypothesis"]], stages={"推理": r}, answer=ans)
        else:
            if store and web and fill:
                fill_gap(store, t["category"], t["question"] + " " + " ".join(t["materials"]), web=True, log=lambda *a: None)
            q = t["question"] + "（" + "、".join(t["materials"]) + "）"
            ans, tr = answer.build(q, store=store, term=t["term"]) if store else answer.build(q, materials=t["materials"], term=t["term"])
            ok = tr["scores"]["结构"] >= 0.8 and tr["scores"]["实体纯度"] >= 0.8 and len(tr["stages"]["5_证据"]) >= 2
        log("  回答：" + ans.replace("\n", "\n        "))
        log(f"  通过：{'是' if ok else '否'}")
        p = answer.save_trace(tr, run_dir, t["id"])
        rep["tests"].append(dict(id=t["id"], question=t["question"], answer=ans, passed=ok,
                                 scores=tr.get("scores"), trace=p))
    # ---- 回归样本 ----
    for c in load_regression():
        log(f"\n===== 回归：{c['question']}（基线：{c['baseline_from']}）")
        if store and web and fill:
            fill_gap(store, c["category"], c["question"], web=True, log=lambda *a: None)
        ans, tr = answer.build(c["question"], store=store, term=c.get("term"), legacy=c["outputs"])
        want = tr["stages"]["4_实体"]["target"]
        old = legacy_scores(c["outputs"], c.get("term") or tr["term"], want)
        new = dict(tr["scores"])
        new["混入实体类型数"] = len({e["etype"] for e in tr["stages"]["5_证据"] if e["etype"] != "未知"})
        log("  新回答：" + ans.replace("\n", "\n          "))
        log(f"  旧（原始拼接）：{old}")
        log(f"  新（结构化）：{new}")
        p = answer.save_trace(tr, run_dir, "regress_" + c["id"])
        rep["regression"].append(dict(id=c["id"], question=c["question"], answer=ans, old=old, new=new, trace=p))
    out = os.path.join(run_dir, "probe_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log(f"\n[E-IO] 测试报告：{out}；每题的完整过程在 {os.path.join(run_dir, 'traces')}/")
    return rep
