"""PO-1max Neural Architecture 0.1

  INPUT              输入：问题、外部知识（知识库 / 本地硬盘 / 网上）、已有经验（以前的思考记录 + 训练好的智能体）
  NEURAL ENCODER     神经编码器：把输入转成内部表示（字 n-gram 向量、关键词、问题类型、实体与实体类型）
  PREFRONTAL REGION  神经前额区（主要思考与创造区）
      拼接神经元     选择、组合、重排信息
      想象神经元     创造假设、生成新组合
      修改神经元     删除、替换、变异信息
      工作记忆       暂存当前思考内容
      → 内部反复循环，不必每轮都输出；每轮把候选交给评估器、拿回分数再想
  NEURAL EVALUATOR   神经评估器：相关性、合理性、逻辑、矛盾、证据支持（+ 实体一致）
  ANSWER GENERATOR   答案生成器：把最终思考结果写成完整的话

如实说明："神经元 / 区域"是模块的名字，内部是规则、相似度、随机搜索和训练过的智能体，不是真的神经网络。
每一轮的候选、评分和取舍都存进 trace，可以复查到底是哪一步出了错。"""
import glob
import json
import os
import random
import re
import time

from . import answer, entity, relation
from .learn import keywords

W_EVAL = dict(相关性=1.0, 合理性=0.6, 逻辑=0.6, 无矛盾=0.8, 证据支持=0.6, 实体一致=0.8)


# ───────────────────────── INPUT ─────────────────────────
def gather_input(q, store=None, run_dir=None, roots=None, web=False, topic=None, materials=None, term=None, log=print):
    inp = dict(question=q, knowledge=[], experience=[], agent_outputs=[], tool=None)
    from .mathdata import solve
    sv = solve(q)
    if sv:
        nums = re.findall(r"-?\d+(?:\.\d+)?", sv[1])
        inp["tool"] = dict(name="计算工具", category=sv[0], answer=nums[-1] if nums else None, text=sv[1])
        topic = topic or sv[0]
    if materials:
        inp["knowledge"] = [dict(text=m, topic="材料", source=f"材料{i + 1}") for i, m in enumerate(materials)]
    elif store is not None:
        if roots or web:
            from .learn import fill_gap
            rep = fill_gap(store, topic or (term or q[:6]), q, roots=roots, web=web, log=lambda *a: None)
            inp["fill"] = {k: rep.get(k) for k in ("before", "local", "web", "after")}
        inp["knowledge"], _ = answer.candidates(store, q, term)
        core = None
        if run_dir:
            from .neuro import DiskKnowledge, load_core
            core = load_core(run_dir)
        if core is not None:
            # 硬盘调用：索引先粗选 80 句，内存里的调用神经元再挑 40 句
            from .neuro import DiskKnowledge
            dk = DiskKnowledge(store)
            dk.sync(log=lambda *a: None)
            hits = dk.search(q, k=80, terms=[term] + keywords(q) if term else None)
            if hits:
                sc = core.score("A", q, [h["text"] for h in hits])
                hits = [h for _, h in sorted(zip(sc, hits), key=lambda x: -x[0])][:40]
            have = {k["text"] for k in inp["knowledge"]}
            add = [dict(text=h["text"], topic=h["topic"], source=f"硬盘·{h['topic']}") for h in hits if h["text"] not in have]
            inp["knowledge"] += add
            inp["disk_recall"] = dict(indexed=dk.count(), recalled=len(hits), new=len(add))
    if run_dir:
        from .neuro import load_core
        inp["core"] = load_core(run_dir)
        # 已有经验 1：以前想过的相似问题（traces）
        for p in sorted(glob.glob(os.path.join(run_dir, "traces", "*.json")))[-200:]:
            try:
                with open(p, encoding="utf-8") as f:
                    t = json.load(f)
            except Exception:
                continue
            s = relation.cos(q, t.get("question", ""))
            if s >= 0.35:
                inp["experience"].append(dict(question=t.get("question"), sim=round(s, 3), answer=t.get("answer", "")[:300],
                                              score=t.get("final_score") or t.get("scores"), file=os.path.basename(p)))
        inp["experience"].sort(key=lambda e: -e["sim"])
        inp["experience"] = inp["experience"][:3]
        # 已有经验 2：训练好的智能体拼出来的候选
        if os.path.exists(os.path.join(run_dir, "meta.json")):
            try:
                from .trainer import World, generate
                cats = list(World.load(run_dir).categories)
                cat = topic if topic in cats else None
                if cat is None and cats:
                    best = max(cats, key=lambda c: relation.cos(q, c))
                    if relation.cos(q, best) >= 0.2 or answer.qtype(q) == "计算":
                        cat = best
                inp["agent_categories"] = cats
                if cat:
                    inp["agent_outputs"] = [dict(text=r["text"], agent=r["agent"]) for r in generate(run_dir, cat, q, n=3, samples=8)]
            except BaseException as e:   # generate 找不到类型时会 SystemExit
                inp["agent_error"] = str(e)[:120]
    return inp


# ───────────────────────── ENCODER ─────────────────────────
def encode(inp, term=None):
    q = inp["question"]
    kws = keywords(q)
    term = term or answer.main_term(q, kws)
    texts = [k["text"] for k in inp["knowledge"]]
    want, why = entity.target_type(q, texts, term)
    units = []
    for k in inp["knowledge"]:
        t, conf, cues = entity.type_of(k["text"], term)
        units.append(dict(k, etype=t, cues=cues, complete=answer.is_complete(k["text"]) or k["topic"] == "材料",
                          status=answer.status_of(k["text"], term), vec=relation.grams(k["text"])))
    enc = dict(question=q, qtype=answer.qtype(q), keywords=kws, term=term, target=want, target_why=why,
               qvec=relation.grams(q + " " + " ".join(kws)), units=units, core=inp.get("core"))
    core = inp.get("core")
    if core is not None and units:
        import numpy as np
        v = core.score("V", (term or "") + " " + q, [u["text"] for u in units])
        z = (v - v.mean()) / (v.std() + 1e-9)
        for u, zz in zip(units, z):
            u["nv"] = float(zz)       # 评估神经元给每句的分（相对）
    return enc


# ───────────────────────── EVALUATOR ─────────────────────────
def evaluate(cand, enc):
    """cand: 一组句子（units 的下标）。返回 (总分, 各项分, 理由)。"""
    us = [enc["units"][i] for i in cand]
    if not us:
        return -1.0, {}, ["空"]
    why = []
    ok_ent = [enc["target"] == "未知" or u["etype"] in (enc["target"], "未知") for u in us]
    # 不同实体的句子：字面再像也不算相关（防"语义污染"）
    rel = [relation.cos(enc["qvec"], u["vec"]) if ok else 0.0 for u, ok in zip(us, ok_ent)]
    on_term = [u for u, ok in zip(us, ok_ent) if ok and (not enc["term"] or enc["term"] in u["text"] or u["etype"] == enc["target"])]
    cover = sum(1 for w in enc["keywords"] if any(w in u["text"] for u in on_term)) / max(1, len(enc["keywords"]))
    s_rel = 0.6 * (sum(rel) / len(rel)) / 0.5 + 0.4 * cover
    s_reason = sum(1 for u in us if u["complete"]) / len(us)
    pairs = list(zip(us, us[1:]))
    rels = [relation.classify(a["text"], b["text"])[0] for a, b in pairs]
    if any(r == "无关" for r in rels):
        why.append(f"{sum(r == '无关' for r in rels)} 处相邻句子无关")
    s_logic = 1.0 if not pairs else sum(r != "无关" for r in rels) / len(pairs)
    contra = 0
    for i in range(len(us)):
        for j in range(i + 1, len(us)):
            if relation.entail([us[i]["text"]], us[j]["text"])["verdict"] == "矛盾":
                contra += 1
                why.append(f"「{us[i]['text'][:14]}…」和「{us[j]['text'][:14]}…」矛盾")
    s_contra = 1.0 / (1 + contra)
    srcs = {u["source"] for u in us}
    s_evid = 0.5 * min(1.0, len(srcs) / 2) + 0.5 * sum(u["complete"] for u in us) / len(us)
    s_ent = sum(1 for u in us if enc["target"] == "未知" or u["etype"] in (enc["target"], "未知")) / len(us)
    if s_ent < 1:
        why.append("混进了别的实体：" + "、".join({u["etype"] for u in us if u["etype"] not in (enc["target"], "未知")}))
    if enc["qtype"] in ("看法", "说明"):
        sts = {u["status"] for u in us}
        have = ("事实/定义" in sts) + ("已证明" in sts) + any(x.startswith("未") for x in sts)
        s_evid *= (0.55 + 0.15 * have)   # 定义 / 已证明 / 未证明 三类都有，才说得清、分得清
        if have < 3:
            why.append("缺少" + "、".join(n for n, ok in (("定义", "事实/定义" in sts), ("已证明的", "已证明" in sts),
                                                     ("未证明的", any(x.startswith("未") for x in sts))) if not ok))
    import math
    nvs = [u.get("nv") for u in us if u.get("nv") is not None]
    s_neuro = 1 / (1 + math.exp(-sum(nvs) / len(nvs))) if nvs else None
    sc = dict(相关性=round(min(1.5, s_rel), 3), 合理性=round(s_reason, 3), 逻辑=round(s_logic, 3),
              无矛盾=round(s_contra, 3), 证据支持=round(s_evid, 3), 实体一致=round(s_ent, 3))
    if s_neuro is not None:
        sc["神经评估"] = round(s_neuro, 3)
    total = sum(W_EVAL.get(k, 0.5) * v for k, v in sc.items()) / sum(W_EVAL.get(k, 0.5) for k in sc)
    total *= s_ent ** 2                 # 实体不一致是硬伤
    total -= 0.03 * max(0, len(us) - 5)   # 太长也扣一点
    return round(total, 4), sc, why


# ───────────────────────── PREFRONTAL ─────────────────────────
class Prefrontal:
    def __init__(self, enc, k=5, seed=0):
        self.enc, self.k = enc, k
        self.rng = random.Random(seed)
        n = len(enc["units"])
        self.rank = sorted(range(n), key=lambda i: -relation.cos(enc["qvec"], enc["units"][i]["vec"]))
        self.memory = []     # 工作记忆：[(score, cand, sc, why, made_by)]

    # 拼接神经元：选择、组合、重排
    def splice(self):
        out = []
        top = [i for i in self.rank if self.enc["units"][i]["complete"]][: self.k * 3]
        out.append(("拼接·按相关性", self._dedup(top)[: self.k]))
        same = [i for i in top if self.enc["units"][i]["etype"] in (self.enc["target"], "未知")]
        out.append(("拼接·同实体", self._dedup(same)[: self.k]))
        core = self.enc.get("core")
        if core is not None and top:
            # 拼接神经元链：从最贴题的一句出发，每步让拼接神经元挑"接下来最该接哪句"
            chain, pool = [top[0]], [i for i in top[1:]]
            while pool and len(chain) < self.k:
                sc = core.score("B", self.enc["units"][chain[-1]]["text"], [self.enc["units"][i]["text"] for i in pool])
                chain.append(pool.pop(int(sc.argmax())))
            out.append(("拼接·神经元链", self._dedup(chain)))
        if self.memory:
            best = list(self.memory[0][1])
            out.append(("拼接·重排", sorted(best, key=lambda i: (self.enc["units"][i]["status"] != "事实/定义", -relation.cos(self.enc["qvec"], self.enc["units"][i]["vec"])))))
        return out

    # 想象神经元：创造假设、生成新组合
    def imagine(self):
        out = []
        pool = [i for i in self.rank[: self.k * 6] if self.enc["units"][i]["complete"]]
        if len(pool) >= 2:
            out.append(("想象·随机方向", self._dedup(self.rng.sample(pool, min(len(pool), self.k)))))
        # 假设：把"如果 / 若"这类条件句和定义句放在一起，看能不能撑起一个新的说法
        cond = [i for i in pool if re.search(r"如果|若|假设|假如", self.enc["units"][i]["text"])]
        defs = [i for i in pool if self.enc["units"][i]["status"] in ("事实/定义", "已证明")]
        if cond and defs:
            out.append(("想象·假设", self._dedup(defs[:2] + cond[:2])))
        return out

    # 修改神经元：删除、替换、变异
    def modify(self):
        out = []
        if not self.memory:
            return out
        _, best, sc, why, _ = self.memory[0]
        best = list(best)
        if len(best) > 2:
            worst = min(best, key=lambda i: relation.cos(self.enc["qvec"], self.enc["units"][i]["vec"]))
            out.append(("修改·删除", [i for i in best if i != worst]))
        rest = [i for i in self.rank[: self.k * 6] if i not in best and self.enc["units"][i]["complete"]]
        if rest and best:
            j = self.rng.randrange(len(best))
            nb = best[:]
            nb[j] = self.rng.choice(rest)
            out.append(("修改·替换", self._dedup(nb)))
        if len(best) > 1:
            nb = best[:]
            self.rng.shuffle(nb)
            out.append(("修改·变异(换序)", nb))
        return out

    def _dedup(self, idx):
        res = []
        for i in idx:
            if i not in res and all(relation.cos(self.enc["units"][i]["vec"], self.enc["units"][j]["vec"]) < 0.55 for j in res):
                res.append(i)
        return res

    def remember(self, entry, cap=6):
        if any(e[1] == entry[1] for e in self.memory):
            return
        self.memory.append(entry)
        self.memory.sort(key=lambda e: -e[0])
        del self.memory[cap:]


def think(q, store=None, run_dir=None, roots=None, web=False, topic=None, materials=None, term=None,
          rounds=8, patience=3, k=5, seed=0, log=print, save=True):
    t0 = time.time()
    trace = dict(architecture="PO-1max Neural Architecture 0.1", question=q, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    # INPUT
    inp = gather_input(q, store, run_dir, roots, web, topic, materials, term, log)
    trace["1_INPUT"] = dict(knowledge=len(inp["knowledge"]), experience=inp["experience"],
                            agent_outputs=inp["agent_outputs"], fill=inp.get("fill"), knowledge_sample=inp["knowledge"][:20],
                            disk_recall=inp.get("disk_recall"),
                            neurons=(dict(mb=inp["core"].mb, params=inp["core"].params, mix=inp["core"].mix)
                                     if inp.get("core") is not None else None))
    # ENCODER
    enc = encode(inp, term)
    trace["2_ENCODER"] = dict(qtype=enc["qtype"], keywords=enc["keywords"], term=enc["term"], target=enc["target"],
                              target_why=enc["target_why"], units=len(enc["units"]),
                              complete=sum(u["complete"] for u in enc["units"]),
                              etypes={t: sum(1 for u in enc["units"] if u["etype"] == t) for t in {u["etype"] for u in enc["units"]}})
    log(f"[编码器] 问题类型 {enc['qtype']}，实体「{enc['term']}」按「{enc['target']}」理解；材料 {len(enc['units'])} 句，完整 {trace['2_ENCODER']['complete']} 句")
    # PREFRONTAL ⇄ EVALUATOR 循环
    pf = Prefrontal(enc, k=k, seed=seed)
    loop, best_score, stale = [], -9, 0
    for r in range(1, rounds + 1):
        props = pf.splice() + pf.imagine() + pf.modify()
        tried = []
        for made_by, cand in props:
            if not cand:
                continue
            s, sc, why = evaluate(cand, enc)
            pf.remember((s, tuple(cand), sc, why, made_by))
            tried.append(dict(by=made_by, score=s, scores=sc, why=why, pick=[enc["units"][i]["text"][:40] for i in cand]))
        top = pf.memory[0] if pf.memory else None
        loop.append(dict(round=r, tried=tried, best=top[0] if top else None, best_by=top[4] if top else None))
        log(f"[前额区⇄评估器] 第 {r} 轮：试了 {len(tried)} 个候选，目前最好 {top[0] if top else '-'}（{top[4] if top else '-'}）")
        if top and top[0] > best_score + 1e-4:
            best_score, stale = top[0], 0
        else:
            stale += 1
            if stale >= patience:
                break
    trace["3_PREFRONTAL_EVALUATOR_loop"] = loop
    trace["working_memory"] = [dict(score=e[0], by=e[4], scores=e[2], why=e[3], pick=[enc["units"][i]["text"] for i in e[1]])
                               for e in pf.memory]
    # ANSWER GENERATOR
    if pf.memory and pf.memory[0][0] > 0.25:
        _, cand, sc, why, by = pf.memory[0]
        ev = [dict(enc["units"][i], rel=round(relation.cos(enc["qvec"], enc["units"][i]["vec"]), 3)) for i in cand]
    else:
        ev, sc, why, by = [], {}, ["没有足够好的候选"], None
    rels = [dict(a=a["text"][:30], b=b["text"][:30], rel=relation.classify(a["text"], b["text"])[0]) for a, b in zip(ev, ev[1:])]
    if inp["tool"]:
        # 计算题：计算工具的结果当答案；智能体自己算的拿来对照，评估器标出对错
        L = [f"问题要求：算出结果", f"答案：{inp['tool']['text']}（计算工具）"]
        qnums = set(re.findall(r"-?\d+(?:\.\d+)?", q))
        for o in [o for o in inp["agent_outputs"] if o["agent"] != "计算工具"]:
            nums = set(re.findall(r"-?\d+(?:\.\d+)?", o["text"])) - qnums
            ok = nums == {str(inp["tool"]["answer"])}   # 给出的答案只有一个，而且对
            L.append(f"智能体 {o['agent']} 自己拼的：「{o['text']}」→ {'和工具一致' if ok else '和工具不一致，不采用'}")
        text = "\n".join(L)
    else:
        text = answer.organize(q, enc["qtype"], ev, rels, enc["target"], enc["term"], materials)
    trace["4_EVALUATOR_final"] = dict(scores=sc, why=why, chosen_by=by)
    trace["5_ANSWER"] = text
    trace["answer"] = text
    trace["final_score"] = best_score
    trace["seconds"] = round(time.time() - t0, 2)
    for e in ev:
        e.pop("vec", None)
    trace["evidence"] = [{k: v for k, v in e.items() if k != "vec"} for e in ev]
    if save and run_dir:
        trace["trace_file"] = answer.save_trace(trace, run_dir, "think_" + q)
    return text, trace
