"""E-IO 命令行 / EXE 入口。

  eio init                          生成示例数据
  eio train                         训练（多进程用 CPU，数据和权重都在硬盘）
  eio train --free --keep-mutations 不设限：随机信息 + 篡改，并把"篡改后更好"的句子写回知识库
  eio crawl -t 天气 -u <网址>        爬虫：抓网页文字存进硬盘知识库
  eio evolve -t 天气 --cycles 3      自己抓 → 自己存 → 自己训练，循环演化
  eio store                         看知识库里有什么
  eio gen -c 天气 -p 下雨了           生成
  eio report / eio mutations         训练报告 / 篡改实验报告
  eio serve --port 8000             启动 HTTP API
  eio                               不带参数（双击 EXE）进入中文菜单
"""
import argparse
import json
import os
import sys

from . import __version__
from .samples import CORPUS, TRAIN

BANNER = r"""
  ███████       ██  ██████
  ██            ██ ██    ██
  █████  █████  ██ ██    ██
  ██            ██ ██    ██
  ███████       ██  ██████    E-IO v{v}  自选 · 自拼 · 自评 · 篡改 · 抓取 · 演化
"""
DEF_STORE = os.path.join("eio_data", "store.db")


def _utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass


def cmd_init(args):
    d = args.dir
    os.makedirs(os.path.join(d, "corpus"), exist_ok=True)
    with open(os.path.join(d, "train.jsonl"), "w", encoding="utf-8") as f:
        for i, (c, p, t) in enumerate(TRAIN):
            f.write(json.dumps({"id": i, "category": c, "prompt": p, "target": t}, ensure_ascii=False) + "\n")
    for c, lines in CORPUS.items():
        with open(os.path.join(d, "corpus", f"{c}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print(f"[E-IO] 示例数据已生成：{d}/train.jsonl（{len(TRAIN)} 道题）和 {d}/corpus/（{len(CORPUS)} 个类型）")


def _train_kwargs(args):
    return dict(generations=args.generations, gen_epochs=args.gen_epochs, agents=args.agents,
                threshold=args.threshold, read_threshold=args.read_threshold, grab=args.grab,
                peer=args.peer, w_style=args.style, judge=args.judge, seed=args.seed, jieba=args.jieba,
                max_len=args.max_len, lr=args.lr, shape=args.shape, free=args.free, wild=args.wild,
                mutate=args.mutate, keep_mutations=args.keep_mutations, workers=args.workers,
                cpu=args.cpu, max_vocab=args.max_vocab, max_items=args.max_items,
                select=not args.no_select, guard=not args.no_guard, reason_mid=not args.no_reason,
                mature=args.mature, tools=tuple(args.tools) if args.tools else None, save_every=args.save_every,
                disk=not getattr(args, "in_ram", False), ram_mb=getattr(args, "ram_mb", None))


def cmd_train(args):
    from .trainer import train
    data = args.data if args.data and os.path.exists(args.data) else None
    store = args.store if args.store and (os.path.exists(args.store) or args.keep_mutations) else None
    if not data and not store:
        print("[E-IO] 没有数据：先运行 `eio init`（示例数据）或 `eio crawl`（抓网页）。")
        return
    if args.fill:
        _fill_all(args, data)
        store = args.store
    train(data, args.corpus, args.out, store_path=store, topics=args.topic or None, resume=args.resume,
          **_train_kwargs(args))
    print(f"[E-IO] 已保存到 {args.out}/（world.pkl, agents/*.npz + *.rows.db, phrases.db, meta.json, history.csv, mutations.jsonl）")


def _fill_all(args, data):
    """训练前：每个类型检查知识够不够，不够就 硬盘 → 网络 自动补。"""
    from .learn import fill_gap
    from .store import Store
    from .trainer import load_jsonl
    st = Store(args.store)
    topics = list(args.topic or [])
    if not topics:
        topics = sorted({i["category"] for i in load_jsonl(data)} | set(st.topics()))
    for t in topics:
        fill_gap(st, t, t, roots=args.roots, web=not args.no_web, sources=args.source, pages=args.pages_fill,
                 min_hits=args.min_hits)
    st.close()


def cmd_local(args):
    from .local import LocalCrawler
    from .store import Store
    st = Store(args.store)
    LocalCrawler(st, args.roots, topic=args.topic, max_files=args.max_files).index()
    st.close()


def cmd_learn(args):
    from .learn import fill_gap
    from .store import Store
    st = Store(args.store)
    rep = fill_gap(st, args.topic, args.prompt or args.topic, roots=args.roots, web=not args.no_web,
                   sources=args.source, pages=args.pages_fill, min_hits=args.min_hits)
    if args.promote:
        print(f"[E-IO] 临时调入的 {st.cache_promote(args.topic)} 句已永久存进知识库")
    st.close()
    return rep


def ask(run, category, prompt, store_path=DEF_STORE, roots=None, web=True, sources=("search", "wiki"), pages=3,
        min_hits=20, data="data/train.jsonl", quick_gens=6, quick_epochs=10, n=5, log=print, retrain=True):
    """不够就学：查知识库 → 不够自动补（硬盘 → 网络）→ 用新知识快速续训 → 回答。"""
    from .learn import fill_gap
    from .store import Store
    from .trainer import World, generate, train
    st = Store(store_path)
    rep = fill_gap(st, category, prompt, roots=roots, web=web, sources=sources, pages=pages, min_hits=min_hits, log=log)
    st.close()
    known = os.path.exists(os.path.join(run, "meta.json")) and category in World.load(run).categories
    if rep["local"] or rep["web"] or not known or retrain:
        log(f"[E-IO] 用新知识续训 {quick_gens} 代 × {quick_epochs} 轮 …")
        train(data if data and os.path.exists(data) else None, None, run, store_path=store_path,
              resume=os.path.exists(os.path.join(run, "meta.json")), log=log,
              generations=quick_gens, gen_epochs=quick_epochs, focus={category: rep["keywords"] or [category]})
    return rep, generate(run, category, prompt, n=n)


def cmd_ask(args):
    rep, res = ask(args.run, args.category, args.prompt, args.store, args.roots, not args.no_web, args.source,
                   args.pages_fill, args.min_hits, args.data, args.quick_gens, args.quick_epochs, args.n)
    print(f"\n题目：[{args.category}] {args.prompt}   （相关知识 {rep['before']} → {rep['after']} 句）")
    for i, r in enumerate(res, 1):
        print(f" {i}. {r['text']}   ({r['agent']} 可读{r['read']:.2f} 贴题{r['topical']:.2f})")


def cmd_search(args):
    from .browse import SearchBrowser
    from .store import Store
    st = Store(args.store)
    SearchBrowser(st, args.topic, engine=args.engine, results=args.results, open_pages=args.open,
                  delay=args.delay, respect_robots=not args.ignore_robots, strict=args.strict_robots).run(args.query)
    st.close()


def cmd_harvest(args):
    from . import browse
    from .harvest import harvest
    from .store import Store
    if args.searx:
        browse.SEARX_URL = args.searx
    st = Store(args.store)
    reps = []
    try:
        for t in args.topic:
            reps.append(harvest(st, t, target=args.target, max_pages=args.max_pages, minutes=args.minutes,
                                engines=args.engine, per_site=args.per_site, follow=args.follow, wiki=args.wiki,
                                threads=args.threads, delay=args.delay, respect_robots=not args.ignore_robots,
                                strict=args.strict_robots))
    finally:
        st.close()
    print(f"[E-IO] 大量抓取合计：新存 {sum(r['new'] for r in reps)} 句，打开 {sum(r['pages'] for r in reps)} 页，"
          f"来自 {sum(r['sites'] for r in reps)} 个网站（按主题分别计）")
    if args.train:
        print("[E-IO] 接着训练：")
        cmd_quick(argparse.Namespace(data="", math=False, roots=None, store=args.store, out=args.run,
                                     generations=args.generations, gen_epochs=args.gen_epochs, cpu=args.cpu,
                                     corpus="", no_neuro=False, mb=400, ram_mb=args.ram_mb, no_probe=False,
                                     max_files=0, harvest=None, _topics=args.topic))
    return reps


def reason(topic, queries=None, must=None, n=10, variants=24, run="runs/eio", store_path=DEF_STORE,
           train_first=True, quick_gens=8, quick_epochs=10, data="data/train.jsonl", open_pages=5, log=print):
    """看别人怎么说 → 自己拼 → 自己篡改（可加别的字）→ 和原句配比 → 找原因 → 记成规律。"""
    from .reason import Reasoner
    from .store import Store
    st = Store(store_path)
    if queries:
        from .browse import SearchBrowser
        SearchBrowser(st, topic, open_pages=open_pages, log=log).run(queries)
    if not st.sentences(topic):
        st.close()
        raise SystemExit(f"[E-IO] 知识库里没有「{topic}」的句子。加 --query 让它先去搜，例如 --query \"Claude 评价\"")
    st.close()
    if train_first:
        from .trainer import train
        log(f"[E-IO] 先用「{topic}」的说法训练智能体 {quick_gens} 代 × {quick_epochs} 轮，让它学会自己拼 …")
        train(data if data and os.path.exists(data) else None, None, run, store_path=store_path,
              resume=os.path.exists(os.path.join(run, "meta.json")), log=log,
              generations=quick_gens, gen_epochs=quick_epochs, focus={topic: must or [topic]})
    st = Store(store_path)
    R = Reasoner(st, topic, run=run, log=log)
    cases, concl = R.run_all(n=n, must=must, variants=variants, out=os.path.join(run, "reasoning.jsonl"))
    st.close()
    return cases, concl


def cmd_reason(args):
    cases, concl = reason(args.topic, args.query, args.must, args.n, args.variants, args.run, args.store,
                          not args.no_train, args.quick_gens, args.quick_epochs, args.data, args.open)
    key = sum(1 for c in cases if c["verdict"].startswith("字面几乎一样"))
    print(f"\n== 推理结论（「{args.topic}」累计）==  这次 {len(cases)} 例里有 {key} 例：同一种语言、字差不多，意思却开始不一样了")
    for line in concl["rules"]:
        print("  · " + line)
    print(f"  推理记录：{os.path.join(args.run, 'reasoning.jsonl')}；敏感字存在知识库 drift 表，下次推理会更敏感。")


def cmd_aspects(args):
    from .aspects import analyze
    from .store import Store
    st = Store(args.store)
    if args.query:
        from .browse import SearchBrowser
        SearchBrowser(st, args.topic, open_pages=args.open, strict=args.strict_robots).run(args.query)
    sents = [r[1] for r in st.sentences(args.topic)]
    st.close()
    r = analyze(sents, args.a, args.b)
    if not r:
        print(f"[E-IO] 「{args.topic}」里含「{args.a}」或「{args.b}」的句子太少（各至少 3 句），先用 --query 多搜一点。")
        return
    print(f"\n== 视角推理：「{args.a}」vs「{args.b}」（{len(sents)} 句资料）==")
    for line in r["lines"]:
        print(line)
    if args.run:
        os.makedirs(args.run, exist_ok=True)
        with open(os.path.join(args.run, "aspects.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(topic=args.topic, **{k: v for k, v in r.items() if k != "lines"}, lines=r["lines"]),
                               ensure_ascii=False) + "\n")


def cmd_crawl(args):
    from .crawler import Crawler
    from .store import Store
    st = Store(args.store)
    cr = Crawler(st, args.topic, max_pages=args.pages, delay=args.delay, same_site=not args.any_site,
                 include=args.include, max_depth=args.depth, respect_robots=not args.ignore_robots)
    urls = list(args.url or [])
    if args.urls_file:
        with open(args.urls_file, encoding="utf-8") as f:
            urls += [l.strip() for l in f if l.strip().startswith("http")]
    if urls:
        cr.seed(urls)
    cr.run()
    st.close()


def cmd_store(args):
    from .store import Store
    if not os.path.exists(args.store) and not args.add:
        print(f"[E-IO] 知识库还不存在：{args.store}（先 `eio crawl` / `eio search`，或用 --add 手动加）")
        return
    st = Store(args.store)
    print(f"\n== 硬盘知识库 {args.store}（{os.path.getsize(args.store) / 1024:.0f} KB）==")
    for s in st.stats():
        print(f" [{s['topic']}] {s['sentences']} 句（网上 {s['crawl']} · 硬盘 {s['local']} · 篡改留存 {s['mutation']} · "
              f"手动 {s['manual']} · 临时调用 {s['cache']}）"
              f" · {s['pages']} 页 · 待抓 {s['queue']}")
        if args.show:
            for _, t, src in st.sentences(s["topic"])[-args.show:]:
                print(f"     {'✎' if src == 'mutation' else '·'} {t}")
    if args.purge:
        print(f"[E-IO] 清掉过期的临时知识 {st.cache_purge()} 句")
    if args.promote:
        print(f"[E-IO] 临时调入的 {st.cache_promote()} 句已永久存进知识库")
    if args.add:
        n = st.add_sentences(args.add[0], args.add[1:], "manual")
        print(f"[E-IO] 手动加入 {n} 句到 [{args.add[0]}]")
    st.close()


def cmd_teacher(args):
    """接外部 API 当老师：写答案 → 存知识库 → 训练时变成题。"""
    from . import teacher
    cfg = teacher.load(args.config, base_url=args.base_url, model=args.model, key_env=args.key_env)
    if args.save:
        teacher.save({k: v for k, v in cfg.items() if k != "api_key" or v}, args.config)
        print(f"[E-IO] 老师配置已存到 {args.config}（钥匙请放环境变量 {cfg['key_env']}）")
    if args.test:
        try:
            print(f"[E-IO] 连接 {cfg['base_url']} · 模型 {cfg['model']} → {teacher.chat(cfg, '用一句话说说什么是学习')}")
        except Exception as e:
            print(f"[E-IO] 连不上：{e}")
        return
    prompts = list(args.prompt or [])
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            prompts += [l.strip() for l in f if l.strip()]
    if not prompts:
        if not args.save:
            print("[E-IO] 给我题目：-p 题目1 题目2 ... 或 --file 题目.txt")
        return
    from .store import Store
    st = Store(args.store)
    print(f"[E-IO] 老师 {cfg['model']} 开始写答案（{len(prompts)} 题）→ [{args.topic}]")
    n, _ = teacher.teach(st, args.topic, prompts, cfg)
    st.close()
    print(f"[E-IO] 存进知识库 {n} 句。接着训练：E-IO train --data 默认 即会读到；或 E-IO ask -c {args.topic} -p ...")


def cmd_probe(args):
    from .probe import run_probe
    from .store import Store
    os.makedirs(args.run, exist_ok=True)
    st = Store(args.store)
    try:
        run_probe(args.run, st, web=not args.no_web)
    finally:
        st.close()


def cmd_answer(args):
    from .answer import build, save_trace
    from .learn import fill_gap
    from .store import Store
    st = Store(args.store)
    try:
        if not args.no_web:
            fill_gap(st, args.topic or args.question[:6], args.question, web=True)
        ans, tr = build(args.question, store=st, term=args.term)
        print(ans)
        print("各环节评分：", tr["scores"])
        if args.run:
            print("过程存档：", save_trace(tr, args.run))
    finally:
        st.close()


def cmd_think(args):
    from .brain import think
    from .store import Store
    st = Store(args.store)
    try:
        ans, tr = think(args.question, store=st, run_dir=args.run, roots=args.roots, web=args.web, topic=args.topic,
                        term=args.term, rounds=args.rounds)
    finally:
        st.close()
    print("\n" + ans)
    print("\n评估器打分：", tr["4_EVALUATOR_final"]["scores"], "；问题：", "；".join(tr["4_EVALUATOR_final"]["why"]) or "无")
    if tr.get("trace_file"):
        print("完整思考过程：", tr["trace_file"])


def cmd_neuro(args):
    from .neuro import train
    from .store import Store
    st = Store(args.store)
    try:
        nc = train(st, os.path.join(args.run, "neuro"), mb=args.mb, H=args.hidden, epochs=args.epochs,
                   time_limit=args.time_limit)
    finally:
        st.close()
    ex = nc.stats.get("exam", {})
    print("[神经元] 考试（留出的句子，从没练过）：")
    for k, v in ex.items():
        print(f"  {k}：{v}")


def cmd_params(args):
    from .params import count, human
    r = count(args.run)
    if not r["agents"]:
        print(f"[E-IO] {args.run} 里没有模型")
        return
    for a in r["agents"]:
        print(f"  {a['agent']}：词组 {a['vocab']}，类型 {a['categories']}，参数容量 {human(a['capacity'])}，"
              f"真正练到的 {human(a['trained'])}（{a['share']:.1%}）")
    nj = os.path.join(args.run, "neuro", "neuro.json")
    if os.path.exists(nj):
        with open(nj, encoding="utf-8") as f:
            n = json.load(f)
        print(f"  内存神经元：{n['mb']}MB，{human(n['params'])} 个参数（输入 {n['D']:,} × 隐藏 {n['H']} + 3×{n['H']}²），练过的输入行 {n['trained_rows']:,}；知识在硬盘，不占这块")
    print(f"[E-IO] {args.run}：智能体参数容量合计 {human(r['capacity'])}（{r['capacity']:,}），真正练到的 {human(r['trained'])}（{r['trained']:,}）")
    print("       参数量由词组数决定（每个智能体 ≈ 2 × 词组数²），CPU 只决定练得多快，不决定模型多大。")


def cmd_update(args):
    from .update import check, update
    if args.check:
        check()
    else:
        update(force=args.force)


def cmd_quick(args):
    """一键训练：把资料文件夹拖进来 → 编进知识库 → 训练（能接着上次练）→ 严格测试。"""
    from .local import LocalCrawler
    from .store import Store
    from .trainer import train
    print("===== E-IO 一键训练 =====")
    data = args.data if args.data and os.path.exists(args.data) else None
    if args.math and not data:
        from .mathdata import write
        write("data_math", 600, 0)
        data = os.path.join("data_math", "train.jsonl")
        print(f"[1/4] 生成数学题库 {data}")
    topics = list(getattr(args, "_topics", None) or [])
    if getattr(args, "harvest", None):
        from .harvest import harvest
        st = Store(args.store)
        for t in args.harvest:
            print(f"[1/4] 自己上网大量抓「{t}」（维基以外，聚合搜索）")
            harvest(st, t, target=800, max_pages=80, minutes=10)
        topics = st.topics()
        st.close()
    if args.roots:
        st = Store(args.store)
        print(f"[1/4] 本地爬虫：把 {'、'.join(args.roots)} 编进知识库（只读新文件和改过的文件）")
        LocalCrawler(st, args.roots, max_files=args.max_files).index()
        topics = st.topics()
        st.close()
    if not data and not topics:
        print("[E-IO] 没有资料：把放 .txt/.md/.docx 等文件的文件夹拖到 E-IO.exe 上，或运行 E-IO quick --roots 文件夹")
        return
    resume = os.path.exists(os.path.join(args.out, "meta.json"))
    print(f"[2/4] {'接着上次' if resume else '从头'}训练 {args.out}：{args.generations} 代，CPU {args.cpu:.0%}")
    train(data, args.corpus if data and os.path.isdir(args.corpus) else None, args.out,
          store_path=args.store if topics else None, resume=resume,
          generations=args.generations, gen_epochs=args.gen_epochs, cpu=args.cpu,
          tools=("math",) if args.math else None, save_every=5, ram_mb=args.ram_mb)
    if not args.no_neuro and topics:
        print("[2b] 内存神经元：从硬盘知识学调用 / 拼接 / 评估")
        try:
            cmd_neuro(argparse.Namespace(run=args.out, store=args.store, mb=args.mb, hidden=256, epochs=2, time_limit=None))
        except SystemExit as e:
            print(e if e.code not in (None, 0) else "", "（跳过神经元，先接着用字面方法）")
    print("[3/4] 参数量：")
    cmd_params(argparse.Namespace(run=args.out))
    if not args.no_probe:
        print("[4/4] 严格测试 + 回归复测")
        from .probe import run_probe
        st = Store(args.store)
        try:
            run_probe(args.out, st, web=False)
        finally:
            st.close()
    print(f"\n[E-IO] 完成。问它：E-IO think \"你的问题\" --run {args.out}")


def cmd_math_data(args):
    from .mathdata import write
    n = write(args.dir, args.n, args.seed)
    print(f"[E-IO] 数学推理题库已生成：{args.dir}/train.jsonl（{n} 道题，类型 加减/乘除/应用题/方程/规律）和 {args.dir}/corpus/")
    print(f"       训练 PO-1max：E-IO train --data {args.dir}/train.jsonl --corpus {args.dir}/corpus --out runs/PO-1max --tools math --generations 0")


def cmd_evolve(args):
    """自己抓 → 自己存 → 自己训练，循环 N 轮。"""
    from .crawler import Crawler
    from .store import Store
    from .trainer import train
    for cyc in range(1, args.cycles + 1):
        print(f"\n===== 演化循环 {cyc}/{args.cycles} =====")
        st = Store(args.store)
        for t in args.topic:
            if args.roots:  # 先翻自己的硬盘
                from .local import recall
                from .learn import keywords
                recall(st, args.roots, [t] + keywords(t), t)
            cr = Crawler(st, t, max_pages=args.pages, delay=args.delay, max_depth=args.depth, include=args.include)
            if cyc == 1 and args.url:
                cr.seed(args.url)
            cr.run()
        st.close()
        data = args.data if args.data and os.path.exists(args.data) else None
        train(data, args.corpus, args.out, store_path=args.store, topics=None,
              resume=(cyc > 1 or args.resume), **_train_kwargs(args))
    print(f"\n[E-IO] 演化完成。`eio report --run {args.out}` 看结果，`eio mutations --run {args.out}` 看篡改实验。")


def cmd_gen(args):
    from .trainer import generate
    res = generate(args.run, args.category, args.prompt, n=args.n, agent=args.agent, ref=args.ref,
                   mutate_rate=args.mutate)
    print(f"\n题目：[{args.category}] {args.prompt}")
    for i, r in enumerate(res, 1):
        extra = f" 像参考{r['meaning']:.2f}" if r["meaning"] is not None else ""
        ops = f" 篡改:{'/'.join(r['ops'])}" if r["ops"] else ""
        print(f" {i}. {r['text']}   ({r['agent']} 可读{r['read']:.2f} 贴题{r['topical']:.2f}{extra}{ops})")


def _demo_model():
    """自带的已训练模型：源码里在 models/demo，EXE 里打包在临时目录。"""
    for base in (getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "."):
        if base and os.path.exists(os.path.join(base, "models", "demo", "meta.json")):
            return os.path.join(base, "models", "demo")
    return "models/demo"


def cmd_serve(args):
    from .server import serve
    run = args.run or ("runs/eio" if os.path.exists("runs/eio/meta.json") else _demo_model())
    port = int(os.environ.get("PORT", args.port))
    serve(run, args.host, port, args.store, args.roots, not args.no_web)


def cmd_report(args):
    meta_p = os.path.join(args.run, "meta.json")
    if not os.path.exists(meta_p):
        print(f"[E-IO] {args.run} 里还没有训练结果，先运行 `eio train`。")
        return
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    hist = meta.get("history", [])
    last = hist[-1] if hist else {}
    print(f"\n== E-IO 训练报告（{last.get('gen', 0)} 代 / {last.get('epochs', 0)} 轮）==")
    for a in meta["agents"]:
        n = a["name"]
        line = (f" {n}: 成功率 {last.get(n + '_success', 0):.0%} | 意思 {last.get(n + '_meaning', 0):.2f} | "
                f"可读 {last.get(n + '_read', 0):.2f} | 风格 {last.get(n + '_style', 0):+.2f} | "
                f"差距 {last.get(n + '_gap', 0):+.0%}")
        if a.get("mut"):
            line += f" | 篡改率 {a['mut']:.0%}（平均影响 {a['mut_gain']:+.3f}）"
        if len(a.get("lineage", [])) > 1:
            line += f" | 家谱 {''.join(a['lineage'])}"
        print(line)
    print("\n== 每道题最好的成功输出（不用一模一样，意思对就行）==")
    for b in sorted(meta["best"], key=lambda x: -x["reward"])[: args.limit]:
        print(f" [{b['agent'][-1]}] {b['prompt']}\n     标准：{b['target']}\n     输出：{b['text']}"
              f"   (意思{b['meaning']:.2f} 可读{b['read']:.2f})")


def cmd_mutations(args):
    p = os.path.join(args.run, "mutations.jsonl")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        print("[E-IO] 还没有篡改记录。训练时加 --mutate 0.1 或 --free。")
        return
    ev = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    up = [e for e in ev if e["delta"] > 0]
    down = [e for e in ev if e["delta"] < 0]
    print(f"\n== 篡改实验：共 {len(ev)} 次，变好 {len(up)}（{len(up) / len(ev):.0%}），变差 {len(down)} ==")
    by = {}
    for e in ev:
        for op in e["ops"]:
            d = by.setdefault(op, [0, 0, 0.0])
            d[0] += 1; d[1] += e["delta"] > 0; d[2] += e["delta"]
    print(" 各种篡改的效果：")
    for op, (n, u, s) in sorted(by.items(), key=lambda x: -x[1][2] / x[1][0]):
        print(f"   {op:<4} {n:>5} 次  变好 {u / n:>4.0%}  平均影响 {s / n:+.3f}")
    print("\n 篡改后反而更好的例子：")
    for e in sorted(up, key=lambda e: -e["delta"])[: args.limit]:
        print(f"   {e['before']}  →  {e['after']}   ({'/'.join(e['ops'])} {e['delta']:+.2f}{' ✓成功' if e['ok'] else ''})")
    print("\n 篡改后变糟的例子：")
    for e in sorted(down, key=lambda e: e["delta"])[: args.limit]:
        print(f"   {e['before']}  →  {e['after']}   ({'/'.join(e['ops'])} {e['delta']:+.2f})")


def _add_fill_args(s):
    s.add_argument("--roots", action="append", help="本地爬虫翻哪些硬盘目录（可多次），如 D:\\资料")
    s.add_argument("--no-web", action="store_true", help="只翻硬盘，不上网")
    s.add_argument("--source", action="append", choices=["search", "wiki", "baike"], help="上网补知识的来源（默认 search 搜索浏览器 + wiki）")
    s.add_argument("--pages-fill", type=int, default=3, help="每个关键词最多抓几页")
    s.add_argument("--min-hits", type=int, default=20, help="相关句子少于这个数就算'知识不够'")


def _add_train_args(s):
    s.add_argument("--data", default="data/train.jsonl")
    s.add_argument("--corpus", default="data/corpus", help="每个类型一个 .txt")
    s.add_argument("--store", default=DEF_STORE, help="硬盘知识库（爬虫存的信息）")
    s.add_argument("--out", default="runs/eio")
    s.add_argument("--resume", action="store_true", help="接着上次的权重继续训练（新词组会自动扩容）")
    s.add_argument("--fill", action="store_true", help="训练前检查每个类型知识够不够，不够自动补（硬盘 → 网络）")
    s.add_argument("--generations", type=int, default=None, help="代数（默认 20；0 = 不限制，一直练到 Ctrl+C 或 STOP 文件）")
    s.add_argument("--gen-epochs", type=int, default=None, help="每代训练几轮（默认 10）")
    s.add_argument("--agents", type=int, default=None, help="几个智能体互相比较（默认 3）")
    s.add_argument("--threshold", type=float, default=None, help="意思相似度达到多少算'像'（默认 0.45，只用来统计成功率，不挡推理）")
    s.add_argument("--read-threshold", type=float, default=None, help="可读性达到多少算'能看懂'（默认 0.5，只用来统计）")
    s.add_argument("--grab", type=int, default=None, help=">0 时自己挑 N 份资料组成词组池")
    s.add_argument("--peer", type=float, default=None, help="向别人的成功学习的力度（默认 0.5）")
    s.add_argument("--style", type=float, default=None, help="风格权重（默认 0.3）")
    s.add_argument("--free", action="store_true", help="不设限：混入随机信息 + 篡改，篡改率最高可进化到 90%%")
    s.add_argument("--wild", type=float, default=None, help="每次有多大概率混入随机信息（--free 时默认 0.3）")
    s.add_argument("--mutate", type=float, default=None, help="初始篡改率（--free 时默认 0.15）")
    s.add_argument("--keep-mutations", action="store_true", help="篡改后更好的句子写回硬盘知识库")
    s.add_argument("--workers", type=int, default=None, help="CPU 进程数（默认按 --cpu 自动）")
    s.add_argument("--cpu", type=float, default=None, help="给 AI 用多少比例的 CPU 核心（默认 1.0 = 全部）")
    s.add_argument("--max-vocab", type=int, default=None, help="词组上限（默认 3000；硬盘模式下越大只多占硬盘）")
    s.add_argument("--ram-mb", type=float, default=None, help="词组联想在内存里最多缓存多少 MB（所有智能体合计，默认 256）")
    s.add_argument("--in-ram", action="store_true", help="旧方式：词组和联想表整块放内存")
    s.add_argument("--max-items", type=int, default=None, help="每代最多练多少道题（默认 400）")
    s.add_argument("--no-select", action="store_true", help="关闭淘汰 / 变异后代")
    s.add_argument("--judge", choices=["ngram", "embed"], default=None)
    s.add_argument("--max-len", type=int, default=None)
    s.add_argument("--lr", type=float, default=None)
    s.add_argument("--shape", type=float, default=None)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--jieba", action="store_true", help="用 jieba 分词（需安装）")
    s.add_argument("--no-guard", action="store_true", help="关闭防骗评审（隐藏考官 + 作弊扣分 + 回滚）")
    s.add_argument("--no-reason", action="store_true", help="关闭训练中途的自己拼推理")
    s.add_argument("--tools", nargs="+", choices=["math"], help="给模型配工具：math = 计算器（PO-1max 数学推理用）")
    s.add_argument("--save-every", type=int, default=None, help="轮数不限制时每几代存一次（默认 5）")
    s.add_argument("--mature", type=float, default=None, help="成功率到多少算'成熟一半'，开始加推理（默认 0 = 没有门槛）")


def build_parser():
    p = argparse.ArgumentParser(prog="eio", description="E-IO：自选自拼、按意思评分、篡改实验、爬虫抓取、自我演化。")
    p.add_argument("--version", action="version", version=f"E-IO {__version__}")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("init", help="生成示例数据")
    s.add_argument("--dir", default="data")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("train", help="训练 / 演化")
    _add_train_args(s)
    _add_fill_args(s)
    s.add_argument("-t", "--topic", action="append", help="只用知识库里的这些类型")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("crawl", help="爬虫：抓网页存进硬盘知识库")
    s.add_argument("-t", "--topic", required=True, help="存到哪个类型")
    s.add_argument("-u", "--url", action="append", help="起始网址（可多个）")
    s.add_argument("--urls-file", help="每行一个网址")
    s.add_argument("--pages", type=int, default=20)
    s.add_argument("--depth", type=int, default=2, help="从起始页往下点几层链接")
    s.add_argument("--delay", type=float, default=1.0, help="每页间隔秒数（别太快，对网站礼貌）")
    s.add_argument("--include", help="只抓网址匹配这个正则的页面")
    s.add_argument("--any-site", action="store_true", help="允许跳到别的网站")
    s.add_argument("--ignore-robots", action="store_true", help="不看 robots.txt（只对你自己的网站用）")
    s.add_argument("--store", default=DEF_STORE)
    s.set_defaults(func=cmd_crawl)

    s = sub.add_parser("store", help="查看 / 手动加入知识库")
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--show", type=int, default=0, help="每个类型显示最后 N 句")
    s.add_argument("--add", nargs="+", metavar=("类型", "句子"), help="手动加句子")
    s.add_argument("--promote", action="store_true", help="把临时调用区的知识永久存下")
    s.add_argument("--purge", action="store_true", help="清掉过期的临时知识")
    s.set_defaults(func=cmd_store)

    s = sub.add_parser("evolve", help="自己抓 → 自己存 → 自己训练，循环演化")
    _add_train_args(s)
    _add_fill_args(s)
    s.add_argument("-t", "--topic", action="append", required=True)
    s.add_argument("-u", "--url", action="append", help="第一轮的起始网址")
    s.add_argument("--cycles", type=int, default=3)
    s.add_argument("--include", help="只抓网址匹配这个正则的页面")
    s.add_argument("--pages", type=int, default=10, help="每轮每个类型抓几页")
    s.add_argument("--depth", type=int, default=2)
    s.add_argument("--delay", type=float, default=1.0)
    s.set_defaults(func=cmd_evolve)

    s = sub.add_parser("local", help="本地爬虫：把硬盘上的文本文件编进知识库（增量更新）")
    s.add_argument("--roots", action="append", required=True, help="目录或文件，可多次")
    s.add_argument("-t", "--topic", help="都归到这个类型（默认用文件夹名）")
    s.add_argument("--max-files", type=int, default=2000)
    s.add_argument("--store", default=DEF_STORE)
    s.set_defaults(func=cmd_local)

    s = sub.add_parser("learn", help="检查某个类型知识够不够，不够就 硬盘 → 网络 自动补")
    s.add_argument("-t", "--topic", required=True)
    s.add_argument("-p", "--prompt", help="具体题目（按它抽关键词）")
    s.add_argument("--promote", action="store_true", help="把硬盘临时调来的也永久存下")
    s.add_argument("--store", default=DEF_STORE)
    _add_fill_args(s)
    s.set_defaults(func=cmd_learn)

    s = sub.add_parser("ask", help="问它：知识不够先自己补、续训，再回答")
    s.add_argument("-c", "--category", required=True)
    s.add_argument("-p", "--prompt", required=True)
    s.add_argument("-n", type=int, default=5)
    s.add_argument("--run", default="runs/eio")
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--data", default="data/train.jsonl")
    s.add_argument("--quick-gens", type=int, default=6)
    s.add_argument("--quick-epochs", type=int, default=10)
    _add_fill_args(s)
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("search", help="轻量搜索浏览器：用本机网络搜索 → 打开结果页 → 存硬盘")
    s.add_argument("query", nargs="+", help="要搜的词，可以多个，如 \"Claude 评价\"")
    s.add_argument("-t", "--topic", required=True, help="存进知识库的哪个类型")
    s.add_argument("--engine", default="all", choices=["all", "bing", "360", "ddg", "sogou", "baidu", "searx", "wiki"],
                   help="all = 聚合搜索（Bing、360、DuckDuckGo、搜狗、百度轮流打头）")
    s.add_argument("--strict-robots", action="store_true", help="严格遵守 robots.txt（跳过 Bing / 360 / 搜狗 / 百度）")
    s.add_argument("--results", type=int, default=10, help="每次搜索取几条结果")
    s.add_argument("--open", type=int, default=5, help="每次搜索打开几个结果页")
    s.add_argument("--delay", type=float, default=1.0)
    s.add_argument("--ignore-robots", action="store_true")
    s.add_argument("--store", default=DEF_STORE)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("harvest", help="自己大量抓资料（维基以外）：多角度聚合搜索 → 打开很多网站 → 顺链接走一层 → 过滤乱码 → 存硬盘")
    s.add_argument("-t", "--topic", action="append", required=True, help="主题，可多次：-t 台风 -t 光合作用")
    s.add_argument("--target", type=int, default=1500, help="每个主题新存多少句就停（默认 1500）")
    s.add_argument("--max-pages", type=int, default=150, help="每个主题最多打开几页")
    s.add_argument("--minutes", type=float, default=20, help="每个主题最多抓几分钟")
    s.add_argument("--per-site", type=int, default=6, help="同一个网站最多开几页（让来源分散）")
    s.add_argument("--follow", type=int, default=1, help="顺着站内链接再走几层（0 = 不走）")
    s.add_argument("--wiki", action="store_true", help="也打开维基百科（默认不开，维基另有专门抓取）")
    s.add_argument("--threads", type=int, default=6, help="同时开几个网页")
    s.add_argument("--delay", type=float, default=1.0, help="同一网站两次访问至少隔几秒")
    s.add_argument("--engine", default="all", choices=["all", "bing", "360", "ddg", "sogou", "baidu", "searx", "wiki"])
    s.add_argument("--searx", help="自己搭的 SearXNG 地址（本身就是聚合搜索），如 http://127.0.0.1:8888")
    s.add_argument("--strict-robots", action="store_true", help="跳过 robots.txt 不允许程序搜索的引擎（Bing / 360 / 搜狗 / 百度）")
    s.add_argument("--ignore-robots", action="store_true", help="打开网页时不看 robots.txt（不建议）")
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--train", action="store_true", help="抓完接着训练（接着上次）+ 神经元 + 测试")
    s.add_argument("--run", default="models/PO-1max")
    s.add_argument("--generations", type=int, default=6)
    s.add_argument("--gen-epochs", type=int, default=8)
    s.add_argument("--cpu", type=float, default=0.75)
    s.add_argument("--ram-mb", type=float, default=256)
    s.set_defaults(func=cmd_harvest)

    s = sub.add_parser("reason", help="推理：看别人怎么说 → 自己拼 → 篡改 → 和原句配比 → 找出意思为什么变了")
    s.add_argument("-t", "--topic", required=True, help="知识库类型，如 Claude评价")
    s.add_argument("--query", action="append", help="先去搜这些词（可多次），如 \"Claude 评价\"")
    s.add_argument("--must", action="append", help="只挑含这些词的句子，如 Claude")
    s.add_argument("-n", type=int, default=10, help="推理几个例子")
    s.add_argument("--variants", type=int, default=24, help="每个例子篡改几次，挑最值得推理的一次")
    s.add_argument("--open", type=int, default=5, help="搜索时每次打开几个结果页")
    s.add_argument("--no-train", action="store_true", help="不先训练（直接用现有模型或按词组重拼）")
    s.add_argument("--quick-gens", type=int, default=8)
    s.add_argument("--quick-epochs", type=int, default=10)
    s.add_argument("--run", default="runs/eio")
    s.add_argument("--data", default="data/train.jsonl")
    s.add_argument("--store", default=DEF_STORE)
    s.set_defaults(func=cmd_reason)

    s = sub.add_parser("aspects", help="视角推理：同一个问题，A 谈价值、B 谈风险，为什么价值会长出大量子内容")
    s.add_argument("-t", "--topic", required=True)
    s.add_argument("--a", default="价值", help="A 的视角词（默认 价值）")
    s.add_argument("--b", default="风险", help="B 的视角词（默认 风险）")
    s.add_argument("--query", action="append", help="先去聚合搜索这些词")
    s.add_argument("--open", type=int, default=4)
    s.add_argument("--strict-robots", action="store_true")
    s.add_argument("--run", default="runs/eio")
    s.add_argument("--store", default=DEF_STORE)
    s.set_defaults(func=cmd_aspects)

    s = sub.add_parser("think", help="PO-1max 架构思考：输入→编码器→前额区(拼接/想象/修改/工作记忆)⇄评估器 循环→答案生成器")
    s.add_argument("question")
    s.add_argument("--run", default=os.path.join("models", "PO-1max"), help="用哪个模型（智能体 + 以前的思考记录）")
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--term", help="问题里的关键实体")
    s.add_argument("-t", "--topic")
    s.add_argument("--roots", action="append", help="先翻这些硬盘目录")
    s.add_argument("--web", action="store_true", help="知识不够时上网补")
    s.add_argument("--rounds", type=int, default=8, help="前额区和评估器最多来回几轮")
    s.set_defaults(func=cmd_think)

    s = sub.add_parser("neuro", help="训练内存神经元（调用 / 拼接 / 评估），知识留在硬盘")
    s.add_argument("--run", default=os.path.join("models", "PO-1max"))
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--mb", type=int, default=400, help="神经元占多少内存（MB）")
    s.add_argument("--hidden", type=int, default=256)
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--time-limit", type=float, default=None, help="最多练几秒")
    s.set_defaults(func=cmd_neuro)

    s = sub.add_parser("params", help="模型有多少参数（容量 / 真正练到的）")
    s.add_argument("--run", default=os.path.join("models", "PO-1max"))
    s.set_defaults(func=cmd_params)

    s = sub.add_parser("update", help="检查并更新到 GitHub 上的最新版")
    s.add_argument("--check", action="store_true", help="只检查，不下载")
    s.add_argument("--force", action="store_true", help="版本相同也重新下载")
    s.set_defaults(func=cmd_update)

    s = sub.add_parser("quick", help="一键训练：资料文件夹 → 知识库 → 训练（自动接着上次）→ 测试")
    s.add_argument("--roots", action="append", help="资料文件夹（可多次）；也可以把文件夹直接拖到 E-IO.exe 上")
    s.add_argument("--harvest", action="append", help="训练前自己上网大量抓这个主题（维基以外，可多次）")
    s.add_argument("--out", default=os.path.join("models", "PO-1max"))
    s.add_argument("--generations", type=int, default=20)
    s.add_argument("--gen-epochs", type=int, default=8)
    s.add_argument("--cpu", type=float, default=0.75, help="给训练用多少 CPU（0.1~1）")
    s.add_argument("--math", action="store_true", help="同时练数学推理（自动生成题库，带计算工具）")
    s.add_argument("--data", default="data/train.jsonl")
    s.add_argument("--corpus", default="data/corpus")
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--max-files", type=int, default=5000)
    s.add_argument("--no-probe", action="store_true")
    s.add_argument("--no-neuro", action="store_true", help="不练内存神经元")
    s.add_argument("--mb", type=int, default=400, help="内存神经元大小（MB）")
    s.add_argument("--ram-mb", type=float, default=256, help="词组联想在内存里最多缓存多少 MB")
    s.set_defaults(func=cmd_quick)

    s = sub.add_parser("probe", help="严格测试：实体区分 / 逻辑关系 / 数学知识组织 + 回归样本复测（逐环节打分）")
    s.add_argument("--run", default=os.path.join("models", "PO-1max"))
    s.add_argument("--store", default="eio_data/store.db")
    s.add_argument("--no-web", action="store_true", help="不上网补知识，只用知识库")
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("answer", help="结构化回答：要求→候选→完整句→实体消歧→证据→已证明/未证明→关系→组织（不知道就说不知道）")
    s.add_argument("question")
    s.add_argument("--term", help="问题里的关键实体，如 Claude")
    s.add_argument("-t", "--topic", help="知识库类型")
    s.add_argument("--store", default="eio_data/store.db")
    s.add_argument("--run", help="把过程存到 <run>/traces/")
    s.add_argument("--no-web", action="store_true")
    s.set_defaults(func=cmd_answer)

    s = sub.add_parser("math-data", help="生成数学推理题库（PO-1max 用）")
    s.add_argument("--dir", default="po1max_data")
    s.add_argument("-n", type=int, default=400)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_math_data)

    s = sub.add_parser("teacher", help="接外部 API（OpenAI 兼容）当老师：写答案存进知识库，再拿来训练自己的模型")
    s.add_argument("-t", "--topic", default="老师")
    s.add_argument("-p", "--prompt", nargs="+", help="题目")
    s.add_argument("--file", help="题目文件，一行一题")
    s.add_argument("--base-url", help="接口地址，如 https://api.deepseek.com/v1 或 http://localhost:11434/v1")
    s.add_argument("--model", help="模型名")
    s.add_argument("--key-env", help="放钥匙的环境变量名（默认 E_IO_API_KEY）")
    s.add_argument("--config", default="eio_teacher.json")
    s.add_argument("--save", action="store_true", help="把这次的接口设置存起来")
    s.add_argument("--test", action="store_true", help="只测试能不能连上")
    s.add_argument("--store", default="eio_data/store.db")
    s.set_defaults(func=cmd_teacher)

    s = sub.add_parser("gen", help="生成输出")
    s.add_argument("-c", "--category", required=True)
    s.add_argument("-p", "--prompt", required=True)
    s.add_argument("-n", type=int, default=5)
    s.add_argument("--ref", help="可选：参考答案")
    s.add_argument("--agent", help="只用某个智能体，如 E-IO-A")
    s.add_argument("--mutate", type=float, help="生成时的篡改率（默认用它自己进化出来的）")
    s.add_argument("--run", default="runs/eio")
    s.set_defaults(func=cmd_gen)

    s = sub.add_parser("serve", help="启动 HTTP API（浏览器打开即可试）")
    s.add_argument("--run", default=None, help="模型目录（默认 runs/eio，没有就用自带的 models/demo）")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 局域网 / 服务器可访问")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--store", default=DEF_STORE)
    s.add_argument("--roots", action="append", help="POST /ask 时本地爬虫翻哪些目录")
    s.add_argument("--no-web", action="store_true", help="POST /ask 时不上网")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("report", help="训练报告")
    s.add_argument("--run", default="runs/eio")
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("mutations", help="篡改实验报告：篡改后发生了什么")
    s.add_argument("--run", default="runs/eio")
    s.add_argument("--limit", type=int, default=8)
    s.set_defaults(func=cmd_mutations)
    return p


def menu():
    print(BANNER.format(v=__version__))
    p = build_parser()
    while True:
        print("\n 1) 生成示例数据   2) 训练   3) 不设限训练（随机信息 + 篡改）   4) 爬虫抓取\n"
              " 5) 自我演化（抓→存→训）   6) 生成输出   7) 训练报告   8) 篡改实验报告   9) 知识库\n"
              " b) 本地爬虫：把硬盘资料编进知识库   c) 问它（不会就先翻硬盘 / 上网学）\n"
              " d) 聚合搜索（Bing 首选，用本机网络）   e) 推理（自己拼→篡改→找原因）   f) 视角推理（价值 vs 风险）\n"
              " g) 一键训练（资料文件夹→知识库→训练→测试）   h) 思考（PO-1max 五部分架构）\n"
              " p) 参数量   u) 检查更新   a) 启动 API   0) 退出")
        ch = input("选择 > ").strip()
        try:
            if ch == "1":
                cmd_init(p.parse_args(["init"]))
            elif ch in ("2", "3"):
                g = input("代数（回车=20）> ").strip() or "20"
                cpu = input("给 AI 用多少 CPU（0.1~1，回车=1）> ").strip() or "1"
                argv = ["train", "--generations", g, "--cpu", cpu]
                if ch == "3":
                    argv += ["--free"]
                    if input("篡改后更好的句子写回知识库？(y/N) > ").strip().lower() == "y":
                        argv += ["--keep-mutations"]
                cmd_train(p.parse_args(argv))
            elif ch == "4":
                t = input("类型名（如 天气）> ").strip()
                u = input("起始网址（回车=接着上次的队列）> ").strip()
                n = input("抓几页（回车=20）> ").strip() or "20"
                argv = ["crawl", "-t", t, "--pages", n] + (["-u", u] if u else [])
                cmd_crawl(p.parse_args(argv))
            elif ch == "5":
                t = input("类型名 > ").strip()
                u = input("起始网址 > ").strip()
                c = input("循环几轮（回车=3）> ").strip() or "3"
                argv = ["evolve", "-t", t, "--cycles", c, "--generations", "6", "--free", "--keep-mutations"]
                if u:
                    argv += ["-u", u]
                cmd_evolve(p.parse_args(argv))
            elif ch == "6":
                c = input("类型 > ").strip()
                q = input("题目 > ").strip()
                cmd_gen(p.parse_args(["gen", "-c", c, "-p", q]))
            elif ch == "7":
                cmd_report(p.parse_args(["report"]))
            elif ch == "8":
                cmd_mutations(p.parse_args(["mutations"]))
            elif ch == "a":
                roots = input(" 让它不会时翻哪个硬盘目录？（回车跳过）：").strip()
                cmd_serve(p.parse_args(["serve"] + (["--roots", roots] if roots else [])))
            elif ch == "b":
                r = input("硬盘目录（如 D:\\资料）> ").strip()
                cmd_local(p.parse_args(["local", "--roots", r]))
            elif ch == "c":
                c = input("类型（可以是新的，如 台风）> ").strip()
                q = input("题目 > ").strip()
                r = input("不够时翻哪个硬盘目录？（回车跳过）> ").strip()
                w = input("硬盘也不够时上网爬？(Y/n) > ").strip().lower()
                cmd_ask(p.parse_args(["ask", "-c", c, "-p", q] + (["--roots", r] if r else []) + (["--no-web"] if w == "n" else [])))
            elif ch == "d":
                q = input("搜什么（如 Claude 评价）> ").strip()
                t = input("存进哪个类型（回车=搜索词）> ").strip() or q.replace(" ", "")
                cmd_search(p.parse_args(["search", q, "-t", t]))
            elif ch == "e":
                t = input("类型（如 Claude评价）> ").strip()
                q = input("先去搜什么？（回车=不搜，用已有知识）> ").strip()
                m = input("只看含哪个词的句子？（如 Claude，回车=不限）> ").strip()
                cmd_reason(p.parse_args(["reason", "-t", t] + (["--query", q] if q else []) + (["--must", m] if m else [])))
            elif ch == "f":
                t = input("类型 > ").strip()
                a = input("A 的视角（回车=价值）> ").strip() or "价值"
                b = input("B 的视角（回车=风险）> ").strip() or "风险"
                q = input("先去搜什么？（回车=不搜）> ").strip()
                cmd_aspects(p.parse_args(["aspects", "-t", t, "--a", a, "--b", b] + (["--query", q] if q else [])))
            elif ch == "g":
                r = input("资料文件夹（可空格分隔多个，回车=只用已有知识库）> ").strip()
                g = input("代数（回车=20）> ").strip() or "20"
                m = input("同时练数学推理？(y/N) > ").strip().lower() == "y"
                argv = ["quick", "--generations", g] + sum((["--roots", x] for x in r.split()), []) + (["--math"] if m else [])
                cmd_quick(p.parse_args(argv))
            elif ch == "h":
                q = input("问题 > ").strip()
                t = input("关键实体（如 Claude，回车=自动）> ").strip()
                w = input("知识不够时上网补？(y/N) > ").strip().lower() == "y"
                cmd_think(p.parse_args(["think", q] + (["--term", t] if t else []) + (["--web"] if w else [])))
            elif ch == "p":
                cmd_params(p.parse_args(["params"]))
            elif ch == "u":
                cmd_update(p.parse_args(["update"]))
            elif ch == "9":
                cmd_store(p.parse_args(["store", "--show", "5"]))
            elif ch == "0":
                return
        except SystemExit as e:
            if e.code not in (None, 0):
                print(e)
        except Exception as e:
            print(f"[E-IO] 出错：{e}")


def main(argv=None):
    _utf8()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        menu()
        return
    if len(argv) >= 1 and all(os.path.isdir(a) for a in argv) and argv[0] not in ("init",):
        # 把文件夹拖到 E-IO.exe 上 = 一键训练
        argv = ["quick"] + sum((["--roots", a] for a in argv), [])
    args = build_parser().parse_args(argv)
    if not getattr(args, "func", None):
        build_parser().print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
