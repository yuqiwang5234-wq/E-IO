"""知识不够时自动补：先看知识库 → 不够就让本地爬虫翻硬盘临时调过来 → 还不够就上网爬 → 存硬盘。

    coverage()  知识库里跟这道题有关的句子有多少
    fill_gap()  不够就按 本地硬盘 → 网络 的顺序补，补完返回报告
"""
import re
import urllib.parse

from .crawler import Crawler
from .local import recall

_STOP = set("的了是在我你他她它们这那和与及或就都也很还又吧吗呢啊呀哦嗯个一不有没要会能")
_Q = re.compile(r"为什么|怎么样|怎么|怎样|什么|哪里|哪些|多少|能不能|可不可以|是不是|可以|需要|应该|如何|"
                r"请问|告诉我|一下|吗|呢|吧|啊|呀|能|要|会|该|的|了|是|在|和|与|我|你")
WEB_SOURCES = {
    "wiki": ("https://zh.wikipedia.org/wiki/{q}", r"zh\.wikipedia\.org/wiki/[^:?#]+$"),
    "baike": ("https://baike.baidu.com/item/{q}", r"baike\.baidu\.com/item/"),
}


def keywords(*texts, max_n=8):
    """从题目里抽关键词：连续汉字段（去掉虚词边缘），长段再切 2~4 字。"""
    out = []
    for t in texts:
        t = _Q.sub(" ", t or "")
        for run in re.findall(r"[\u3400-\u9fff]{2,}|[A-Za-z][A-Za-z0-9]{2,}", t or ""):
            run = run.strip("".join(_STOP)) if not run[0].isascii() else run
            if len(run) < 2:
                continue
            if len(run) <= 2 or run[0].isascii():
                out.append(run)
            else:
                if len(run) <= 6:
                    out.append(run)
                out += [run[i:i + 2] for i in range(0, len(run) - 1, 2)] + [run[-2:]]
    seen, res = set(), []
    for k in out:
        if k not in seen and not all(ch in _STOP for ch in k):
            seen.add(k)
            res.append(k)
    return res[:max_n]


def coverage(store, topic, prompt):
    kws = keywords(prompt)
    return len(store.search(kws, topic=topic, limit=1000)) if kws else 0, kws


def fill_gap(store, topic, prompt="", roots=None, web=True, sources=("search", "wiki"), pages=3,
             min_hits=20, delay=1.0, log=print):
    """返回 {before, local, web, after, enough, keywords}"""
    store.cache_purge()
    sources = sources or ("search", "wiki")
    before, kws = coverage(store, topic, prompt or topic)
    rep = dict(topic=topic, keywords=kws, before=before, local=0, web=0, after=before, enough=before >= min_hits)
    terms = kws or [topic]
    if roots:  # 本地抓取：给了硬盘目录就总是先翻一遍（很快），把新的相关句子临时调过来
        rep["local"] = recall(store, roots, terms + ([topic] if topic not in terms else []), topic, log=log)
        rep["after"], _ = coverage(store, topic, prompt or topic)
        rep["enough"] = rep["after"] >= min_hits
    if rep["enough"]:
        log(f"[补知识] 「{topic}」知识库里已有 {rep['after']} 句相关的，够用。")
        return rep
    log(f"[补知识] 「{topic}」只有 {rep['after']} 句相关（要 {min_hits}），上网补：关键词 {'/'.join(kws) or topic}")
    if rep["after"] < min_hits and web and "search" in sources:
        from .browse import SearchBrowser  # 先用轻量搜索浏览器（走本机网络）
        q = " ".join(dict.fromkeys([topic] + terms[:3]))
        _, n = SearchBrowser(store, topic, open_pages=pages, delay=delay, log=log).run([q])
        rep["web"] += n
        rep["after"], _ = coverage(store, topic, prompt or topic)
    if rep["after"] < min_hits and web and any(s in WEB_SOURCES for s in sources):
        seeds = []
        for src in [x for x in sources if x in WEB_SOURCES]:
            tpl, inc = WEB_SOURCES[src]
            for q in [topic] + terms[:3]:
                seeds.append((tpl.format(q=urllib.parse.quote(q)), inc))
        for url, inc in seeds:
            cr = Crawler(store, topic, max_pages=pages, delay=delay, max_depth=1, include=inc, log=log)
            cr.seed([url])
            p, n = cr.run()
            rep["web"] += n
            rep["after"], _ = coverage(store, topic, prompt or topic)
            if rep["after"] >= min_hits:
                break
    rep["enough"] = rep["after"] >= min_hits
    log(f"[补知识] 「{topic}」相关句子 {before} → {rep['after']}（硬盘临时调入 {rep['local']}，网上新存 {rep['web']}）")
    return rep
