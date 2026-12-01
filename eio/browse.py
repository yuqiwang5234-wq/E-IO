"""极轻量搜索浏览器：只用 Python 标准库，从运行 E-IO 的这台电脑（用户自己的网络 / IP）出去搜索。

流程：搜索引擎结果页 → 每条结果的摘要先存进知识库 → 打开前几个结果页抽正文 → 存硬盘。
- 默认引擎 DuckDuckGo HTML 版（它的 robots.txt 允许抓取），中文区 kl=cn-zh。
- 备用：维基百科搜索 API。
- 打开结果页时照样遵守各网站的 robots.txt，失败就跳过，只留摘要。
"""
import json
import re
import time
import urllib.parse
import urllib.request

from .crawler import UA, Crawler, _Parser, split_sentences

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) E-IO/0.4"


def _get(url, data=None, timeout=15):
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": BROWSER_UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
        "Content-Type": "application/x-www-form-urlencoded"} if data else {
        "User-Agent": BROWSER_UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(3_000_000).decode("utf-8", "ignore")


def _clean(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).replace("&amp;", "&").replace("&quot;", '"') \
        .replace("&#x27;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ").strip()


def search_ddg(query, n=10, region="cn-zh"):
    html = _get("https://html.duckduckgo.com/html/", urllib.parse.urlencode({"q": query, "kl": region}).encode())
    out = []
    for block in re.split(r'<div class="result results_links', html)[1:]:
        m = re.search(r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url = m.group(1)
        if "uddg=" in url:  # 跳转链接 → 真实地址
            url = urllib.parse.unquote(re.search(r"uddg=([^&]+)", url).group(1))
        if url.startswith("//"):
            url = "https:" + url
        if "duckduckgo.com/y.js" in url:  # 广告
            continue
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        out.append(dict(title=_clean(m.group(2)), url=url, snippet=_clean(sn.group(1)) if sn else ""))
        if len(out) >= n:
            break
    return out


def search_wiki(query, n=10, lang="zh"):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n,
                                "format": "json", "utf8": 1})
    d = json.loads(_get(f"https://{lang}.wikipedia.org/w/api.php?{q}"))
    return [dict(title=r["title"], url=f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_")),
                 snippet=_clean(r.get("snippet", ""))) for r in d.get("query", {}).get("search", [])]


ENGINES = {"ddg": search_ddg, "wiki": search_wiki}


def search(query, engine="ddg", n=10, log=print):
    order = [engine] + [e for e in ENGINES if e != engine]
    for e in order:
        try:
            res = ENGINES[e](query, n)
            if res:
                log(f"[搜索] {e}：「{query}」→ {len(res)} 条结果")
                return res, e
        except Exception as ex:
            log(f"[搜索] {e} 失败：{ex}，换下一个引擎")
    return [], None


class SearchBrowser:
    """搜 → 存摘要 → 打开前几个结果页 → 抽正文存硬盘。"""

    def __init__(self, store, topic, engine="ddg", results=10, open_pages=5, delay=1.0, timeout=12,
                 respect_robots=True, log=print):
        self.store, self.topic, self.engine = store, topic, engine
        self.results, self.open_pages, self.delay, self.log = results, open_pages, delay, log
        self.cr = Crawler(store, topic, same_site=False, timeout=timeout, respect_robots=respect_robots, log=log)

    def run(self, queries):
        if isinstance(queries, str):
            queries = [queries]
        total = opened = 0
        seen = set()
        for q in queries:
            res, eng = search(q, self.engine, self.results, log=self.log)
            snips = [s for r in res for s in split_sentences(r["snippet"])]
            if snips:
                _, n = self.store.add_doc(self.topic, f"search:{eng}:{q}", f"搜索摘要：{q}", snips, source="crawl")
                total += n
                self.log(f"[搜索] 摘要存了 {n} 句")
            for r in res:
                if opened >= self.open_pages * len(queries):
                    break
                u = r["url"]
                if u in seen or re.search(r"\.(pdf|zip|exe|mp4|jpg|png)$", u, re.I):
                    continue
                seen.add(u)
                if not self.cr._allowed(u):
                    self.log(f"[浏览] 跳过（robots.txt 不允许）：{u[:70]}")
                    continue
                try:
                    html, _ = self.cr.fetch(u)
                except Exception as e:
                    self.log(f"[浏览] 打不开 {u[:60]}：{str(e)[:40]}")
                    continue
                if not html:
                    continue
                p = _Parser()
                try:
                    p.feed(html)
                except Exception:
                    pass
                ss = split_sentences("".join(p.parts))
                _, n = self.store.add_doc(self.topic, u, p.title.strip() or r["title"], ss)
                opened += 1
                total += n
                self.log(f"[浏览] {(p.title.strip() or r['title'])[:30]}  +{n} 句")
                time.sleep(self.delay)
        self.log(f"[搜索浏览器] 打开 {opened} 页，新存 {total} 句到 {self.store.path}")
        return opened, total
