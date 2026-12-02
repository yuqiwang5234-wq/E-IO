"""极轻量搜索浏览器：只用 Python 标准库，从运行 E-IO 的这台电脑（用户自己的网络 / IP）出去搜索。

流程：搜索引擎结果页 → 每条结果的摘要先存进知识库 → 打开前几个结果页抽正文 → 存硬盘。
- 聚合搜索：同时问 Bing（首选）、DuckDuckGo、维基百科，按"排名 + 几个引擎都给了同一个网址"合并排序。
  注意：Bing 的 robots.txt 不允许自动程序访问 /search。E-IO 把它当成你本人在搜（每次只查一页、限速），
  如果你想严格遵守，用 --strict-robots（会跳过 Bing，只用 DuckDuckGo + 维基）。
- 打开结果页时照样遵守各网站的 robots.txt，失败就跳过，只留摘要。
"""
import json
import re
import time
import urllib.parse
import urllib.request

from .crawler import UA, Crawler, _Parser, split_sentences

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) E-IO/0.4"


def _get(url, data=None, timeout=15, ua=None):
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": ua or BROWSER_UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
        "Content-Type": "application/x-www-form-urlencoded"} if data else {
        "User-Agent": ua or BROWSER_UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6"})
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


def search_bing(query, n=10):
    import base64
    html = _get("https://www.bing.com/search?" + urllib.parse.urlencode({"q": query, "setlang": "zh-Hans", "cc": "CN",
                                                                         "count": n}))
    out = []
    for block in re.split(r'<li class="b_algo"', html)[1:]:
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url = m.group(1).replace("&amp;", "&")
        if "bing.com/ck/a" in url:  # 跳转链接：u=a1<base64>
            u = re.search(r"[?&]u=a1([^&]+)", url)
            if u:
                b = u.group(1)
                try:
                    url = base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).decode("utf-8", "ignore")
                except Exception:
                    continue
        p = re.search(r'<p[^>]*>(.*?)</p>', block, re.S)
        sn = _clean(p.group(1)) if p else ""
        sn = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日\s*·\s*|^\d+\s*天之前\s*·\s*", "", sn.replace("&ensp;", " ").replace("&#0183;", "·"))
        out.append(dict(title=_clean(m.group(2)), url=url, snippet=sn))
        if len(out) >= n:
            break
    return out


class Blocked(Exception):
    """搜索引擎要求验证码 / 拒绝访问：这次跳过它。"""


_OPENER = None


def _get_cookie(url, timeout=15):
    """带 cookie 的请求（360 搜索第一次访问要先拿 cookie）。"""
    global _OPENER
    import http.cookiejar
    if _OPENER is None:
        _OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA.replace("E-IO/0.4", "Chrome/124 Safari/537.36"),
                                               "Accept-Language": "zh-CN,zh;q=0.9"})
    with _OPENER.open(req, timeout=timeout) as r:
        final = r.geturl()
        html = r.read(3_000_000).decode("utf-8", "ignore")
    if re.search(r"captcha|antispider|verify|wappass|ds_svcp", final, re.I) or len(html) < 5000:
        raise Blocked(f"要求验证码或拒绝（{urllib.parse.urlparse(final).netloc}）")
    return html


def search_360(query, n=10):
    """360 搜索（so.com）：结果里 data-mdurl 就是真实网址。"""
    html = _get_cookie("https://www.so.com/s?" + urllib.parse.urlencode({"q": query}))
    out = []
    for block in re.split(r'<li[^>]*class="res-list', html)[1:]:
        m = re.search(r'<h3[^>]*>\s*<a[^>]*?href="([^"]+)"([^>]*)>(.*?)</a>', block, re.S)
        if not m:
            continue
        real = re.search(r'data-mdurl="([^"]+)"', m.group(2) + block[:3000])
        url = (real.group(1) if real else m.group(1)).replace("&amp;", "&")
        host = urllib.parse.urlparse(url).netloc
        if not url.startswith("http") or (host.endswith("so.com") and not host.startswith(("wenku.", "baike."))) \
                or "/s?" in url or "image." in host:
            continue
        sn = re.search(r'data-result-summary[^>]*>(.*?)</span>', block, re.S) or \
            re.search(r'<(?:p|div)[^>]*class="[^"]*(?:res-desc|res-rich)[^"]*"[^>]*>(.*?)</(?:p|div)>', block, re.S)
        sn = _clean(sn.group(1)) if sn else ""
        sn = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日\s*-\s*", "", sn)
        out.append(dict(title=_clean(m.group(3)), url=url, snippet=sn))
        if len(out) >= n:
            break
    return out


def search_sogou(query, n=10):
    """搜狗：结果是 /link?url= 跳转，打开跳转页拿真实网址。（数据中心 IP 常被要求验证码，在家里网络一般可以）"""
    html = _get_cookie("https://www.sogou.com/web?" + urllib.parse.urlencode({"query": query}))
    out = []
    for block in re.split(r'<div class="(?:vrwrap|rb)"', html)[1:]:
        m = re.search(r'<h3[^>]*>\s*<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url = m.group(1).replace("&amp;", "&")
        du = re.search(r'data-url="(https?://[^"]+)"', block)
        if du:
            url = du.group(1)
        elif url.startswith("/link?"):
            try:
                page = _get("https://www.sogou.com" + url, timeout=8)
                r = re.search(r'(?:location\.replace|URL=)\(?["\']?(https?://[^"\')]+)', page)
                url = r.group(1) if r else ""
            except Exception:
                url = ""
        if not url.startswith("http"):
            continue
        sn = re.search(r'class="(?:space-txt|str-text-info|ft|text-layout)[^"]*"[^>]*>(.*?)</(?:p|div)>', block, re.S)
        out.append(dict(title=_clean(m.group(2)), url=url, snippet=_clean(sn.group(1)) if sn else ""))
        if len(out) >= n:
            break
    return out


def search_baidu(query, n=10):
    """百度：结果块的 mu 属性是真实网址。（数据中心 IP 常被要求验证码，在家里网络一般可以）"""
    html = _get_cookie("https://www.baidu.com/s?" + urllib.parse.urlencode({"wd": query, "rn": n}))
    out = []
    for block in re.split(r'<div class="(?:result|result-op) c-container', html)[1:]:
        mu = re.search(r'\bmu="(https?://[^"]+)"', block)
        m = re.search(r'<h3[^>]*>\s*<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m or not mu or "baidu.com" in urllib.parse.urlparse(mu.group(1)).netloc and "baike" not in mu.group(1):
            continue
        sn = re.search(r'class="[^"]*(?:content-right|c-abstract|c-span-last)[^"]*"[^>]*>(.*?)</(?:span|div)>', block, re.S)
        out.append(dict(title=_clean(m.group(2)), url=mu.group(1), snippet=_clean(sn.group(1)) if sn else ""))
        if len(out) >= n:
            break
    return out


SEARX_URL = None   # 自己搭的 SearXNG（本身就是聚合搜索引擎），--searx http://127.0.0.1:8888


def search_searx(query, n=10):
    if not SEARX_URL:
        raise Blocked("没设 --searx")
    d = json.loads(_get(SEARX_URL.rstrip("/") + "/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "language": "zh-CN"})))
    return [dict(title=r.get("title", ""), url=r["url"], snippet=r.get("content", ""))
            for r in d.get("results", [])[:n] if r.get("url")]


def search_wiki(query, n=10, lang="zh"):
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": n,
                                "format": "json", "utf8": 1})
    d = json.loads(_get(f"https://{lang}.wikipedia.org/w/api.php?{q}", ua="E-IO/0.5 (https://github.com/yuqiwang5234-wq/E-IO)"))
    return [dict(title=r["title"], url=f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_")),
                 snippet=_clean(r.get("snippet", ""))) for r in d.get("query", {}).get("search", [])]


ENGINES = {"bing": search_bing, "ddg": search_ddg, "360": search_360, "sogou": search_sogou,
           "baidu": search_baidu, "searx": search_searx, "wiki": search_wiki}
AGG_ORDER = ("bing", "360", "ddg", "sogou", "baidu", "searx", "wiki")   # 聚合搜索的优先顺序
NO_ROBOTS = {"bing", "360", "sogou", "baidu"}   # 这几个的 robots.txt 不允许程序搜；--strict-robots 时跳过
_DOWN = {}   # 引擎 -> 冷却到什么时候（被要求验证码后歇 10 分钟）


def search(query, engine="all", n=10, strict=False, log=print, turn=0, per_query=0, skip=()):
    """engine="all" = 聚合搜索；也可以只用某一个引擎（失败时自动换下一个）。
    turn：第几次搜索。要多搜时轮换引擎：第 1 次 Bing 打头，第 2 次换 DDG 打头，第 3 次换维基打头……
    per_query：每次只用几个引擎（0 = 全部），配合 turn 让每次搜索换一批引擎。"""
    now = time.time()
    order = [e for e in AGG_ORDER if not (strict and e in NO_ROBOTS) and _DOWN.get(e, 0) < now
             and (e != "searx" or SEARX_URL) and e not in skip]
    if turn and order:
        k = turn % len(order)
        order = order[k:] + order[:k]
    if per_query and engine == "all":
        order = order[:per_query]
    lead = order[0] if order else None
    if engine != "all":
        order = [engine] + [e for e in order if e != engine]
        for e in order:
            try:
                res = ENGINES[e](query, n)
                if res:
                    log(f"[搜索] {e}：「{query}」→ {len(res)} 条结果")
                    return res, e
            except Exception as ex:
                if isinstance(ex, Blocked):
                    _DOWN[e] = time.time() + 600
                log(f"[搜索] {e} 失败：{ex}，换下一个引擎")
        return [], None
    merged, used = {}, []
    for rank_e, e in enumerate(order):
        try:
            res = ENGINES[e](query, n)
        except Exception as ex:
            if isinstance(ex, Blocked):
                _DOWN[e] = time.time() + 600   # 被要求验证码：这个引擎歇 10 分钟，别硬闯
            log(f"[搜索] {e} 失败：{str(ex)[:60]}")
            continue
        if not res:
            continue
        used.append(f"{e} {len(res)}")
        for k, r in enumerate(res):
            key = r["url"].split("#")[0].rstrip("/")
            m = merged.setdefault(key, dict(r, score=0.0, engines=[]))
            m["score"] += (1.0 / (k + 1)) * (1.3 if e == lead else 1.0)  # 排名越前分越高；这次打头的引擎加权
            m["engines"].append(e)
            if len(r.get("snippet", "")) > len(m.get("snippet", "")):
                m["snippet"] = r["snippet"]
        time.sleep(0.5)
    res = sorted(merged.values(), key=lambda r: -(r["score"] + 0.5 * (len(r["engines"]) - 1)))
    both = sum(1 for r in res if len(r["engines"]) > 1)
    log(f"[聚合搜索] 「{query}」← {' + '.join(used) or '全部失败'}，合并后 {len(res)} 条（{both} 条被多个引擎同时给出）")
    return res[: n * 2], "all"


class SearchBrowser:
    """搜 → 存摘要 → 打开前几个结果页 → 抽正文存硬盘。"""

    def __init__(self, store, topic, engine="all", results=10, open_pages=5, delay=1.0, timeout=12,
                 respect_robots=True, strict=False, log=print):
        self.store, self.topic, self.engine, self.strict = store, topic, engine, strict
        self.results, self.open_pages, self.delay, self.log = results, open_pages, delay, log
        self.turn = 0
        self.cr = Crawler(store, topic, same_site=False, timeout=timeout, respect_robots=respect_robots, log=log)

    def run(self, queries):
        if isinstance(queries, str):
            queries = [queries]
        total = opened = 0
        seen = set()
        for qi, q in enumerate(queries):
            # 多搜时轮换：每多搜一次换一个引擎打头，并且只用其中两个，让结果来源更多样
            turn = (getattr(self, "turn", 0) + qi)
            res, eng = search(q, self.engine, self.results, strict=self.strict, log=self.log,
                              turn=turn, per_query=2 if len(queries) > 1 or turn else 0)
            if not res and turn:
                res, eng = search(q, self.engine, self.results, strict=self.strict, log=self.log)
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
        self.turn = getattr(self, "turn", 0) + len(queries)
        self.log(f"[搜索浏览器] 打开 {opened} 页，新存 {total} 句到 {self.store.path}")
        return opened, total
