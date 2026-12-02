"""eio harvest：模型自己大量抓资料（维基百科以外）。

  1. 扩展搜索词：主题 + 「是什么 / 原理 / 历史 / 影响 / 争议 / 案例 / 最新 / 研究 / 评价 / 常见问题 …」
  2. 聚合搜索：Bing、360、DuckDuckGo、搜狗、百度、（自己的 SearXNG）轮流打头，合并去重。
     被要求验证码的引擎自动歇 10 分钟，不硬闯。
  3. 打开结果页：默认不打开维基百科（维基已经有专门的抓取），同一个网站最多开 --per-site 页，
     让来源分散；遵守每个网站自己的 robots.txt；同站限速。
  4. 顺着链接再走一层（--follow 1）：只跟同站、链接文字或网址里带主题词的。
  5. 质量过滤：中文占比、长度、和主题相关；挡掉文库类网站的防抓乱码
     （用知识库里已有句子的二字组当参照，乱码句子里"见过的二字组"很少）。
  6. 多线程同时开网页（网络等待不占 CPU）；存进硬盘知识库，按来源网站统计。
"""
import re
import threading
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .browse import search, split_sentences
from .crawler import Crawler, _Parser

FACETS = ["", "是什么", "原理", "历史", "影响", "争议", "案例", "最新进展", "研究", "评价", "常见问题",
          "优点和缺点", "和其他的区别", "怎么理解", "科普"]
WIKI = re.compile(r"(^|\.)(wikipedia|wikiwand|wikimedia|wiki\.)", re.I)
SKIP_EXT = re.compile(r"\.(pdf|zip|rar|exe|mp4|mp3|jpg|jpeg|png|gif|apk|doc|docx|xls|ppt)(\?|$)", re.I)
SKIP_HOST = re.compile(r"(bilibili\.com/video|youtube\.com|douyin\.com|image\.|pic\.|map\.|/login|passport\.)", re.I)
_CJK = re.compile(r"[\u3400-\u9fff]")


class Quality:
    """乱码检测：文库类网站会在正文里插一串随机生僻字防抓取（如「养栈肤词芥降衙枫」）。
    看句子里的汉字有多少是常用字（知识库里出现最多的 2500 个字）；常用字太少就当乱码。"""

    def __init__(self, ref_sentences, min_common=0.7, top=2500):
        self.freq = Counter()
        for s in ref_sentences:
            self.freq.update(_CJK.findall(s))
        self.top, self.min_common, self._n = top, min_common, 0
        self._refresh()

    def _refresh(self):
        self.common = {k for k, _ in self.freq.most_common(self.top)}
        self.ready = len(self.freq) > 1500

    def ok(self, s):
        if not self.ready:
            return True
        cs = _CJK.findall(s)
        if len(cs) < 6:
            return True
        return sum(ch in self.common for ch in cs) / len(cs) >= self.min_common

    def learn(self, ss):
        for s in ss:
            self.freq.update(_CJK.findall(s))
        self._n += 1
        if self._n % 20 == 0:
            self._refresh()


def topic_words(topic):
    """主题拆成能判断相关性的词：主题本身 + 2~4 字片段。"""
    t = re.sub(r"\s+", "", topic)
    words = {t}
    for n in (2, 3, 4):
        if len(t) > n:
            words.update(t[i:i + n] for i in range(len(t) - n + 1))
    return [w for w in words if _CJK.search(w) or len(w) >= 3]


def harvest(store, topic, target=1500, max_pages=150, minutes=20, engines="all", per_site=6, follow=1,
            wiki=False, threads=6, per_page=200, delay=1.0, respect_robots=True, strict=False, facets=None, results=10, log=print):
    t0 = time.time()
    def count():
        return store.db.execute("SELECT COUNT(*) FROM sentences WHERE topic=? AND source!='mutation'", (topic,)).fetchone()[0]

    before = count()
    q = Quality([r[1] for tp in store.topics() for r in store.sentences(tp, limit=3000, include_mutations=False, include_cache=False)])
    words = topic_words(topic)
    main = re.sub(r"\s+", "", topic)
    cr = Crawler(store, topic, same_site=False, timeout=12, respect_robots=respect_robots, log=lambda *a: None)
    seen = {r[0] for r in store.db.execute("SELECT url FROM docs WHERE topic=?", (topic,))}
    per_host, last_hit, lock = Counter(), {}, threading.Lock()
    frontier = []            # (优先分, 网址, 标题, 深度)
    stats = dict(pages=0, sents=0, robots=0, fail=0, junk=0, offtopic=0, snip=0)
    by_host = Counter()

    def rel(text):
        return text.count(main) * 3 + sum(text.count(w) for w in words if w != main)

    def add(url, title, score, depth):
        url = url.split("#")[0]
        host = urllib.parse.urlparse(url).netloc.lower()
        if not url.startswith("http") or url in seen or SKIP_EXT.search(url) or SKIP_HOST.search(url):
            return
        if not wiki and WIKI.search(host):
            return
        seen.add(url)
        frontier.append((score, url, title, depth))

    def open_page(item):
        score, url, title, depth = item
        host = urllib.parse.urlparse(url).netloc.lower()
        with lock:
            if per_host[host] >= per_site:
                return None
            per_host[host] += 1
            wait = last_hit.get(host, 0) + delay - time.time()
            last_hit[host] = time.time() + max(0, wait)
        if wait > 0:
            time.sleep(wait)
        if not cr._allowed(url):
            return ("robots", url)
        try:
            html, _ = cr.fetch(url)
        except Exception:
            return ("fail", url)
        if not html:
            return ("fail", url)
        p = _Parser()
        try:
            p.feed(html)
        except Exception:
            pass
        text = "".join(p.parts)
        return ("ok", url, (p.title or title).strip(), text, p.links, depth)

    # 1) 搜索：每个角度一次聚合搜索，轮换引擎打头
    facets = facets or FACETS
    for i, f in enumerate(facets):
        if time.time() - t0 > minutes * 60 * 0.4:
            break
        qq = f"{topic} {f}".strip()
        try:
            res, eng = search(qq, engines, results, strict=strict, log=log, turn=i, per_query=3,
                              skip=() if wiki else ("wiki",))
        except Exception as e:
            log(f"[大量抓取] 搜索失败：{e}")
            continue
        snips = [s for r in res if not WIKI.search(urllib.parse.urlparse(r["url"]).netloc)
                 for s in split_sentences(r.get("snippet", "")) if q.ok(s)]
        if snips:
            _, n = store.add_doc(topic, f"search:{eng}:{qq}", f"搜索摘要：{qq}", snips, source="crawl")
            stats["snip"] += n
        for k, r in enumerate(res):
            add(r["url"], r.get("title", ""), r.get("score", 1.0 / (k + 1)) + 0.2 * len(r.get("engines", [])), 0)
    log(f"[大量抓取] 「{topic}」搜了 {min(len(facets), i + 1)} 个角度，待打开 {len(frontier)} 个网页（不含维基）")

    # 2) 打开网页（多线程），顺着链接再走 follow 层
    with ThreadPoolExecutor(threads) as ex:
        while frontier and stats["pages"] < max_pages and time.time() - t0 < minutes * 60:
            got = count() - before - stats["snip"]   # 目标只算打开网页抓到的句子，不算搜索摘要
            if got >= target:
                break
            frontier.sort(key=lambda x: -x[0])
            batch, frontier[:] = frontier[:threads * 2], frontier[threads * 2:]
            for r in ex.map(open_page, batch):
                if r is None:
                    continue
                if r[0] == "robots":
                    stats["robots"] += 1
                    continue
                if r[0] == "fail":
                    stats["fail"] += 1
                    continue
                _, url, title, text, links, depth = r
                ss = split_sentences(text)
                hit = sum(1 for x in ss if main in x or sum(w in x for w in words) >= 2)
                if rel(text) < 3 or hit < max(2, 0.05 * len(ss)):   # 整页只有零星几句提到主题 = 跑题（如导航栏、广告位）
                    stats["offtopic"] += 1
                    continue
                good = [s for s in ss if q.ok(s)][:per_page]
                stats["junk"] += len(ss) - len(good)
                _, n = store.add_doc(topic, url, title or url, good)
                q.learn(good)
                stats["pages"] += 1
                stats["sents"] += n
                host = urllib.parse.urlparse(url).netloc.lower()
                by_host[host] += n
                log(f"[大量抓取] {title[:28]:<28} {host[:30]}  +{n} 句")
                if depth < follow:
                    for href in links[:400]:
                        u = urllib.parse.urljoin(url, href)
                        if urllib.parse.urlparse(u).netloc.lower() != host:
                            continue
                        anchor_hit = any(w in urllib.parse.unquote(u) for w in words)
                        if anchor_hit:
                            add(u, "", 0.3, depth + 1)
    after = count()
    log(f"[大量抓取] 「{topic}」完成：打开 {stats['pages']} 页，新存 {after - before} 句（摘要 {stats['snip']}），"
        f"来自 {len(by_host)} 个网站；robots 不允许 {stats['robots']}，打不开 {stats['fail']}，"
        f"跑题 {stats['offtopic']} 页，挡掉乱码 {stats['junk']} 句，用时 {time.time() - t0:.0f}s")
    if by_host:
        log("[大量抓取] 来源前几名：" + "，".join(f"{h} {n}" for h, n in by_host.most_common(8)))
    return dict(topic=topic, new=after - before, sites=len(by_host), top_sites=by_host.most_common(10), **stats)
