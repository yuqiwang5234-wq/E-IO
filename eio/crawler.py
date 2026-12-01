"""爬虫配件：通过训练者自己的网络抓网页文字 → 切成句子 → 存进硬盘知识库。

礼貌规则（默认开启）：遵守 robots.txt、每页之间等待、只在起始网站内抓、限制页数。
只用 Python 标准库，打包成 EXE 也能用。
"""
import re
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser

UA = "E-IO-crawler/0.3 (personal learning project)"
_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "button", "select"}
_BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "tr", "section",
          "article", "blockquote", "dd", "dt"}
_JUNK = re.compile(r"条目|来源请求|需补充来源|维基|Wikipedia|编辑本段|编辑链接|本页面|版权|隐私政策|免责声明|Cookie|登录|注册|"
                   r"跳转到|导航|分类：|检索自|最后修订|知识共享|ISBN|doi:|^参见|^外部链接|^参考|分享到|扫码|下载APP|百度百科|百科名片|引文格式|维护|案例库|^[\w\s]{0,8}$")
_REF = re.compile(r"存档|原始内容|访问日期|检索日期|arXiv|https?://|www\.|\(PDF\)|ISSN|Retrieved|Archived|"
                  r"^\d{4}[-年]|^[\^↑]|第\d+页|出版社|期刊|Vol\.|pp\.|et al")
_SENT = re.compile(r"(?<=[。！？!?；;])|\n|(?<=\.)\s+")


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts, self.links, self.title, self._in_title = [], [], "", False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag in _BLOCK:
            self.parts.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag):
        if tag in _SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def split_sentences(text, min_len=6, max_len=80):
    out, seen = [], set()
    for s in _SENT.split(text):
        s = re.sub(r"\s+", " ", (s or "")).strip(" \t·•-—|")
        s = re.sub(r"\[\d+\]", "", s)               # 去掉维基的 [1] 注释号
        if not (min_len <= len(s) <= max_len) or s in seen:
            continue
        if _JUNK.search(s) or _REF.search(s):
            continue
        cjk = len(re.findall(r"[\u3400-\u9fff]", s))
        if cjk < len(s) * 0.5:
            continue   # 数字 / 符号太多（多半是参考文献、日期、表格）
        good = sum(ch.isalnum() for ch in s) / len(s)
        if good < 0.6:
            continue
        seen.add(s)
        out.append(s)
    return out


def _decode(raw, ctype):
    m = re.search(r"charset=([\w-]+)", ctype or "", re.I) or \
        re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", raw[:3000], re.I)
    encs = []
    if m:
        enc = m.group(1)
        encs.append(enc.decode() if isinstance(enc, bytes) else enc)
    encs += ["utf-8", "gb18030"]
    for e in encs:
        try:
            return raw.decode(e)
        except Exception:
            continue
    return raw.decode("utf-8", "ignore")


class Crawler:
    def __init__(self, store, topic, max_pages=30, delay=1.0, same_site=True, include=None,
                 max_depth=2, timeout=12, respect_robots=True, log=print):
        self.store, self.topic = store, topic
        self.max_pages, self.delay, self.same_site = max_pages, delay, same_site
        self.include = re.compile(include) if include else None
        self.max_depth, self.timeout, self.respect_robots, self.log = max_depth, timeout, respect_robots, log
        self.robots, self.sites = {}, set()

    def seed(self, urls):
        for u in urls:
            self.sites.add(urllib.parse.urlparse(u).netloc)
        self.store.push_urls(self.topic, urls, 0)

    def _allowed(self, url):
        p = urllib.parse.urlparse(url)
        if p.scheme not in ("http", "https"):
            return False
        if self.same_site and self.sites and p.netloc not in self.sites:
            return False
        if self.include and not self.include.search(url):
            return False
        if not self.respect_robots:
            return True
        base = f"{p.scheme}://{p.netloc}"
        rp = self.robots.get(base)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser(base + "/robots.txt")
            try:
                req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    rp.parse(r.read().decode("utf-8", "ignore").splitlines())
            except Exception:
                rp.parse([])
            self.robots[base] = rp
        return rp.can_fetch(UA, url)

    def fetch(self, url):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            if "html" not in ctype and "text" not in ctype:
                return None, ctype
            return _decode(r.read(3_000_000), ctype), ctype

    def run(self):
        pages = sents = 0
        if not self.sites:  # 断点续抓时从队列恢复站点范围
            for (u,) in self.store.db.execute("SELECT url FROM frontier WHERE topic=?", (self.topic,)):
                self.sites.add(urllib.parse.urlparse(u).netloc)
        while pages < self.max_pages:
            nxt = self.store.next_url(self.topic)
            if not nxt:
                self.log("[爬虫] 队列抓完了。")
                break
            url, depth = nxt
            if not self._allowed(url):
                self.store.mark(self.topic, url, "skip")
                continue
            try:
                html, _ = self.fetch(url)
            except Exception as e:
                self.store.mark(self.topic, url, "error")
                self.log(f"[爬虫] 失败 {url}：{e}")
                continue
            self.store.mark(self.topic, url, "done")
            if not html:
                continue
            p = _Parser()
            try:
                p.feed(html)
            except Exception:
                pass
            ss = split_sentences("".join(p.parts))
            _, n = self.store.add_doc(self.topic, url, p.title.strip(), ss)
            pages += 1
            sents += n
            self.log(f"[爬虫] {pages}/{self.max_pages} {p.title.strip()[:30] or url}  +{n} 句")
            if depth < self.max_depth:
                links = []
                for h in p.links:
                    u = urllib.parse.urljoin(url, h).split("#")[0]
                    if u.startswith("http") and not re.search(r"\.(jpg|jpeg|png|gif|pdf|zip|exe|mp4|svg|css|js)$", u, re.I):
                        p2 = urllib.parse.urlparse(u)
                        if not self.same_site or p2.netloc in self.sites:
                            links.append(u)
                self.store.push_urls(self.topic, links[:200], depth + 1)
            time.sleep(self.delay)
        self.log(f"[爬虫] 本次抓了 {pages} 页，新存 {sents} 句到 {self.store.path}")
        return pages, sents
