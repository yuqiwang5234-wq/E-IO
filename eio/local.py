"""本地爬虫：在训练者自己的硬盘上爬知识。

两种用法：
  1. 建索引（eio local --roots D:\\资料）：把硬盘上的文本文件切成句子存进知识库；
     文件改了 / 新增了会增量更新，删掉的文件会从知识库移除。
  2. 临时调用（recall）：知识库不够时，按关键词直接去硬盘里翻文件，把相关句子临时调进“临时调用区”，
     训练完过期自动丢掉（也可以 eio store --promote 永久留下）。

支持：.txt .md .csv .log .json .html .htm .xml .srt .docx（docx 只用标准库 zipfile 读）。
只读文件，不改、不删、不上传任何东西。
"""
import os
import re
import time
import zipfile

from .crawler import _Parser, _decode, split_sentences

TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".log", ".json", ".xml", ".srt", ".ini", ".yaml", ".yml"}
HTML_EXT = {".html", ".htm"}
DOCX_EXT = {".docx"}
ALL_EXT = TEXT_EXT | HTML_EXT | DOCX_EXT
SKIP_DIRS = {".git", "node_modules", "__pycache__", "venv", ".venv", "site-packages", "$RECYCLE.BIN",
             "System Volume Information", "Windows", "Program Files", "Program Files (x86)", "AppData",
             "eio_data", "runs", "dist", "build"}


def read_file(path, max_bytes=5_000_000):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in DOCX_EXT:
            with zipfile.ZipFile(path) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            xml = re.sub(r"</w:p>", "\n", xml)
            return re.sub(r"<[^>]+>", "", xml)
        with open(path, "rb") as f:
            raw = f.read(max_bytes)
        if ext in HTML_EXT:
            p = _Parser()
            p.feed(_decode(raw, ""))
            return "".join(p.parts)
        if raw[:3] == b"\xef\xbb\xbf":
            raw = raw[3:]
        for enc in ("utf-8", "gb18030", "utf-16"):
            try:
                return raw.decode(enc)
            except Exception:
                continue
        return raw.decode("utf-8", "ignore")
    except Exception:
        return ""


def walk(roots, exts=ALL_EXT, max_mb=20):
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        if os.path.isfile(root):
            yield root
            continue
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            for fn in files:
                if os.path.splitext(fn)[1].lower() in exts:
                    fp = os.path.join(d, fn)
                    try:
                        if os.path.getsize(fp) <= max_mb * 1_000_000:
                            yield fp
                    except OSError:
                        pass


def topic_for(path, roots, fixed=None):
    """没指定主题时，用文件所在的文件夹名当主题。"""
    if fixed:
        return fixed
    return os.path.basename(os.path.dirname(path)) or "本地"


class LocalCrawler:
    def __init__(self, store, roots, topic=None, max_files=2000, log=print):
        self.store, self.roots, self.topic = store, list(roots), topic
        self.max_files, self.log = max_files, log

    def index(self):
        """增量建索引：新文件加入，改过的文件重读，删掉的文件移除。"""
        db = self.store.db
        known = {p: (m, s, doc) for p, m, s, doc in db.execute("SELECT path, mtime, size, doc_id FROM files")}
        seen = set()
        new = upd = same = sents = 0
        for i, fp in enumerate(walk(self.roots)):
            if i >= self.max_files:
                self.log(f"[本地爬虫] 已到上限 {self.max_files} 个文件（--max-files 可调）")
                break
            seen.add(fp)
            st = os.stat(fp)
            old = known.get(fp)
            if old and abs(old[0] - st.st_mtime) < 1e-6 and old[1] == st.st_size:
                same += 1
                continue
            if old and old[2]:
                self.store.delete_doc(old[2])
            ss = split_sentences(read_file(fp))
            t = topic_for(fp, self.roots, self.topic)
            doc_id, n = self.store.add_doc(t, "file://" + fp, os.path.basename(fp), ss, source="local")
            db.execute("INSERT OR REPLACE INTO files(path,mtime,size,topic,doc_id,n,indexed_at) VALUES(?,?,?,?,?,?,?)",
                       (fp, st.st_mtime, st.st_size, t, doc_id, n, time.time()))
            db.commit()
            sents += n
            if old:
                upd += 1
            else:
                new += 1
            self.log(f"[本地爬虫] {'更新' if old else '新增'} {os.path.basename(fp)} → 主题「{t}」 +{n} 句")
        gone = 0
        roots = [os.path.abspath(os.path.expanduser(r)) for r in self.roots]
        for p, (_, _, doc) in known.items():
            if p not in seen and any(p.startswith(r) for r in roots) and not os.path.exists(p):
                if doc:
                    self.store.delete_doc(doc)
                db.execute("DELETE FROM files WHERE path=?", (p,))
                gone += 1
        db.commit()
        self.log(f"[本地爬虫] 新增 {new} · 更新 {upd} · 没变 {same} · 已删除 {gone} · 新存 {sents} 句")
        return dict(new=new, updated=upd, same=same, removed=gone, sentences=sents)


def recall(store, roots, terms, topic, limit=300, max_files=3000, ttl=24 * 3600, log=print):
    """按关键词直接翻硬盘文件，把相关句子临时调进知识库的临时调用区。"""
    terms = [t for t in terms if t]
    if not terms or not roots:
        return 0
    found, files = [], 0
    for i, fp in enumerate(walk(roots)):
        if i >= max_files or len(found) >= limit:
            break
        txt = read_file(fp)
        if not any(t in txt for t in terms):
            continue
        files += 1
        for s in split_sentences(txt):
            if any(t in s for t in terms):
                found.append(s)
    n = store.cache_put(topic, found[:limit], origin="local", ttl=ttl)
    log(f"[本地爬虫] 在硬盘 {files} 个文件里找到 {len(found)} 句和「{'/'.join(terms[:5])}」有关，临时调入 {n} 句")
    return n
