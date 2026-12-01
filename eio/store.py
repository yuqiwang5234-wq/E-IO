"""硬盘知识库（SQLite 单文件）：爬虫抓来的信息、篡改后留下来的信息都存在这里，训练时从硬盘读。"""
import hashlib
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, topic TEXT, url TEXT, title TEXT, fetched_at REAL, source TEXT);
CREATE TABLE IF NOT EXISTS sentences(
  id INTEGER PRIMARY KEY, doc_id INTEGER, topic TEXT, text TEXT, source TEXT,
  hash TEXT UNIQUE, added_at REAL);
CREATE TABLE IF NOT EXISTS frontier(
  topic TEXT, url TEXT, depth INTEGER, status TEXT DEFAULT 'todo', PRIMARY KEY(topic, url));
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY, mtime REAL, size INTEGER, topic TEXT, doc_id INTEGER, n INTEGER, indexed_at REAL);
CREATE TABLE IF NOT EXISTS cache(
  id INTEGER PRIMARY KEY, topic TEXT, text TEXT, origin TEXT, expires REAL, UNIQUE(topic, text));
CREATE TABLE IF NOT EXISTS drift(
  topic TEXT, token TEXT, n INTEGER, drop_sum REAL, flips INTEGER, kind TEXT, PRIMARY KEY(topic, token));
CREATE INDEX IF NOT EXISTS idx_sent_topic ON sentences(topic);
CREATE INDEX IF NOT EXISTS idx_cache_topic ON cache(topic);
"""


class Store:
    def __init__(self, path="eio_data/store.db"):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    # ---- 写 ----
    def add_doc(self, topic, url, title, sentences, source="crawl"):
        cur = self.db.execute("INSERT INTO docs(topic,url,title,fetched_at,source) VALUES(?,?,?,?,?)",
                              (topic, url, title, time.time(), source))
        return cur.lastrowid, self.add_sentences(topic, sentences, source, cur.lastrowid)

    def add_sentences(self, topic, sentences, source="manual", doc_id=None):
        n = 0
        for s in sentences:
            h = hashlib.sha1(f"{topic}\x00{s}".encode("utf-8")).hexdigest()
            try:
                self.db.execute("INSERT INTO sentences(doc_id,topic,text,source,hash,added_at) VALUES(?,?,?,?,?,?)",
                                (doc_id, topic, s, source, h, time.time()))
                n += 1
            except sqlite3.IntegrityError:
                pass
        self.db.commit()
        return n

    # ---- 爬虫待抓队列（断点续抓）----
    def push_urls(self, topic, urls, depth):
        self.db.executemany("INSERT OR IGNORE INTO frontier(topic,url,depth) VALUES(?,?,?)",
                            [(topic, u, depth) for u in urls])
        self.db.commit()

    def next_url(self, topic):
        r = self.db.execute("SELECT url, depth FROM frontier WHERE topic=? AND status='todo' "
                            "ORDER BY depth, rowid LIMIT 1", (topic,)).fetchone()
        return r

    def mark(self, topic, url, status):
        self.db.execute("UPDATE frontier SET status=? WHERE topic=? AND url=?", (status, topic, url))
        self.db.commit()

    # ---- 推理记下的"敏感字"：改了它意思就变 ----
    def drift_add(self, topic, token, drop, flip, kind):
        self.db.execute("INSERT INTO drift VALUES(?,?,1,?,?,?) ON CONFLICT(topic,token) DO UPDATE SET "
                        "n=n+1, drop_sum=drop_sum+excluded.drop_sum, flips=flips+excluded.flips, kind=excluded.kind",
                        (topic, token, float(drop), int(flip), kind))

    def drift(self, topic=None):
        q = "SELECT topic, token, n, drop_sum, flips, kind FROM drift"
        rows = self.db.execute(q + (" WHERE topic=?" if topic else ""), (topic,) if topic else ()).fetchall()
        return [dict(topic=t, token=k, n=n, drop=d / n, flips=f, kind=kd) for t, k, n, d, f, kd in rows]

    def delete_doc(self, doc_id):
        self.db.execute("DELETE FROM sentences WHERE doc_id=?", (doc_id,))
        self.db.execute("DELETE FROM docs WHERE id=?", (doc_id,))
        self.db.commit()

    # ---- 临时调用区：从硬盘临时调过来的知识，过期自动丢掉 ----
    def cache_put(self, topic, sentences, origin="local", ttl=24 * 3600):
        exp = time.time() + ttl
        n = 0
        for s in sentences:
            cur = self.db.execute("INSERT OR REPLACE INTO cache(topic,text,origin,expires) VALUES(?,?,?,?)",
                                  (topic, s, origin, exp))
            n += cur.rowcount > 0
        self.db.commit()
        return n

    def cache_purge(self):
        n = self.db.execute("DELETE FROM cache WHERE expires<?", (time.time(),)).rowcount
        self.db.commit()
        return n

    def cache_promote(self, topic=None):
        """把临时调来的知识永久存进知识库。"""
        q, a = "SELECT topic, text, origin FROM cache WHERE expires>=?", [time.time()]
        if topic:
            q, a = q + " AND topic=?", a + [topic]
        rows = list(self.db.execute(q, a))
        n = 0
        for t, txt, origin in rows:
            n += self.add_sentences(t, [txt], "local" if origin.startswith("local") else "crawl")
        self.db.execute("DELETE FROM cache" + (" WHERE topic=?" if topic else ""), ([topic] if topic else []))
        self.db.commit()
        return n

    # ---- 读 ----
    def topics(self):
        return [r[0] for r in self.db.execute(
            "SELECT topic FROM sentences UNION SELECT topic FROM cache WHERE expires>=? ORDER BY 1", (time.time(),))]

    def sentences(self, topic, limit=None, include_mutations=True, include_cache=True):
        q = "SELECT id, text, source FROM sentences WHERE topic=?"
        if not include_mutations:
            q += " AND source!='mutation'"
        q += " ORDER BY id"
        if limit:
            q += f" LIMIT {int(limit)}"
        rows = list(self.db.execute(q, (topic,)))
        if include_cache:
            rows += [(-cid, t, "cache") for cid, t in self.db.execute(
                "SELECT id, text FROM cache WHERE topic=? AND expires>=? ORDER BY id", (topic, time.time()))]
        return rows

    def search(self, terms, topic=None, limit=200):
        """在知识库（含临时调用区）里找包含这些词的句子。"""
        terms = [t for t in terms if t]
        if not terms:
            return []
        cond = " OR ".join("text LIKE ?" for _ in terms)
        args = [f"%{t}%" for t in terms]
        tq = " AND topic=?" if topic else ""
        ta = [topic] if topic else []
        rows = list(self.db.execute(f"SELECT topic, text FROM sentences WHERE ({cond}){tq} LIMIT {int(limit)}", args + ta))
        rows += list(self.db.execute(f"SELECT topic, text FROM cache WHERE ({cond}){tq} AND expires>=? LIMIT {int(limit)}",
                                     args + ta + [time.time()]))
        return rows

    def stats(self):
        out = []
        for t in self.topics():
            row = self.db.execute(
                "SELECT COUNT(*), SUM(source='crawl'), SUM(source='mutation'), SUM(source='manual'), SUM(source='local') "
                "FROM sentences WHERE topic=?", (t,)).fetchone()
            cache = self.db.execute("SELECT COUNT(*) FROM cache WHERE topic=? AND expires>=?", (t, time.time())).fetchone()[0]
            docs = self.db.execute("SELECT COUNT(*) FROM docs WHERE topic=?", (t,)).fetchone()[0]
            todo = self.db.execute("SELECT COUNT(*) FROM frontier WHERE topic=? AND status='todo'", (t,)).fetchone()[0]
            out.append(dict(topic=t, sentences=row[0], crawl=row[1] or 0, mutation=row[2] or 0,
                            manual=row[3] or 0, local=row[4] or 0, cache=cache, pages=docs, queue=todo))
        return out

    def close(self):
        self.db.close()
