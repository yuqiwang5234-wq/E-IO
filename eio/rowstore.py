"""词组存硬盘，内存只调用要用的（E-IO v0.10）

用户的想法：词组和词组之间的联想都放在硬盘，内存只把这道题要用的那几百个词组调过来，CPU 帮着预取和写回。

  PhraseDisk  词组表（id ↔ 文字），存在 <run>/phrases.db。内存里只缓存最近用过的。
  RowMatrix   智能体的两张联想表 W（题目词组 → 输出词组）、T（上一个词组 → 下一个词组），
              按"行"稀疏存在 <run>/agents/<名字>.rows.db。
              内存里是一个按字节算的 LRU 缓存：超出 --ram-mb 就把最久没用的行写回硬盘、腾出内存。
              每道题开始前，CPU 用一条 SQL 把这道题要用的行一次性预取进来。
以前 W、T 是 V×V 的整块矩阵，词表 4000 时每张 64MB，词表 2 万时每张 1.6GB，全在内存里。
现在内存占用只看缓存上限，词表再大也只多占硬盘。
"""
import os
import shutil
import sqlite3
from collections import OrderedDict

import numpy as np

ENTRY_BYTES = 100      # 一个 (列, 值) 在 Python dict 里大约占的内存，用来估算缓存大小
_CONNS = {}            # 同一进程里同一个文件只开一个连接（W 和 T 共用，避免互相锁住）


def _conn(path):
    key = (os.getpid(), os.path.abspath(path))
    c = _CONNS.get(key)
    if c is None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        c = [sqlite3.connect(path, timeout=60), 0]
        c[0].execute("PRAGMA synchronous=NORMAL")
        c[0].execute("CREATE TABLE IF NOT EXISTS rows(m TEXT, r INTEGER, cols BLOB, vals BLOB, PRIMARY KEY(m, r))")
        _CONNS[key] = c
    c[1] += 1
    return c[0]


def _release(path):
    key = (os.getpid(), os.path.abspath(path))
    c = _CONNS.get(key)
    if c is None:
        return
    c[1] -= 1
    if c[1] <= 0:
        c[0].commit()
        c[0].close()
        del _CONNS[key]


def close_all(path):
    key = (os.getpid(), os.path.abspath(path))
    c = _CONNS.pop(key, None)
    if c is not None:
        c[0].commit()
        c[0].close()


class RowMatrix:
    def __init__(self, path, name, V, ram_mb=64):
        self.path, self.name, self.V = path, name, int(V)
        self.budget = int(ram_mb * 2 ** 20)
        self.cache, self.dirty, self.bytes = OrderedDict(), set(), 0
        self.stats = dict(hit=0, load=0, evict=0, write=0)
        self._db = None

    @property
    def shape(self):
        return (self.V, self.V)

    @property
    def db(self):
        if self._db is None:
            self._db = _conn(self.path)
        return self._db

    def __getstate__(self):
        raise TypeError("RowMatrix 不跨进程传递：每个进程自己从硬盘打开")

    # ---- 读 ----
    @staticmethod
    def _decode(cols, vals):
        return dict(zip(np.frombuffer(cols, np.int32).tolist(), np.frombuffer(vals, np.float32).tolist()))

    def _put(self, r, d):
        self.cache[r] = d
        self.bytes += ENTRY_BYTES * (len(d) + 1)
        self._evict()

    def _evict(self):
        while self.bytes > self.budget and len(self.cache) > 1:
            r, d = self.cache.popitem(last=False)
            self.bytes -= ENTRY_BYTES * (len(d) + 1)
            if r in self.dirty:
                self._write(r, d)
                self.dirty.discard(r)
            self.stats["evict"] += 1

    def prefetch(self, rows):
        """CPU 一次把这批行从硬盘调进内存（一条 SQL）。"""
        need = [int(r) for r in set(int(x) for x in rows) if int(r) not in self.cache]
        for i in range(0, len(need), 500):
            part = need[i:i + 500]
            q = ",".join("?" * len(part))
            got = {r: (c, v) for r, c, v in
                   self.db.execute(f"SELECT r, cols, vals FROM rows WHERE m=? AND r IN ({q})", (self.name, *part))}
            for r in part:
                self.stats["load"] += 1
                self._put(r, self._decode(*got[r]) if r in got else {})

    def row(self, r):
        r = int(r)
        d = self.cache.get(r)
        if d is not None:
            self.cache.move_to_end(r)
            self.stats["hit"] += 1
            return d
        self.prefetch([r])
        return self.cache[r]

    def gather(self, r, cols):
        d = self.row(r)
        if not d:
            return np.zeros(len(cols), np.float32)
        g = d.get
        return np.fromiter((g(c, 0.0) for c in cols.tolist()), np.float32, len(cols))

    def gather_sum(self, rows, cols):
        out = np.zeros(len(cols), np.float32)
        for r in rows.tolist() if hasattr(rows, "tolist") else rows:
            out += self.gather(r, cols)
        return out

    # ---- 写 ----
    def add(self, r, cols, delta):
        d = self.row(r)
        n0 = len(d)
        for c, v in zip(cols.tolist(), np.asarray(delta, np.float32).tolist()):
            if v:
                d[c] = d.get(c, 0.0) + v
        self.bytes += ENTRY_BYTES * (len(d) - n0)
        self.dirty.add(int(r))
        if self.bytes > self.budget:
            self.cache.move_to_end(int(r))
            self._evict()

    def _write(self, r, d):
        cols = np.fromiter(d.keys(), np.int32, len(d))
        vals = np.fromiter(d.values(), np.float32, len(d))
        self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?, ?)", (self.name, int(r), cols.tobytes(), vals.tobytes()))
        self.stats["write"] += 1

    def flush(self):
        for r in list(self.dirty):
            if r in self.cache:
                self._write(r, self.cache[r])
        self.dirty.clear()
        if self._db is not None:
            self.db.commit()

    def close(self):
        self.flush()
        if self._db is not None:
            self._db = None
            _release(self.path)

    # ---- 统计 / 搬运 ----
    def nnz(self):
        self.flush()
        r = self.db.execute("SELECT COALESCE(SUM(length(cols)), 0) / 4, COUNT(*) FROM rows WHERE m=?", (self.name,)).fetchone()
        return int(r[0]), int(r[1])

    def load_dense(self, i, j, v):
        """从旧的整块矩阵（稀疏三元组）搬到硬盘。"""
        order = np.argsort(i, kind="stable")
        i, j, v = i[order], j[order], v[order]
        cut = np.flatnonzero(np.diff(i)) + 1
        for ii, jj, vv in zip(np.split(i, cut), np.split(j, cut), np.split(v, cut)):
            if len(ii):
                self.db.execute("INSERT OR REPLACE INTO rows VALUES (?, ?, ?, ?)",
                                (self.name, int(ii[0]), jj.astype(np.int32).tobytes(), vv.astype(np.float32).tobytes()))
        self.db.commit()


def copy_rows_file(src, dst):
    """淘汰重生时继承强者：整份硬盘文件复制。"""
    for p in (src, dst):
        k = (os.getpid(), os.path.abspath(p))
        if k in _CONNS:
            _CONNS[k][0].commit()
    close_all(dst)
    for suf in ("", "-wal", "-shm", "-journal"):
        if os.path.exists(dst + suf):
            os.remove(dst + suf)
    shutil.copyfile(src, dst)


# ───────────────────────── 词组表 ─────────────────────────
class PhraseDisk:
    """词组 id ↔ 文字，存硬盘；内存只留最近用过的（最多 cache 个）。用法和 list / dict 一样。"""

    def __init__(self, path, cache=20000):
        self.path, self.cap = path, cache
        self._db, self._n = None, None
        self._t, self._i = OrderedDict(), OrderedDict()

    def __getstate__(self):
        return dict(path=self.path, cap=self.cap)

    def __setstate__(self, s):
        self.__init__(s["path"], s["cap"])

    @property
    def db(self):
        if self._db is None:
            self._db = sqlite3.connect(self.path, timeout=60)
            self._db.execute("CREATE TABLE IF NOT EXISTS p(id INTEGER PRIMARY KEY, text TEXT UNIQUE)")
        return self._db

    @classmethod
    def write(cls, path, vocab):
        if os.path.exists(path):
            os.remove(path)
        d = cls(path)
        d.db.executemany("INSERT INTO p VALUES (?, ?)", list(enumerate(vocab)))
        d.db.commit()
        return d

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def relocate(self, run_dir):
        self.path = os.path.join(run_dir, "phrases.db")
        self._db = None

    def __len__(self):
        if self._n is None:
            self._n = self.db.execute("SELECT COUNT(*) FROM p").fetchone()[0]
        return self._n

    def _remember(self, od, k, v):
        od[k] = v
        if len(od) > self.cap:
            od.popitem(last=False)

    def __getitem__(self, i):
        if isinstance(i, slice):
            ids = range(*i.indices(len(self)))
            return [self[k] for k in ids]
        i = int(i)
        if i < 0:
            i += len(self)
        t = self._t.get(i)
        if t is None:
            r = self.db.execute("SELECT text FROM p WHERE id=?", (i,)).fetchone()
            if r is None:
                raise IndexError(i)
            t = r[0]
            self._remember(self._t, i, t)
        return t

    def __iter__(self):
        for _, t in self.db.execute("SELECT id, text FROM p ORDER BY id"):
            yield t

    # 当 idx（文字 → id）用
    def get(self, t, default=None):
        i = self._i.get(t)
        if i is None:
            r = self.db.execute("SELECT id FROM p WHERE text=?", (t,)).fetchone()
            if r is None:
                return default
            i = r[0]
            self._remember(self._i, t, i)
        return i

    def id_of(self, t):
        i = self.get(t)
        if i is None:
            raise KeyError(t)
        return i


class PhraseIndex:
    """把 PhraseDisk 包成 dict 的样子：idx[u]、u in idx、idx.get(u)。"""

    def __init__(self, disk):
        self.disk = disk

    def __getitem__(self, t):
        return self.disk.id_of(t)

    def __contains__(self, t):
        return self.disk.get(t) is not None

    def get(self, t, default=None):
        return self.disk.get(t, default)

    def __len__(self):
        return len(self.disk)
