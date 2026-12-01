"""E-IO 智能体：从词组池里一个个挑词组拼出输出，用强化学习（REINFORCE）根据评分自我调整。"""
import json
import math
import os
import time

import numpy as np

EOS_ID = 0
BOS_ID = 1


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class Agent:
    def __init__(self, name, V, C, seed=0, temperature=1.0, lr=0.1, style_init=0.3, mut=0.0):
        self.name = name
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.temp = float(temperature)
        self.lr = float(lr)
        self.mut = float(mut)            # 篡改率：每个词组被"篡改"的概率（会自己进化）
        self.mut_gain = 0.0              # 篡改带来的平均得分变化（看篡改后发生了什么）
        self.lineage = [name]            # 演化家谱
        # 每个智能体初始偏好不同 -> 各自形成不同的"风格"
        self.theta = self.rng.normal(0, style_init, (C, V)).astype(np.float32)  # 类型偏好
        self.W = np.zeros((V, V), np.float32)   # 题目词组 -> 输出词组 的联想
        self.T = np.zeros((V, V), np.float32)   # 上一个词组 -> 下一个词组 的拼接习惯
        self.baseline = np.zeros(C, np.float32)
        self.adv_var = np.full(C, 0.05, np.float32)
        self.src_focus = 4.0 + 2.0 * self.rng.random()   # 抓取资料时看重"相关性"的程度
        self.src_w = {}                                  # 各类型里每份资料的偏好

    # ---------- 选词组 ----------
    def _logits(self, c, prompt_idx, prev, pool):
        l = self.theta[c, pool] + self.T[prev, pool]
        if len(prompt_idx):
            l = l + self.W[np.ix_(prompt_idx, pool)].sum(0) / math.sqrt(len(prompt_idx))
        return l / self.temp

    def generate(self, c, prompt_idx, pool, max_len=12, greedy=False, temp=None):
        """pool: 候选词组 id（第 0 位必须是 EOS）。返回 (词组 id 序列, 轨迹)。"""
        old = self.temp
        if temp is not None:
            self.temp = temp
        prev, seq, trace = BOS_ID, [], []
        used = np.zeros(len(pool), bool)
        for step in range(max_len + 1):
            l = self._logits(c, prompt_idx, prev, pool).astype(np.float64)
            l[used] = -1e9                    # 同一个词组不重复用
            if step == 0:
                l[0] = -1e9                   # 至少输出一个词组
            if step == max_len:
                l[1:] = -1e9                  # 到长度上限就结束
            p = softmax(l)
            k = int(p.argmax()) if greedy else int(self.rng.choice(len(pool), p=p))
            trace.append((prev, p, k))
            if k == 0:
                break
            used[k] = True
            prev = int(pool[k])
            seq.append(prev)
        self.temp = old
        return seq, trace

    # ---------- 学习 ----------
    def _step(self, c, prompt_idx, pool, prev, p, k, scale):
        g = -p.astype(np.float32)
        g[k] += 1.0
        g *= scale / self.temp
        # 类型偏好学得慢（形成风格），题目联想学得快（贴题），拼接习惯居中（通顺）
        self.theta[c, pool] += 0.2 * g
        self.T[prev, pool] += 0.5 * g
        if len(prompt_idx):
            self.W[np.ix_(prompt_idx, pool)] += 2.0 * g / math.sqrt(len(prompt_idx))

    def reinforce(self, c, prompt_idx, pool, trace, advantage):
        """看自己的成功：好于平时就加强这条路线，差于平时就减弱。advantage 可逐步给。"""
        if np.isscalar(advantage):
            advantage = [advantage] * len(trace)
        for (prev, p, k), a in zip(trace, advantage):
            self._step(c, prompt_idx, pool, prev, p, k, self.lr * float(a))

    def imitate(self, c, prompt_idx, pool, seq, strength):
        """看别人的成功：按差距大小，向成功输出学一点（不完全照抄）。"""
        seq = [u for u in seq if u < self.W.shape[0]]
        pool = np.unique(np.concatenate([pool, np.array(seq + [EOS_ID], dtype=pool.dtype)]))
        pos = {int(u): i for i, u in enumerate(pool)}
        prev = BOS_ID
        for u in list(seq) + [EOS_ID]:
            p = softmax(self._logits(c, prompt_idx, prev, pool).astype(np.float64))
            self._step(c, prompt_idx, pool, prev, p, pos[int(u)], self.lr * strength)
            prev = int(u)

    # ---------- "自己抓取信息" ----------
    def pick_sources(self, c, n_docs, k, relevance=None):
        """自己挑资料：既看以往哪份资料带来过成功，也看资料和题目相不相关。"""
        w = self.src_w.get(c)
        if w is None or len(w) != n_docs:
            w = np.zeros(n_docs, np.float32) if w is None else np.resize(w, n_docs)
            self.src_w[c] = w
        l = w.astype(np.float64)
        if relevance is not None:
            l = l + self.src_focus * np.asarray(relevance, dtype=np.float64)
        p = softmax(l)
        k = min(k, n_docs)
        return self.rng.choice(n_docs, size=k, replace=False, p=p)

    def reward_sources(self, c, chosen, advantage, lr=0.3):
        self.src_w[c][chosen] += lr * float(advantage)

    # ---------- 演化 ----------
    def grow(self, V, C):
        """词表 / 类型变多时扩大权重（旧的记忆保留）。"""
        v0, c0 = self.W.shape[0], self.theta.shape[0]
        if V == v0 and C == c0:
            return
        th = self.rng.normal(0, 0.3, (C, V)).astype(np.float32)
        th[:c0, :v0] = self.theta
        self.theta = th
        for name in ("W", "T"):
            m = np.zeros((V, V), np.float32)
            m[:v0, :v0] = getattr(self, name)
            setattr(self, name, m)
        self.baseline = np.concatenate([self.baseline, np.zeros(C - c0, np.float32)])
        self.adv_var = np.concatenate([self.adv_var, np.full(C - c0, 0.05, np.float32)])

    def clone_from(self, other, noise=0.05):
        """淘汰后的重生：继承最强者的权重，再加一点随机变异。"""
        for name in ("theta", "W", "T"):
            src = getattr(other, name)
            m = src + (self.rng.normal(0, noise, src.shape).astype(np.float32) if name == "theta" else 0)
            setattr(self, name, m.astype(np.float32))
        self.baseline = other.baseline.copy()
        self.adv_var = other.adv_var.copy()
        self.mut = float(np.clip(other.mut * self.rng.uniform(0.7, 1.4), 0.0, 0.9))
        self.temp = other.temp * self.rng.uniform(0.9, 1.2)
        self.lineage = self.lineage + [f"←{other.name}"]

    # ---------- 存取（W/T 稀疏保存，硬盘占用小）----------
    def save(self, path):
        arrs = {"theta": self.theta, "baseline": self.baseline, "adv_var": self.adv_var}
        for name in ("W", "T"):
            m = getattr(self, name)
            nz = np.nonzero(m)
            arrs[f"{name}_i"] = nz[0].astype(np.int32)
            arrs[f"{name}_j"] = nz[1].astype(np.int32)
            arrs[f"{name}_v"] = m[nz]
        for c, w in self.src_w.items():
            arrs[f"src_{c}"] = w
        meta = dict(name=self.name, seed=self.seed, temp=self.temp, lr=self.lr, mut=self.mut,
                    mut_gain=self.mut_gain, src_focus=self.src_focus, lineage=self.lineage)
        arrs["meta"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), np.uint8)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        C, V = z["theta"].shape
        a = cls.__new__(cls)
        a.name, a.seed = meta["name"], meta["seed"]
        a.rng = np.random.default_rng([meta["seed"], os.getpid(), time.time_ns() % (2**32)])
        a.temp, a.lr, a.mut = meta["temp"], meta["lr"], meta["mut"]
        a.mut_gain, a.src_focus, a.lineage = meta["mut_gain"], meta["src_focus"], meta["lineage"]
        a.theta = z["theta"].copy()
        a.baseline, a.adv_var = z["baseline"].copy(), z["adv_var"].copy()
        for name in ("W", "T"):
            m = np.zeros((V, V), np.float32)
            m[z[f"{name}_i"], z[f"{name}_j"]] = z[f"{name}_v"]
            setattr(a, name, m)
        a.src_w = {int(k[4:]): z[k].copy() for k in z.files if k.startswith("src_")}
        return a
