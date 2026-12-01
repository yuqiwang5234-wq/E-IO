"""篡改：拼的时候不加限制，允许它改字、删字、换位、插入随机信息、把两个词组嫁接在一起，
然后记录"篡改后发生了什么"（得分变高还是变低）。"""


OPS = ("改字", "删字", "叠字", "换位", "插入随机", "嫁接", "倒序", "加字")


def mutate(units, rate, rng, charset, vocab):
    """units: 词组字符串列表。返回 (篡改后的列表, 用了哪些操作)。"""
    out, ops = list(units), []
    if rate <= 0 or not out:
        return out, ops
    i = 0
    while i < len(out):
        if rng.random() < rate:
            op = OPS[int(rng.integers(len(OPS)))]
            u = out[i]
            if op == "改字" and u:
                j = int(rng.integers(len(u)))
                out[i] = u[:j] + charset[int(rng.integers(len(charset)))] + u[j + 1:]
            elif op == "删字" and len(u) > 1:
                j = int(rng.integers(len(u)))
                out[i] = u[:j] + u[j + 1:]
            elif op == "叠字" and u:
                j = int(rng.integers(len(u)))
                out[i] = u[:j + 1] + u[j:]
            elif op == "换位" and i + 1 < len(out):
                out[i], out[i + 1] = out[i + 1], out[i]
            elif op == "插入随机":
                out.insert(i, vocab[int(rng.integers(2, len(vocab)))])
                i += 1
            elif op == "嫁接":
                v = vocab[int(rng.integers(2, len(vocab)))]
                out[i] = u[: max(1, len(u) // 2)] + v[len(v) // 2:]
            elif op == "加字":   # 允许加入别的字（不限于原来的字）
                j = int(rng.integers(len(u) + 1))
                out[i] = u[:j] + charset[int(rng.integers(len(charset)))] + u[j:]
            elif op == "倒序" and len(u) > 1:
                out[i] = u[::-1]
            else:
                i += 1
                continue
            ops.append(op)
        i += 1
    return [u for u in out if u], ops
