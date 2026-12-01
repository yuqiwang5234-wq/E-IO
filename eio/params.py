"""eio params：数一数模型到底有多少参数（以及其中真正练到的有多少）。"""
import glob
import os

import numpy as np


def count(run_dir):
    rows, tot_cap, tot_used = [], 0, 0
    for f in sorted(glob.glob(os.path.join(run_dir, "agents", "*.npz"))):
        z = np.load(f)
        C, V = z["theta"].shape
        cap = C * V + 2 * V * V + 2 * C               # theta + W + T + baseline/adv_var
        used = int(np.count_nonzero(z["theta"])) + len(z["W_v"]) + len(z["T_v"]) + 2 * C
        rows.append(dict(agent=os.path.basename(f)[:-4], vocab=V, categories=C, capacity=cap, trained=used,
                         share=round(used / cap, 4)))
        tot_cap += cap
        tot_used += used
    return dict(agents=rows, capacity=tot_cap, trained=tot_used)


def human(n):
    for unit, v in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= v:
            return f"{n / v:.3g}{unit}"
    return str(n)
