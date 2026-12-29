"""课题 B1：跨 run 极端偏离重现率（表 2，S1）的极端率与机会水平，口径同表 S5：站点内置换配对，1,000 次，同号重现双向平均。
输出：results/B55_between_run_p2_chance.json
用法：.venv_B/Scripts/python.exe -I scripts/B55_between_run_p2_chance.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b14", ROOT / "scripts/B14_reliability.py")
b14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b14)


def signs(w):
    z = w.values.astype(float)
    return (np.sign(z) * (np.abs(z) > 2)).astype(np.int8)


def p2(a, b):
    both = ((a == b) & (a != 0)).sum()
    return 0.5 * (both / (a != 0).sum() + both / (b != 0).sum())


def main(nperm=1000):
    out = {}
    for name, c1, c2 in (("halves_check", "half1", "half2"), ("runs", "run1", "run2")):
        w1, w2 = b14.load_pair("strength", c1, c2)
        coh, site, dx = (w1.index.get_level_values(k).to_numpy() for k in ("cohort", "site", "dx"))
        A, B = signs(w1), signs(w2)
        for g in sorted(set(dx)):
            for c in (sorted(set(coh)) if name == "halves_check" else ["pooled"]):
                m = (dx == g) & ((coh == c) | (c == "pooled"))
                a, b = A[m], B[m]
                st = np.array([f"{x}|{y}" for x, y in zip(coh[m], site[m])])
                rng = np.random.default_rng(42)
                ch = []
                for _ in range(nperm):
                    idx = np.arange(len(st))
                    for s in np.unique(st):
                        i = np.where(st == s)[0]
                        idx[i] = rng.permutation(i)
                    ch.append(p2(a, b[idx]))
                obs, chance = float(p2(a, b)), float(np.mean(ch))
                out[f"{name}|dx={g}|{c}"] = {"n": int(m.sum()), "extreme_rate": round(float(((a != 0).mean() + (b != 0).mean()) / 2), 4),
                                             "p2": round(obs, 4), "chance": round(chance, 4), "ratio": round(obs / chance, 2)}
                print(f"{name}|dx={g}|{c}", out[f"{name}|dx={g}|{c}"], flush=True)
    (ROOT / "results/B55_between_run_p2_chance.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
