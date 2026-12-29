"""课题 B1：核查 B42 分块交错 ICC 的样本。B42 用质控前 TC 人数判定站点（≥10），比主样本多纳入站点；
本脚本用主样本（B14.load_pair，质控后 ≥10 TC 的 19 个站点，833 人）读取 B42 已保存的分块特征重算 ICC。
输出：results/B52_block_interleave_primary_sample.json
用法：.venv_B/Scripts/python.exe -I scripts/B52_block_interleave_primary_sample.py .
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
sys.stdout.reconfigure(encoding="utf-8")
spec = importlib.util.spec_from_file_location("b14", ROOT / "scripts/B14_reliability.py")
b14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b14)
w1, _ = b14.load_pair("strength", "half1", "half2")
prim = set(zip(w1.index.get_level_values("cohort"), w1.index.get_level_values("sub_n")))
qc = pd.read_csv(sorted((ROOT / "data/interim").glob("abide_rest_qc_*.csv"))[-1])
cov = qc[["cohort", "sub_n", "site", "dx_group"]].rename(columns={"dx_group": "dx"})
OUTF = ROOT / "derivatives/features_B/B42_block"
out = {}
for L in ("frame", 10, 20, 40, 80, "consecutive"):
    f = {}
    for h in ("half1", "half2"):
        df = pd.read_csv(OUTF / f"B42_strength_{L}_{h}.csv").merge(cov, on=["cohort", "sub_n"])
        df = df[[k in prim for k in zip(df.cohort, df.sub_n)]].dropna()
        f[h] = df.set_index(["cohort", "sub_n", "site", "dx"]).drop(columns=[])
    idx = f["half1"].index.intersection(f["half2"].index)
    A, B = f["half1"].loc[idx], f["half2"].loc[idx]
    site = idx.get_level_values("site")
    both = pd.concat([A, B]).groupby(level="site").mean()
    Ac, Bc = A - both.loc[site].to_numpy(), B - both.loc[site].to_numpy()
    dx, coh = idx.get_level_values("dx"), idx.get_level_values("cohort")
    res = {}
    for g, code in (("TC", 2), ("ASD", 1)):
        for c in ("abide1", "abide2"):
            m = (dx == code) & (coh == c)
            res[f"{g}_{c}"] = [int(m.sum()), round(float(np.median(b14.icc21(Ac.values[m], Bc.values[m]))), 3),
                               round(float(np.median(b14.icc21(A.values[m], B.values[m]))), 3)]
    out[str(L)] = res
    print(L, res, flush=True)
(ROOT / "results/B52_block_interleave_primary_sample.json").write_text(json.dumps({"note": "values: [n, median ICC site-mean removed, median ICC raw]", "blocks": out}, indent=2), encoding="utf-8")
