"""课题 B1 补充分析（2026-12-12；探索性）：共同常模下的分割信度。

读 scripts/B40_common_norm.R 的输出（derivatives/norms_B1/B40_common/B40_z_split<seed>.csv.gz）。每次分割：
  站点参数：只用参考组 R（前、后两半合并）估计每个站点 × 特征的 z 均值与标准差；评估组 E 与 ASD 的两半用同一套参数。
  比较三种算法（同一批被评估者、同一 ICC(2,1) 与极端一致率函数，取自 B14）：
    original       原流程（B13：两半分别拟合常模、分别估计站点参数，TC 交叉拟合）
    common_site    共同常模 + 只由 R 估计的固定站点参数（同一常模与固定站点参数）
    common_nosite  共同常模、不做站点校正（区分常模估计与站点校正的贡献）
  组别：TC（评估组 E）与 ASD，按 ABIDE I / II 分开；指标：分区中位 ICC（及 IQR）、|z| > 2 极端偏离的正向一致率（P2）。
跨 5 次分割报告均值 ± SD，以及 common_site − original 的差值。
输出：results/B40_common_norm_reliability.json
用法：.venv_B/Scripts/python.exe -I scripts/B40_common_norm_reliability.py
"""
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
spec = importlib.util.spec_from_file_location("b14", ROOT / "scripts/B14_reliability.py")
b14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b14)
NB = ROOT / "derivatives/norms_B1"
D40 = NB / "B40_common"
KEY = ["cohort", "sub_n"]


def wide(df, val):
    return df.pivot_table(index=KEY, columns="feature", values=val)


def summarize(a, b):
    icc = b14.icc21(a, b)
    q = np.nanquantile(icc, [0.25, 0.5, 0.75])
    ext = b14.extreme_agreement(a, b)
    return {"n": int(a.shape[0]), "median_icc": float(q[1]), "iqr": [float(q[0]), float(q[2])], "p2": float(ext["pos_agreement_mean_dir"]),
            "rate_extreme": float((ext["rate_extreme_seg1"] + ext["rate_extreme_seg2"]) / 2)}


def main():
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "script": "scripts/B40_common_norm_reliability.py"}
    o1 = pd.read_csv(NB / "B13_zrc_strength_half1.csv.gz")
    o2 = pd.read_csv(NB / "B13_zrc_strength_half2.csv.gz")
    o1, o2 = o1[o1.site_ok], o2[o2.site_ok]
    ow1, ow2 = wide(o1, "zrc"), wide(o2, "zrc")
    files = sorted(D40.glob("B40_z_split*.csv.gz"))
    assert files, "先运行 scripts/B40_common_norm.R"
    per_split = {}
    for f in files:
        z = pd.read_csv(f)
        sd = int(z.split.iloc[0])
        feats = sorted(z.feature.unique())
        ref = z[z.role == "R"]
        par = ref.groupby(["site", "feature"]).z.agg(mu="mean", sdv="std").reset_index()
        z = z.merge(par, on=["site", "feature"], how="left")
        z["zc"] = (z.z - z.mu) / z.sdv
        res = {}
        for grp, role in (("TC", "E"), ("ASD", "ASD")):
            sub = z[z.role == role]
            for coh in ("abide1", "abide2"):
                s = sub[sub.cohort == coh]
                c1, c2 = s[s.cond == "half1"], s[s.cond == "half2"]
                w = {}
                for lab, val in (("common_site", "zc"), ("common_nosite", "z")):
                    a, b = wide(c1, val), wide(c2, val)
                    idx = a.index.intersection(b.index)
                    w[lab] = (a.loc[idx, feats], b.loc[idx, feats])
                idx = w["common_site"][0].index.intersection(ow1.index).intersection(ow2.index)
                cols = [c for c in feats if c in ow1.columns]
                w = {k: (a.loc[idx, cols].to_numpy(), b.loc[idx, cols].to_numpy()) for k, (a, b) in w.items()}
                w["original"] = (ow1.loc[idx, cols].to_numpy(), ow2.loc[idx, cols].to_numpy())
                res[f"{grp}_{coh}"] = {k: summarize(*v) for k, v in w.items()}
                res[f"{grp}_{coh}"]["n_features"] = len(cols)
        per_split[str(sd)] = res
        print("split", sd, {g: {k: round(v[k]["median_icc"], 3) for k in ("original", "common_site", "common_nosite")} for g, v in res.items()}, flush=True)
    out["per_split"] = per_split
    agg = {}
    for g in next(iter(per_split.values())):
        agg[g] = {}
        for k in ("original", "common_site", "common_nosite"):
            for m in ("median_icc", "p2", "rate_extreme"):
                v = np.array([per_split[s][g][k][m] for s in per_split])
                agg[g][f"{k}_{m}"] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4)}
        d = np.array([per_split[s][g]["common_site"]["median_icc"] - per_split[s][g]["original"]["median_icc"] for s in per_split])
        agg[g]["diff_common_site_minus_original_median_icc"] = {"mean": round(float(d.mean()), 4), "sd": round(float(d.std()), 4),
                                                                 "min": round(float(d.min()), 4), "max": round(float(d.max()), 4)}
        agg[g]["n_evaluated"] = int(np.mean([per_split[s][g]["original"]["n"] for s in per_split]))
    out["summary_over_splits"] = agg
    (ROOT / "results/B40_common_norm_reliability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
