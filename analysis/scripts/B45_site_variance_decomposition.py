"""课题 B1 补充分析（2026-12-17；探索性）：原始 FC 强度的三层方差分解。

去除站点均值后 ICC 由 0.26–0.33 降到 0.17–0.21，此处做方差分解，
区分扫描站点差异、稳定的个体间差异与被站点校正去掉的部分。
数据：B11 前、后两半 FC 强度（与主分析特征相同，未经常模与站点校正）；样本 = 主分析 site_ok 站点（取自 B13）。
每个分区、按 ABIDE I / II × TC / ASD 分别用矩估计（嵌套设计：站点 > 个体 > 半段）：
  个体内方差 σ²_w = mean((x₁ − x₂)² / 2)
  站点内个体间方差 σ²_b = 合并站点内 var(个体均值) − σ²_w / 2
  站点间方差 σ²_site = (MS_站点间 − MS_站点内) / n₀（个体均值的不平衡单因素方差分析，n₀ 为有效每站人数）
  负值截断为 0。报告三者占总方差的比例，以及
  ICC_含站点 = (σ²_site + σ²_b) / (σ²_site + σ²_b + σ²_w)（不做站点校正时的信度上限）
  ICC_去站点 = σ²_b / (σ²_b + σ²_w)（去除站点均值后的信度）。
取各分区中位数（及 IQR）。另报直接计算的 ICC(2,1)（未校正 / 去站点均值）作为核对。
输出：results/B45_site_variance_decomposition.json
用法：.venv_B/Scripts/python.exe -I scripts/B45_site_variance_decomposition.py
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
FB = ROOT / "derivatives/features_B"
KEY = ["cohort", "sub_n"]


def decompose(x1, x2, site):
    """x1, x2: n × p；site: 长度 n。返回各分区的 σ²_site、σ²_b、σ²_w。"""
    sw = np.mean((x1 - x2) ** 2, axis=0) / 2
    m = (x1 + x2) / 2
    sites = pd.unique(site)
    ns = np.array([(site == s).sum() for s in sites])
    means = np.vstack([m[site == s].mean(0) for s in sites])
    within = np.vstack([((m[site == s] - means[k]) ** 2).sum(0) for k, s in enumerate(sites)]).sum(0) / (len(m) - len(sites))
    sb = np.clip(within - sw / 2, 0, None)
    # 不平衡单因素方差分析（个体均值按站点分组）：σ²_site = (MS_between − MS_within) / n₀
    N, S = ns.sum(), len(sites)
    grand = (means * ns[:, None]).sum(0) / N
    msb = (ns[:, None] * (means - grand) ** 2).sum(0) / (S - 1)
    n0 = (N - (ns ** 2).sum() / N) / (S - 1)
    ssite = np.clip((msb - within) / n0, 0, None)
    return ssite, sb, sw


def q(v):
    a = np.nanquantile(v, [0.25, 0.5, 0.75])
    return {"median": round(float(a[1]), 4), "iqr": [round(float(a[0]), 4), round(float(a[2]), 4)]}


def main():
    h1 = pd.read_csv(FB / "B11_strength_half1.csv").set_index(KEY)
    h2 = pd.read_csv(FB / "B11_strength_half2.csv").set_index(KEY)
    zr = pd.read_csv(ROOT / "derivatives/norms_B1/B13_zrc_strength_half1.csv.gz", usecols=["cohort", "sub_n", "site", "dx", "site_ok"]).drop_duplicates(KEY)
    zr = zr[zr.site_ok].set_index(KEY)
    feats = [c for c in h1.columns if c in h2.columns]
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "script": "scripts/B45_site_variance_decomposition.py",
           "n_features": len(feats), "groups": {}}
    for coh in ("abide1", "abide2"):
        for dx in sorted(zr.dx.unique()):
            idx = zr[(zr.index.get_level_values(0) == coh) & (zr.dx == dx)].index.intersection(h1.index).intersection(h2.index)
            site = zr.loc[idx, "site"].to_numpy()
            x1, x2 = h1.loc[idx, feats].to_numpy(float), h2.loc[idx, feats].to_numpy(float)
            ssite, sb, sw = decompose(x1, x2, site)
            tot = ssite + sb + sw
            # 直接计算的 ICC(2,1) 作核对
            sm = pd.DataFrame((x1 + x2) / 2).groupby(site).transform("mean").to_numpy()
            icc_raw = b14.icc21(x1, x2)
            icc_rc = b14.icc21(x1 - sm, x2 - sm)
            g = f"{ {1: 'ASD', 2: 'TC'}.get(int(dx), dx)}_{coh}"
            out["groups"][g] = {
                "n": int(len(idx)), "n_sites": int(len(pd.unique(site))),
                "prop_site": q(ssite / tot), "prop_between_within_site": q(sb / tot), "prop_within_person": q(sw / tot),
                "icc_incl_site_from_components": q((ssite + sb) / tot), "icc_site_removed_from_components": q(sb / (sb + sw)),
                "icc21_raw_direct": q(icc_raw), "icc21_site_mean_removed_direct": q(icc_rc),
                "ratio_between_to_within_person": q(sb / sw)}
            r = out["groups"][g]
            print(g, "n", r["n"], "sites", r["n_sites"], "| 站点", r["prop_site"]["median"], "个体间", r["prop_between_within_site"]["median"],
                  "个体内", r["prop_within_person"]["median"], "| ICC 含站点", r["icc_incl_site_from_components"]["median"],
                  "去站点", r["icc_site_removed_from_components"]["median"], "| 直接 ICC", r["icc21_raw_direct"]["median"],
                  r["icc21_site_mean_removed_direct"]["median"], flush=True)
    (ROOT / "results/B45_site_variance_decomposition.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
