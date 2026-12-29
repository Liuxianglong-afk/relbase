"""课题 B1 补充分析（2026-12-12；探索性）：方差分量、块交错分半与时间自相关。

逐帧交错分半共享时间自相关与滤波信息，不能区分“分钟级 FC 波动”与估计误差；
低 ICC 可能来自个体内变异大、个体间差异小或两者；个体内变异可有生物学与技术两种来源。
1. 方差分量（B13 主分析的前、后两半 z，site_ok）：每个分区由 ICC(2,1) 的均方得到
   个体间方差 σ²_s = (MSR − MSE)/2、半段间方差 σ²_h = (MSC − MSE)/n、残差（个体内）方差 σ²_e = MSE；
   另报 SEM = √MSE、MDC95 = 1.96·√2·SEM、|z₁ − z₂| 的中位数。按 ABIDE I / II × TC / ASD 报告分区中位数。
2. 块交错分半：保留帧（FD 0.20 mm）按采集时间划入长 L 秒的连续块，偶数块归前半、奇数块归后半，两半取相同帧数；
   L ∈ {1 帧（即原 odd/even）、10、20、40、80 s}，另加连续前后两半作对照。特征 = FC 强度（与 B11 定义相同）。
   对去除站点均值（每个站点 × 分区）后的 FC 强度计算分区 ICC(2,1)，并报告两半帧之间最近距离的中位数（秒）。
3. 时间自相关：在每人最长的连续保留段内估计各分区时间序列自相关降到 0.1 以下的滞后（秒），报告中位数。
输出：results/B42_variance_components_block_interleave.json；derivatives/features_B/B42_block/B42_strength_<L>_{half1,half2}.csv
用法：.venv_B/Scripts/python.exe -I scripts/B42_variance_components_block_interleave.py [--max-subj N]
"""
import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
spec = importlib.util.spec_from_file_location("b14", ROOT / "scripts/B14_reliability.py")
b14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b14)
NB = ROOT / "derivatives/norms_B1"
OUTF = ROOT / "derivatives/features_B/B42_block"
BLOCKS = ("frame", 10, 20, 40, 80, "consecutive")


def strength(ts):
    z = np.arctanh(np.clip(np.corrcoef(ts.T), -0.9999, 0.9999))
    np.fill_diagonal(z, 0)
    return np.where(z > 0, z, 0).sum(1) / (z.shape[0] - 1)


def var_components(a, b):
    n = a.shape[0]
    x = np.stack([a, b], axis=2)
    m = x.mean(axis=(0, 2)); rm = x.mean(axis=2); cm = x.mean(axis=0)
    ssr = 2 * ((rm - m) ** 2).sum(0); ssc = n * ((cm - m[:, None]) ** 2).sum(1)
    sse = ((x - m[None, :, None]) ** 2).sum(axis=(0, 2)) - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc, sse / (n - 1)
    return {"between_person": np.maximum((msr - mse) / 2, 0), "between_half": np.maximum((msc - mse) / n, 0), "within_person": mse,
            "sem": np.sqrt(mse), "mdc95": 1.96 * np.sqrt(2) * np.sqrt(mse), "abs_diff": np.median(np.abs(a - b), axis=0),
            "icc": b14.icc21(a, b)}


def split_blocks(idx, tr, L):
    if L == "consecutive":
        h = len(idx) // 2
        return idx[:h], idx[h:2 * h]
    if L == "frame":
        h = len(idx) // 2
        return idx[0::2][:h], idx[1::2][:h]
    blk = np.floor(idx * tr / L).astype(int)
    a, b = idx[blk % 2 == 0], idx[blk % 2 == 1]
    h = min(len(a), len(b))
    return a[:h], b[:h]


def nearest_gap(a, b, tr):
    pos = np.searchsorted(b, a)
    left = np.abs(a - b[np.clip(pos - 1, 0, len(b) - 1)]); right = np.abs(b[np.clip(pos, 0, len(b) - 1)] - a)
    return float(np.median(np.minimum(left, right)) * tr)


def acf_lag(ts, idx, tr, thr=0.1):
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    seg = max(runs, key=len)
    x = ts[seg] - ts[seg].mean(0)
    if len(seg) < 20:
        return np.nan
    den = (x ** 2).sum(0)
    for lag in range(1, len(seg) // 2):
        r = (x[lag:] * x[:-lag]).sum(0) / den
        if np.median(r) < thr:
            return lag * tr
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-subj", type=int, default=0)
    args = ap.parse_args()
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "script": "scripts/B42_variance_components_block_interleave.py"}

    # 1. 方差分量（z）
    vc = {}
    w1, w2 = b14.load_pair("strength", "half1", "half2")
    dx, coh = w1.index.get_level_values("dx"), w1.index.get_level_values("cohort")
    for g, code in (("TC", 2), ("ASD", 1)):
        for c in ("abide1", "abide2"):
            m = (dx == code) & (coh == c)
            r = var_components(w1.values[m], w2.values[m])
            vc[f"{g}_{c}"] = {"n": int(m.sum()), **{k: round(float(np.median(v)), 4) for k, v in r.items()},
                              "share_between_of_total": round(float(np.median(r["between_person"] / (r["between_person"] + r["between_half"] + r["within_person"]))), 4)}
    out["variance_components_z"] = vc
    print("variance components", json.dumps(vc, ensure_ascii=False), flush=True)

    # 2–3. 块交错分半与自相关
    qc = pd.read_csv(sorted((ROOT / "data/interim").glob("abide_rest_qc_*.csv"))[-1])
    man = pd.read_csv(sorted((ROOT / "data/interim").glob("abide_dcan_manifest_*.csv"))[-1])[["cohort", "sub_n", "ses"]]
    s = qc[qc["pass_fd20"]].merge(man, on=["cohort", "sub_n"]).reset_index(drop=True)
    if args.max_subj:
        s = s.head(args.max_subj)
    rows = {(L, h): [] for L in BLOCKS for h in ("half1", "half2")}
    gaps = {L: [] for L in BLOCKS}
    nfr = {L: [] for L in BLOCKS}
    lags, names = [], None
    for i, r in enumerate(s.itertuples(), 1):
        d = ROOT / "data/raw/abide_dcan" / r.cohort / f"sub-{r.sub_n}" / r.ses / "func"
        img = nib.load(next(d.glob("*atlas-HCP2016FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii")))
        nm = [str(x) for x in img.header.get_axis(1).name]
        names = names or nm
        assert nm == names
        ts = img.get_fdata(dtype=np.float64)
        md = sio.loadmat(next(d.glob("*motion_mask.mat")), squeeze_me=True, struct_as_record=False)["motion_data"]
        e = [x for x in md if round(float(x.FD_threshold), 2) == 0.20][0]
        idx = np.where(np.asarray(e.frame_removal) == 0)[0]
        tr = float(e.epi_TR)
        for L in BLOCKS:
            a, b = split_blocks(idx, tr, L)
            if len(a) < 30:
                rows[(L, "half1")].append([r.cohort, r.sub_n, *([np.nan] * len(names))]); rows[(L, "half2")].append([r.cohort, r.sub_n, *([np.nan] * len(names))])
                continue
            rows[(L, "half1")].append([r.cohort, r.sub_n, *strength(ts[a])]); rows[(L, "half2")].append([r.cohort, r.sub_n, *strength(ts[b])])
            gaps[L].append(nearest_gap(a, b, tr)); nfr[L].append(len(a) * tr)
        lags.append(acf_lag(ts, idx, tr))
        if i % 100 == 0:
            print(f"  {i}/{len(s)}", flush=True)
    OUTF.mkdir(parents=True, exist_ok=True)
    cov = qc[["cohort", "sub_n", "site", "dx_group"]].rename(columns={"dx_group": "dx"})
    # 主样本（质控后 ≥ 10 名 TC 的 19 个站点，833 人），与方差分量部分一致。2026-12-18 更正：此前按质控前 TC 人数判定站点，
    # 多纳入了主分析排除的站点（n = 293/211/236/150）；主样本结果见 scripts/B52_block_interleave_primary_sample.py。
    prim = set(zip(w1.index.get_level_values("cohort"), w1.index.get_level_values("sub_n")))
    blk = {}
    for L in BLOCKS:
        f = {}
        for h in ("half1", "half2"):
            df = pd.DataFrame(rows[(L, h)], columns=["cohort", "sub_n", *names])
            df.to_csv(OUTF / f"B42_strength_{L}_{h}.csv", index=False)
            df = df.merge(cov, on=["cohort", "sub_n"])
            df = df[[k in prim for k in zip(df.cohort, df.sub_n)]].dropna()
            f[h] = df.set_index(["cohort", "sub_n", "site", "dx"])[names]
        idx2 = f["half1"].index.intersection(f["half2"].index)
        A, B = f["half1"].loc[idx2], f["half2"].loc[idx2]
        site = idx2.get_level_values("site")
        both = pd.concat([A, B]).groupby(level="site").mean()      # 站点均值用两半合并（两半共用，避免两半各自去均值）
        Ac, Bc = A - both.loc[site].to_numpy(), B - both.loc[site].to_numpy()
        res = {"median_gap_s": round(float(np.median(gaps[L])), 2), "median_half_seconds": round(float(np.median(nfr[L])), 1)}
        dx2, coh2 = idx2.get_level_values("dx"), idx2.get_level_values("cohort")
        for g, code in (("TC", 2), ("ASD", 1)):
            for c in ("abide1", "abide2"):
                m = (dx2 == code) & (coh2 == c)
                res[f"{g}_{c}"] = {"n": int(m.sum()), "median_icc_site_mean_removed": round(float(np.median(b14.icc21(Ac.values[m], Bc.values[m]))), 4),
                                   "median_icc_raw": round(float(np.median(b14.icc21(A.values[m], B.values[m]))), 4)}
        blk[str(L)] = res
        print("block", L, res, flush=True)
    out["block_interleave_fc_strength"] = blk
    lg = np.array(lags, dtype=float)
    out["autocorrelation"] = {"median_lag_acf_below_0.1_s": round(float(np.nanmedian(lg)), 1),
                              "iqr_s": [round(float(x), 1) for x in np.nanpercentile(lg, [25, 75])], "n": int(np.isfinite(lg).sum())}
    print("acf", out["autocorrelation"], flush=True)
    name = "B42_variance_components_block_interleave.json" if not args.max_subj else "B42_variance_components_block_interleave_test.json"
    (ROOT / "results" / name).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", name)


if __name__ == "__main__":
    main()
