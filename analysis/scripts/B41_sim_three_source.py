"""课题 B1 补充分析（2026-12-12；探索性）：三源模拟与等信度比较。

问题：原模拟 z = k[√r·T + √(1−r)·E]、T = √s·C + √(1−s)·U 中，共享比例 s 增大会减少稳定的个体间方差，
实际组内 ICC = r(1−s) / [r(1−s) + (1−r)]；s = 1 时 ICC = 0。原图 7、Table S8、S14b 因此在不同有效信度下比较。

本脚本：
1. 诊断（报告每个条件的实际 ICC）：原参数化下，名义 r × s 的实际 ICC（解析式 + 模拟两次测量的中位 ICC(2,1)）。
2. 三源模型：潜变量 = √a·C + √b·U + √c·E，再除以 √(a+b+c)。C 为共享疾病相关异常（每次重复抽 1 次；亚型时每亚型 1 个），
   U 为稳定个体差异，E 为测量误差。取 b = ρ、c = 1−ρ，故实际 ICC = b/(b+c) = ρ 与 s 无关；a = s/(1−s)·ρ，
   s = a/(a+b) 为稳定信号中共享部分的比例（与原定义同义）；另报 d = √(a/(b+c))，即共享异常相当于组内标准差的倍数。
   s = 0 时与原模型完全相同（零分布不变）；s 只能 < 1（s = 1 意味着没有个体差异，ICC 无法固定）。
3. 高斯尺度网格（重画图 7 用）：ρ ∈ {0.1…0.9, 0.353} × s ∈ S_GRID，均值 Jaccard（|z| > 2），并报告每个条件模拟两次测量的实际中位 ICC。
4. 经验边缘（替换原 B26 主结果、B30 亚型）：ASD ABIDE I / II，逐分区全长信度（B26 校准后），跨站点 Jaccard；
   基线曲线、隐含共享比例、80% 检出力的最小可检出 s（k = 1, 2, 3, 5 亚型）。
种子：曲线 42/7/123/2024 × 25 次；零分布 seed 42 × 1000（与 B26 相同）；效能每个 s 200 次。
输出：results/B41_sim_three_source.json
用法：.venv_B/Scripts/python.exe -I scripts/B41_sim_three_source.py [--quick]
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "relbase"))
from relbase import (BaselineModel, estimate_inputs, icc21, implied_shared_fraction, marginal_quantiles,  # noqa: E402
                     mean_jaccard, spearman_brown)

NB = ROOT / "derivatives/norms_B1"
sys.stdout.reconfigure(encoding="utf-8")
IDX = ["cohort", "sub_n", "site", "dx"]
SEEDS = (42, 7, 123, 2024)
S_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)
RHO_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
S_POWER = tuple(np.round(np.r_[np.arange(0.01, 0.10, 0.01), np.arange(0.10, 0.41, 0.025)], 3))


def wide(cond):
    z = pd.read_csv(NB / f"B13_zrc_strength_{cond}.csv.gz")
    z = z[z.site_ok]
    return z.pivot_table(index=IDX, columns="feature", values="zrc").dropna()


def three_source(model, rng, n, rho, s, k=1, n_meas=1):
    """三源模型：返回 n_meas 次独立测量（同一 C、U，独立 E），已映射到模型边缘分布或乘以 scale。"""
    rho = model._reliability(rho)
    b, c = rho, 1.0 - rho
    a = (s / (1.0 - s)) * rho if s > 0 else np.zeros_like(rho)
    tot = a + b + c
    C = model._draw(rng, model.L_signal, k)
    g = np.zeros(n, dtype=int) if k == 1 else rng.permutation(np.arange(n) % k)
    stable = np.sqrt(a) * C[g] + np.sqrt(b) * model._draw(rng, model.L_signal, n)
    out = []
    for _ in range(n_meas):
        lat = (stable + np.sqrt(c) * model._draw(rng, model.L_noise, n)) / np.sqrt(tot)
        out.append(model._to_marginal(lat) if model.marginal is not None else model.scale * lat)
    return out


def old_model_pair(model, rng, n, r, s):
    """原参数化：两次独立测量（用于诊断实际 ICC）。"""
    rr = model._reliability(r)
    T = np.sqrt(s) * model._draw(rng, model.L_signal, 1) + np.sqrt(1 - s) * model._draw(rng, model.L_signal, n)
    out = []
    for _ in range(2):
        lat = np.sqrt(rr) * T + np.sqrt(1 - rr) * model._draw(rng, model.L_noise, n)
        out.append(model._to_marginal(lat) if model.marginal is not None else model.scale * lat)
    return out


def med_icc(a, b):
    return float(np.median(icc21(a, b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="少量重复，仅检查流程")
    args = ap.parse_args()
    reps_curve, reps_null, reps_power, reps_icc = (3, 100, 30, 2) if args.quick else (25, 1000, 200, 10)
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "script": "scripts/B41_sim_three_source.py",
           "quick": args.quick, "reps": {"curve_per_seed": reps_curve, "null": reps_null, "power": reps_power, "achieved_icc": reps_icc}}

    full, h1, h2 = wide("full"), wide("half1"), wide("half2")
    idx = full.index.intersection(h1.index).intersection(h2.index)
    full, h1, h2 = full.loc[idx], h1.loc[idx], h2.loc[idx]
    dx, coh, site = (idx.get_level_values(k).to_numpy() for k in ["dx", "cohort", "site"])
    tc = dx == 2
    est = estimate_inputs(full.values[tc], h1.values[tc], h2.values[tc])
    R_obs, R_noise = est["R_signal"], est["R_noise"]
    b26 = json.loads((ROOT / "results/B26_relbase_empirical_marginal.json").read_text(encoding="utf-8"))
    factor = float(b26["calibration"]["reliability_scale_factor"])
    rel_full = spearman_brown(np.clip(np.clip(est["reliability_half"], 0, 1) * factor, 0, 1), 2)
    rho_med = float(np.median(rel_full))
    k_asd = float(full.values[~tc].std())
    n_asd1 = int(((coh == "abide1") & ~tc).sum())
    out["inputs"] = {"median_full_reliability": round(rho_med, 4), "reliability_scale_factor_from_B26": factor,
                     "k_asd_sd": round(k_asd, 4), "n_sim_gaussian": n_asd1}
    gauss = BaselineModel(R_obs, R_noise, scale=k_asd)

    # 1. 诊断：原参数化的实际 ICC
    diag = {}
    for r in (0.2, round(rho_med, 3), 0.5, 0.9):
        for s in (0.0, 0.25, 0.5, 0.75, 1.0):
            rng = np.random.default_rng(42 + int(1000 * s) + int(1e5 * r))
            sim = [med_icc(*old_model_pair(gauss, rng, n_asd1, r, s)) for _ in range(reps_icc)]
            diag[f"r={r}|s={s}"] = {"nominal_r": r, "s": s, "achieved_icc_analytic": round(r * (1 - s) / (r * (1 - s) + 1 - r), 4),
                                    "achieved_icc_simulated": round(float(np.mean(sim)), 4)}
    out["diagnosis_original_parameterization"] = diag
    print("diagnosis", {k: (v["achieved_icc_analytic"], v["achieved_icc_simulated"]) for k, v in diag.items() if v["nominal_r"] == round(rho_med, 3)}, flush=True)

    # 3. 高斯尺度网格（三源，固定实际 ICC）
    grid = {}
    for rho in sorted(set(RHO_GRID + (round(rho_med, 3),))):
        for s in S_GRID:
            per_seed, icc_sim = [], []
            for sd in SEEDS:
                rng = np.random.default_rng(sd + int(1000 * s) + int(1e5 * rho))
                per_seed.append(np.mean([mean_jaccard(three_source(gauss, rng, n_asd1, rho, s)[0]) for _ in range(reps_curve)]))
            rng = np.random.default_rng(99 + int(1000 * s) + int(1e5 * rho))
            for _ in range(reps_icc):
                icc_sim.append(med_icc(*three_source(gauss, rng, n_asd1, rho, s, n_meas=2)))
            grid[f"rho={rho}|s={s}"] = {"rho": rho, "s": s, "d_shared_in_within_sd": round(float(np.sqrt(s / (1 - s) * rho)), 4),
                                        "mean_jaccard": round(float(np.mean(per_seed)), 5), "sd_over_seeds": round(float(np.std(per_seed)), 5),
                                        "achieved_icc_simulated": round(float(np.mean(icc_sim)), 4)}
        print("rho", rho, [(grid[f"rho={rho}|s={s}"]["mean_jaccard"], grid[f"rho={rho}|s={s}"]["achieved_icc_simulated"]) for s in S_GRID], flush=True)
    out["gaussian_grid_three_source"] = grid

    # 4. 经验边缘：ASD 各队列
    emp = {}
    for c in ("abide1", "abide2"):
        m = (coh == c) & ~tc
        n = int(m.sum())
        model = BaselineModel(R_obs, R_noise, marginal=marginal_quantiles(full.values[m]))
        obs = mean_jaccard(full.values[m], 2.0, blocks=site[m])
        rng = np.random.default_rng(42)
        null = np.array([mean_jaccard(three_source(model, rng, n, rel_full, 0.0)[0]) for _ in range(reps_null)])
        q95 = float(np.quantile(null, 0.95))
        curve = []
        for s in S_GRID:
            per_seed, pooled = [], []
            for sd in SEEDS:
                rng = np.random.default_rng(sd + int(1000 * s))
                v = [mean_jaccard(three_source(model, rng, n, rel_full, s)[0]) for _ in range(reps_curve)]
                per_seed.append(np.mean(v)); pooled += v
            curve.append({"s": s, "mean": float(np.mean(per_seed)), "sd_over_seeds": float(np.std(per_seed)),
                          "q025": float(np.quantile(pooled, 0.025)), "q975": float(np.quantile(pooled, 0.975))})
        rng = np.random.default_rng(7)
        icc_by_s = {str(s): round(float(np.mean([med_icc(*three_source(model, rng, n, rel_full, s, n_meas=2)) for _ in range(reps_icc)])), 4)
                    for s in S_GRID}
        res = {"n": n, "observed_between_site": round(obs, 5), "null_mean": round(float(null.mean()), 5), "null_q95": round(q95, 5),
               "p_one_sided_vs_s0": round(float((1 + (null >= obs).sum()) / (reps_null + 1)), 4),
               "curve": [{kk: round(v, 5) for kk, v in cc.items()} for cc in curve],
               "achieved_icc_by_s": icc_by_s, "implied_shared_fraction": implied_shared_fraction(obs, curve)}
        for k in (1, 2, 3, 5):
            power = {}
            for s in S_POWER:
                rng = np.random.default_rng(1000 + int(s * 1000) + 10 * k)
                alt = np.array([mean_jaccard(three_source(model, rng, n, rel_full, float(s), k=k)[0]) for _ in range(reps_power)])
                power[float(s)] = round(float((alt > q95).mean()), 3)
            ss, pw = np.array(list(power)), np.array(list(power.values()))
            s80 = float(np.interp(0.8, np.maximum.accumulate(pw), ss)) if pw.max() >= 0.8 else None
            res[f"k={k}"] = {"power_by_s": power, "min_detectable_s_power80": None if s80 is None else round(s80, 3),
                             "d_at_s80": None if s80 is None else round(float(np.sqrt(s80 / (1 - s80) * rho_med)), 3)}
            print(c, "k", k, "s80", res[f"k={k}"]["min_detectable_s_power80"], flush=True)
        old = b26["primary_threshold"][f"ASD_{c}"]
        res["original_B26_for_comparison"] = {"implied_shared_fraction": old["implied_shared_fraction"],
                                              "min_detectable_s_power80": old["min_detectable_s_power80"],
                                              "observed_between_site": old["observed_between_site"]}
        emp[f"ASD_{c}"] = res
        print(c, "obs", res["observed_between_site"], "null", res["null_mean"], "p", res["p_one_sided_vs_s0"],
              "implied", res["implied_shared_fraction"], flush=True)
    out["empirical_marginal_three_source"] = emp
    name = "B41_sim_three_source_quick.json" if args.quick else "B41_sim_three_source.json"
    (ROOT / "results" / name).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", name)


if __name__ == "__main__":
    main()
