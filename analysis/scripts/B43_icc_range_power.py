"""课题 B1 补充分析（2026-12-12；探索性）：全长信度假设的敏感性。

问题：与观测数据的比较和检出力依赖 Spearman–Brown 外推的全长 ICC ≈ 0.35；在合理范围（如 0.20–0.50）内重复，
确认关于共享偏离程度与最小可检出共享比例的结论是否随假设信度明显改变。
做法：用 B41 的三源模型（实际 ICC 固定，s = 稳定信号中共享部分比例）。逐分区全长信度向量（B26 校准、Spearman–Brown）按比例缩放，
使其中位数等于目标 ICC ∈ {0.20, 0.25, …, 0.50}（截断于 [0, 0.99]），并以模拟两次测量的中位 ICC(2,1) 核对实际值。
每个目标 ICC、每个 ASD 队列（跨站点配对，|z| > 2，经验边缘）：
  零分布（s = 0，1000 次，seed 42）→ 单侧 P 与 95% 分位；基线曲线（s 网格，4 种子 × 25）→ 隐含共享比例；
  检出力（k = 1, 2, 3, 5 亚型；每个 s 200 次；连续两点 ≥ 0.95 后停止）→ 80% 检出力最小可检出 s 与对应效应量 d。
输出：results/B43_icc_range_power.json
用法：.venv_B/Scripts/python.exe -I scripts/B43_icc_range_power.py [--quick]
"""
import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b41", ROOT / "scripts/B41_sim_three_source.py")
b41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b41)
from relbase import BaselineModel, estimate_inputs, implied_shared_fraction, marginal_quantiles, mean_jaccard, spearman_brown  # noqa: E402

TARGETS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
S_CURVE = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)
S_POWER = b41.S_POWER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    reps_curve, reps_null, reps_power, reps_icc = (3, 100, 30, 2) if args.quick else (25, 1000, 200, 10)
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "script": "scripts/B43_icc_range_power.py", "quick": args.quick,
           "reps": {"curve_per_seed": reps_curve, "null": reps_null, "power": reps_power, "achieved_icc": reps_icc}}
    full, h1, h2 = b41.wide("full"), b41.wide("half1"), b41.wide("half2")
    idx = full.index.intersection(h1.index).intersection(h2.index)
    full, h1, h2 = full.loc[idx], h1.loc[idx], h2.loc[idx]
    dx, coh, site = (idx.get_level_values(k).to_numpy() for k in ["dx", "cohort", "site"])
    tc = dx == 2
    est = estimate_inputs(full.values[tc], h1.values[tc], h2.values[tc])
    R_obs, R_noise = est["R_signal"], est["R_noise"]
    factor = json.loads((ROOT / "results/B26_relbase_empirical_marginal.json").read_text(encoding="utf-8"))["calibration"]["reliability_scale_factor"]
    rel_full = spearman_brown(np.clip(np.clip(est["reliability_half"], 0, 1) * factor, 0, 1), 2)
    base_med = float(np.median(rel_full))
    out["inputs"] = {"median_full_reliability_projected": round(base_med, 4)}
    res = {}
    for c in ("abide1", "abide2"):
        m = (coh == c) & ~tc
        n = int(m.sum())
        model = BaselineModel(R_obs, R_noise, marginal=marginal_quantiles(full.values[m]))
        obs = mean_jaccard(full.values[m], 2.0, blocks=site[m])
        per_c = {"n": n, "observed_between_site": round(obs, 5)}
        for t in TARGETS:
            rel = np.clip(rel_full * (t / base_med), 0, 0.99)
            rng = np.random.default_rng(7)
            ach = float(np.mean([b41.med_icc(*b41.three_source(model, rng, n, rel, 0.0, n_meas=2)) for _ in range(reps_icc)]))
            rng = np.random.default_rng(42)
            null = np.array([mean_jaccard(b41.three_source(model, rng, n, rel, 0.0)[0]) for _ in range(reps_null)])
            q95 = float(np.quantile(null, 0.95))
            curve = []
            for s in S_CURVE:
                per_seed, pooled = [], []
                for sd in b41.SEEDS:
                    rng = np.random.default_rng(sd + int(1000 * s) + int(1e4 * t))
                    v = [mean_jaccard(b41.three_source(model, rng, n, rel, s)[0]) for _ in range(reps_curve)]
                    per_seed.append(np.mean(v)); pooled += v
                curve.append({"s": s, "mean": float(np.mean(per_seed)), "sd_over_seeds": float(np.std(per_seed)),
                              "q025": float(np.quantile(pooled, 0.025)), "q975": float(np.quantile(pooled, 0.975))})
            row = {"target_median_icc": t, "achieved_median_icc": round(ach, 4), "null_mean": round(float(null.mean()), 5),
                   "null_q95": round(q95, 5), "p_one_sided_vs_s0": round(float((1 + (null >= obs).sum()) / (reps_null + 1)), 4),
                   "curve": [{kk: round(v, 5) for kk, v in cc.items()} for cc in curve],
                   "implied_shared_fraction": implied_shared_fraction(obs, curve)}
            for k in (1, 2, 3, 5):
                power, hi = {}, 0
                for s in S_POWER:
                    rng = np.random.default_rng(1000 + int(s * 1000) + 10 * k + int(1e4 * t))
                    alt = np.array([mean_jaccard(b41.three_source(model, rng, n, rel, float(s), k=k)[0]) for _ in range(reps_power)])
                    power[float(s)] = round(float((alt > q95).mean()), 3)
                    hi = hi + 1 if power[float(s)] >= 0.95 else 0
                    if hi >= 2:
                        break
                ss, pw = np.array(list(power)), np.array(list(power.values()))
                s80 = float(np.interp(0.8, np.maximum.accumulate(pw), ss)) if pw.max() >= 0.8 else None
                row[f"k={k}"] = {"power_by_s": power, "min_detectable_s_power80": None if s80 is None else round(s80, 3),
                                 "d_at_s80": None if s80 is None else round(float(np.sqrt(s80 / (1 - s80) * t)), 3)}
            res_key = f"icc={t:.2f}"
            per_c[res_key] = row
            print(c, res_key, "ach", row["achieved_median_icc"], "p", row["p_one_sided_vs_s0"], "implied", round(row["implied_shared_fraction"]["estimate"], 4),
                  "s80", [row[f"k={k}"]["min_detectable_s_power80"] for k in (1, 2, 3, 5)], flush=True)
        res[f"ASD_{c}"] = per_c
    out["results"] = res
    name = "B43_icc_range_power_quick.json" if args.quick else "B43_icc_range_power.json"
    (ROOT / "results" / name).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", name)


if __name__ == "__main__":
    main()
