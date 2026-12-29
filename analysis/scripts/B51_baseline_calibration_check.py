"""课题 B1：经验基线（s = 0）的校准核查。
比较各阈值、队列、组别下观察到的跨站点 Jaccard 重叠与经验边际模型基线均值（表 S5 的同一来源），
统计观察值低于基线的比较数与比值范围，用于判断基线是否偏保守。
输入：results/B25_reviewer_analyses.json、results/B26_relbase_empirical_marginal.json
输出：results/B51_baseline_calibration_check.json
用法：.venv_B/Scripts/python.exe -I scripts/B51_baseline_calibration_check.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def main():
    b25 = json.loads((R / "B25_reviewer_analyses.json").read_text(encoding="utf-8"))
    b26 = json.loads((R / "B26_relbase_empirical_marginal.json").read_text(encoding="utf-8"))
    rows = []
    for thr, row in b25["bc_chance_and_threshold"].items():
        for k, v in row.items():
            if k == "baseline_s0_s1":
                continue
            e = b26["threshold_sensitivity"][thr][k]
            obs, base = v["jaccard_between_site"], e["null_mean"]
            rows.append({"threshold": thr, "group": k, "observed": obs, "baseline_s0": base,
                         "ratio": obs / base, "p_vs_empirical": e["p_one_sided_vs_s0"]})
    below = [r for r in rows if r["observed"] < r["baseline_s0"]]
    main_thr = [r for r in rows if r["threshold"] == "thr=2.0"]
    out = {
        "n_comparisons": len(rows),
        "n_below_baseline": len(below),
        "ratio_range_all": [min(r["ratio"] for r in rows), max(r["ratio"] for r in rows)],
        "ratio_range_thr2": [min(r["ratio"] for r in main_thr), max(r["ratio"] for r in main_thr)],
        "rows": rows,
    }
    (R / "B51_baseline_calibration_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(below)}/{len(rows)} below baseline; ratio all {out['ratio_range_all'][0]:.3f}–{out['ratio_range_all'][1]:.3f}; "
          f"|z|>2 {out['ratio_range_thr2'][0]:.3f}–{out['ratio_range_thr2'][1]:.3f}")


if __name__ == "__main__":
    main()
