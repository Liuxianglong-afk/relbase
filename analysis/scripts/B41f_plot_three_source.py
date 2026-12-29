"""课题 B1 补充分析：重画图 7（三源模型、固定实际 ICC）与补充图（原参数化的实际 ICC 诊断）。
读 results/B41_sim_three_source.json 与 results/B22_s5_site_pairs.json，不重跑模拟。
F7_R1：(a) 平均两两 Jaccard ~ 实际 ICC，每条线一个共享比例 s（s = 稳定信号中共享部分的比例，ICC 与 s 无关）；
       (b) 在 ABIDE 全长 ICC 处各 s 的模拟值与实测 ASD、TC 跨站点水平线对比。
FS_sim_icc：原参数化下实际 ICC 随 s 下降（解析式线 + 模拟点）。
输出：figs_B1/F7_noise_baseline_R1.png/.pdf；figs_B1/FS_sim_icc_diagnosis.png/.pdf
用法：.venv_B/Scripts/python.exe -I scripts/B41f_plot_three_source.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
S_COL = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
OBS_COL = {"TC": "#2a78d6", "ASD": "#eb6834"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def main():
    d = json.loads((ROOT / "results/B41_sim_three_source.json").read_text(encoding="utf-8"))
    g = d["gaussian_grid_three_source"]
    S = sorted({v["s"] for v in g.values()})
    R = sorted({v["rho"] for v in g.values()})
    r_obs = min(R, key=lambda r: abs(r - d["inputs"]["median_full_reliability"]))
    b22 = json.loads((ROOT / "results/B22_s5_site_pairs.json").read_text(encoding="utf-8"))["results"]
    obs = {grp: {c: b22[c]["between_site_pairs"][grp] for c in ["abide1", "abide2"]} for grp in ["ASD", "TC"]}

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    for s, col in zip(S, S_COL):
        a.plot(R, [g[f"rho={r}|s={s}"]["mean_jaccard"] for r in R], color=col, lw=2, marker="o", ms=3, label=f"s = {s:g}")
    a.axvline(r_obs, color=MUTED, lw=0.8, ls="--")
    a.text(r_obs + 0.015, a.get_ylim()[1] * 0.97, f"ABIDE\nfull-length\nICC ≈ {r_obs:.2f}", fontsize=6.5, color=MUTED, va="top")
    a.set_xlabel("Achieved within-group ICC"); a.set_ylabel("Mean pairwise Jaccard of extremes")
    a.set_title("a  Simulated overlap at fixed reliability", loc="left", fontsize=9)
    a.legend(title="Shared fraction of\nstable signal", title_fontsize=6.5, frameon=False, fontsize=6.5, loc="upper left")
    x = list(range(len(S)))
    vals = [g[f"rho={r_obs}|s={s}"]["mean_jaccard"] for s in S]
    sds = [g[f"rho={r_obs}|s={s}"]["sd_over_seeds"] for s in S]
    b.bar(x, vals, yerr=sds, color=S_COL, width=0.62, error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2))
    for i, v in zip(x, vals):
        b.text(i, v + max(vals) * 0.02, f"{v:.3f}", ha="center", fontsize=6.2, color=INK)
    for grp in ["ASD", "TC"]:
        for c, lab, ls in [("abide1", "I", "-"), ("abide2", "II", (0, (4, 2)))]:
            b.axhline(obs[grp][c], color=OBS_COL[grp], lw=1.4, ls=ls, label=f"{grp}, ABIDE {lab}: {obs[grp][c]:.3f}")
    b.legend(title="Observed, between-site pairs", title_fontsize=6.3, frameon=False, fontsize=6.3, loc="upper left")
    b.grid(axis="x", visible=False); b.set_axisbelow(True)
    b.set_xticks(x); b.set_xticklabels([f"{s:g}" for s in S])
    b.set_xlabel("Shared fraction s"); b.set_ylabel("Mean pairwise Jaccard")
    b.set_title(f"b  At ICC ≈ {r_obs:.2f}", loc="left", fontsize=9)
    b.set_ylim(0, max(vals) * 1.3)
    # 局部放大：s = 0–0.25 的模拟值与四条观察线（主图中几乎重叠）
    k = 3
    ins = b.inset_axes([0.20, 0.27, 0.37, 0.33])
    ins.bar(range(k), vals[:k], yerr=sds[:k], color=S_COL[:k], width=0.62, error_kw=dict(ecolor=MUTED, lw=0.6, capsize=1.5))
    for grp in ["ASD", "TC"]:
        for c, ls in [("abide1", "-"), ("abide2", (0, (4, 2)))]:
            ins.axhline(obs[grp][c], color=OBS_COL[grp], lw=1.1, ls=ls)
    ins.set_ylim(0.010, 0.030)
    ins.set_xticks(range(k)); ins.set_xticklabels([f"{s:g}" for s in S[:k]], fontsize=5.5)
    ins.tick_params(axis="y", labelsize=5.5, length=2); ins.tick_params(axis="x", length=2)
    ins.set_title("s = 0–0.25, enlarged", fontsize=5.8, loc="left", pad=2)
    ins.grid(axis="x", visible=False); ins.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "figs_B1/F7_noise_baseline_R1.png", dpi=300); fig.savefig(ROOT / "figs_B1/F7_noise_baseline_R1.pdf")
    plt.close(fig)

    dg = d["diagnosis_original_parameterization"]
    rs = sorted({v["nominal_r"] for v in dg.values()})
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    cols = ["#86b6ef", "#eb6834", "#2a78d6", "#0d366b"]
    for r, col in zip(rs, cols):
        pts = sorted((v["s"], v["achieved_icc_analytic"], v["achieved_icc_simulated"]) for v in dg.values() if v["nominal_r"] == r)
        ss = [p[0] for p in pts]
        ax.plot(ss, [p[1] for p in pts], color=col, lw=1.6, label=f"nominal r = {r:g}")
        ax.plot(ss, [p[2] for p in pts], "o", color=col, ms=3.5)
    ax.set_xlabel("Shared fraction s (two-component parameterization)"); ax.set_ylabel("Achieved within-group ICC")
    ax.set_title("Two-component model: ICC falls as s rises", loc="left", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.69), labelspacing=0.25); ax.set_ylim(-0.02, 0.95)
    fig.tight_layout()
    fig.savefig(ROOT / "figs_B1/FS_sim_icc_diagnosis.png", dpi=300); fig.savefig(ROOT / "figs_B1/FS_sim_icc_diagnosis.pdf")
    print("saved F7_noise_baseline_R1, FS_sim_icc_diagnosis")


if __name__ == "__main__":
    main()
