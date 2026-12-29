"""课题 B1 补充分析：补充图 S2，全长信度 0.20–0.50 下 80% 检出力的最小可检出共享比例。
读 results/B43_icc_range_power.json，不重跑模拟。横轴为实际中位 ICC，纵轴为最小可检出共享比例 s80，
线 = 亚型数 k（1、2、3、5），实线 ABIDE I、虚线 ABIDE II；竖线为 ABIDE 全长预测 ICC（0.353）。
输出：figs_B1/FS2_icc_range_power.png/.pdf
用法：.venv_B/Scripts/python.exe -I scripts/B43f_plot_icc_range.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
K_COL = {1: "#86b6ef", 2: "#2a78d6", 3: "#1c5cab", 5: "#0d366b"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def main():
    d = json.loads((ROOT / "results/B43_icc_range_power.json").read_text(encoding="utf-8"))
    proj = d["inputs"]["median_full_reliability_projected"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    for coh, ls, lab in (("ASD_abide1", "-", "ABIDE I"), ("ASD_abide2", "--", "ABIDE II")):
        r = d["results"][coh]
        keys = sorted((k for k in r if k.startswith("icc=")), key=lambda k: float(k[4:]))
        x = [r[k]["achieved_median_icc"] for k in keys]
        for kk, col in K_COL.items():
            y = [r[k][f"k={kk}"]["min_detectable_s_power80"] for k in keys]
            ax.plot(x, y, ls, color=col, lw=1.6, marker="o", ms=2.5,
                    label=f"{kk} subtype{'s' if kk > 1 else ''}" if coh == "ASD_abide1" else None)
    ax.axvline(proj, color=MUTED, lw=0.8, ls=":")
    ax.text(proj + 0.005, 0.008, "ABIDE full-length\nICC ≈ 0.35", color=MUTED, fontsize=6.5, va="bottom")
    ax.set_xlabel("Achieved median full-length ICC", color=INK)
    ax.set_ylabel("Smallest shared fraction detected\nwith 80% power", color=INK)
    ax.set_ylim(0, 0.4)
    leg = ax.legend(frameon=False, fontsize=6.5, loc="upper right", title="Solid ABIDE I, dashed ABIDE II", title_fontsize=6.5)
    leg._legend_box.align = "left"
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(ROOT / f"figs_B1/FS2_icc_range_power{ext}", facecolor="white")
    print("saved figs_B1/FS2_icc_range_power")


if __name__ == "__main__":
    main()
