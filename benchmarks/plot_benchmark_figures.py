"""Generate publication-quality diagnostic & ablation figures from HCDSIM benchmark results."""

import argparse
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

def plot_fig1_heatmaps(bench_dir: Path, outdir: Path):
    """Side-by-side Haplotype 1 & Haplotype 2 CN heatmaps: GT vs V0 vs CNASeek-v2 on 0.02x 100kb."""
    flag = bench_dir / "flagship_0.02x_100kb"
    gt_h1 = pd.read_csv(flag / "gt" / "haplotype_1.csv")
    gt_h2 = pd.read_csv(flag / "gt" / "haplotype_2.csv")
    v0_h1 = pd.read_csv(flag / "CNASeek_V0" / "haplotype_1.csv")
    v0_h2 = pd.read_csv(flag / "CNASeek_V0" / "haplotype_2.csv")
    v2_h1 = pd.read_csv(flag / "CNASeek_v2" / "haplotype_1.csv")
    v2_h2 = pd.read_csv(flag / "CNASeek_v2" / "haplotype_2.csv")
    gt_cl = pd.read_csv(flag / "gt" / "clusters.csv")

    # Order cells by GT clone for clean visual comparison
    gt_cl_sorted = gt_cl.sort_values(["clone_id", "cell_id"])
    cells = gt_cl_sorted["cell_id"].tolist()

    chroms = gt_h1["region"].str.split(":", n=1).str[0].to_numpy()
    chr_bounds = []
    chr_labels = []
    for ch in pd.unique(chroms):
        idxs = np.where(chroms == ch)[0]
        chr_bounds.append(idxs[0])
        chr_labels.append((0.5 * (idxs[0] + idxs[-1]), ch.replace("chr", "")))

    # Downsample bins by 4x only for crisp raster rendering (~1850 columns)
    step = 4
    mats = [
        ("Ground Truth — Haplotype 1", gt_h1[cells].to_numpy(int)[::step].T),
        ("Ground Truth — Haplotype 2", gt_h2[cells].to_numpy(int)[::step].T),
        ("Original CNASeek (V0) — Haplotype 1", v0_h1[cells].to_numpy(int)[::step].T),
        ("Original CNASeek (V0) — Haplotype 2", v0_h2[cells].to_numpy(int)[::step].T),
        ("CNASeek-v2 (Full) — Haplotype 1", v2_h1[cells].to_numpy(int)[::step].T),
        ("CNASeek-v2 (Full) — Haplotype 2", v2_h2[cells].to_numpy(int)[::step].T),
    ]

    colors = ["#1f4e78", "#d9eaf7", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 12.5], cmap.N)

    fig, axes = plt.subplots(3, 2, figsize=(15, 9.5), sharex=True, sharey=True, constrained_layout=True)
    for idx, (title, mat) in enumerate(mats):
        ax = axes[idx // 2, idx % 2]
        im = ax.imshow(np.clip(mat, 0, 7), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for b in chr_bounds[1:]:
            ax.axvline(b / step, color="#333333", lw=0.6, alpha=0.7)
        if idx % 2 == 0:
            ax.set_ylabel("180 Single Cells\n(sorted by 10 GT clones)", fontsize=9.5)
        if idx // 2 == 2:
            ax.set_xticks([pos / step for pos, _ in chr_labels])
            ax.set_xticklabels([f"chr{lbl}" for _, lbl in chr_labels], fontsize=8.5)
            ax.set_xlabel("Genomic Position (100 kb resolution, 0.02x coverage)", fontsize=9.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.65, pad=0.015, ticks=[0, 1, 2, 3, 4, 5, 6, 7])
    cbar.ax.set_yticklabels(["0", "1 (Neutral)", "2", "3", "4", "5", "6", ">=7"])
    cbar.set_label("Haplotype Copy Number", fontsize=10)
    fig.suptitle("HCDSIM Complex Evolution Benchmark (10 Clones, WGD + Mirrored + 50% Private CNAs, 0.02x, 100 kb)", fontsize=13, fontweight="bold")

    out_fp = outdir / "fig1_hccna_heatmaps.png"
    fig.savefig(out_fp, dpi=180)
    plt.close(fig)
    return out_fp


def plot_fig2_ablation_progression(summary_df: pd.DataFrame, outdir: Path):
    """Stepwise ablation progression (V0 -> +M1 -> +M1+M2 -> +M1+M2+M3 -> Full_v2) across 3 seeds at 0.02x."""
    sub = summary_df[
        summary_df["suite"].isin(["coverage_sweep", "multi_seed"])
        & (summary_df["coverage"].round(3) == 0.02)
        & (summary_df["bin_size"] == 100_000)
        & (summary_df["clone_no"] == 10)
        & (summary_df["tree_mode"] == "evolved_dominance")
    ].copy()

    order = ["V0", "+M1", "+M1+M2", "+M1+M2+M3", "Full_v2"]
    labels = ["V0\n(Original)", "+M1\n(Het-Phase\n& K>=1 Cluster)", "+M1+M2\n(Multi-Ch PELT\n& Private Scan)", "+M1+M2+M3\n(Joint Ploidy\n& WGD Scale)", "Full v2\n(+M4 Evidence\n11-Class Filter)"]

    metrics = [
        ("hcCNA_ACC", "Phased hcCNA Exact Accuracy", "#2b5c8f"),
        ("Clone_ARI", "Clone Recovery (ARI)", "#2ca02c"),
        ("Mirrored_F1", "Mirrored-Subclonal-CNA F1", "#d95f02"),
        ("Macro_11Class_F1", "11-Class Complex hcCNA Macro-F1", "#7570b3"),
        ("Phasing_Switch_Err", "Global Phasing Switch Error (Lower=Better)", "#cb181d"),
        ("hcCNA_RMSE", "Phased CN Value RMSE (Lower=Better)", "#636363"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)
    x = np.arange(len(order))

    for idx, (col, title, color) in enumerate(metrics):
        ax = axes[idx // 3, idx % 3]
        means, stds = [], []
        for p in order:
            vals = sub[sub["Preset"] == p][col].dropna().to_numpy(float)
            means.append(np.mean(vals) if len(vals) else 0.0)
            stds.append(np.std(vals) if len(vals) > 1 else 0.0)

        bars = ax.bar(x, means, yerr=stds, capsize=4, color=color, alpha=0.86, width=0.62, edgecolor="#222222", lw=0.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bx, mv, sv in zip(bars, means, stds):
            y_txt = mv + sv + (max(m + s for m, s in zip(means, stds)) * 0.025 + 0.006)
            ax.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ymax = max((m + s for m, s in zip(means, stds)), default=1.0)
        ax.set_ylim(0, ymax * 1.18 + 0.04)

    fig.suptitle("Stepwise Module Ablation on HCDSIM Complex Benchmark (0.02x Coverage, 100 kb, Mean ± SD across 3 Evolutionary Histories)", fontsize=12.5, fontweight="bold")
    out_fp = outdir / "fig2_ablation_progression.png"
    fig.savefig(out_fp, dpi=180)
    plt.close(fig)
    return out_fp


def plot_fig3_coverage_and_trees(summary_df: pd.DataFrame, outdir: Path):
    """Coverage sweep (0.01x-0.20x) + Clonal tree/proportion robustness (hcCNA-bench-tree)."""
    cov_df = summary_df[summary_df["suite"] == "coverage_sweep"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    palette = {
        "V0": ("#d62728", "o--", "CNASeek V0 (Original)"),
        "+M1": ("#ff7f0e", "s-.", "+M1 (Phasing+Cluster)"),
        "+M1+M2": ("#2ca02c", "^-.", "+M1+M2 (+PELT Seg)"),
        "Full_v2": ("#1f77b4", "D-", "CNASeek-v2 (Full)"),
    }

    # Panel A: hcCNA ACC across coverage
    ax = axes[0]
    for p, (col, style, lbl) in palette.items():
        d = cov_df[cov_df["Preset"] == p].sort_values("coverage")
        ax.plot(d["coverage"], d["hcCNA_ACC"], style, color=col, lw=2.0, markersize=6, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.10, 0.20])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Single-Cell Sequencing Coverage (x)")
    ax.set_ylabel("Exact Phased hcCNA Accuracy")
    ax.set_title("A. Phased hcCNA Accuracy vs. Coverage (100 kb)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel B: 11-Class Macro F1 across coverage
    ax = axes[1]
    for p, (col, style, lbl) in palette.items():
        d = cov_df[cov_df["Preset"] == p].sort_values("coverage")
        ax.plot(d["coverage"], d["Macro_11Class_F1"], style, color=col, lw=2.0, markersize=6, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.10, 0.20])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Single-Cell Sequencing Coverage (x)")
    ax.set_ylabel("11-Class Complex hcCNA Macro-F1")
    ax.set_title("B. 11-Class Event Macro-F1 vs. Coverage (100 kb)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Clonal architecture & proportion sweep (6 settings)
    ax = axes[2]
    tree_rows = pd.concat(
        [
            summary_df[(summary_df["suite"] == "coverage_sweep") & (summary_df["tag"] == "cov_0.02x") & (summary_df["Preset"].isin(["V0", "Full_v2"]))],
            summary_df[summary_df["suite"] == "tree_sweep"],
        ],
        ignore_index=True,
    )
    settings = [
        (6, "uniform", "6-Clone\nUniform"),
        (6, "ancestral_dominance", "6-Clone\nAncestral"),
        (6, "evolved_dominance", "6-Clone\nEvolved"),
        (10, "uniform", "10-Clone\nUniform"),
        (10, "ancestral_dominance", "10-Clone\nAncestral"),
        (10, "evolved_dominance", "10-Clone\nEvolved"),
    ]
    x = np.arange(len(settings))
    v0_vals, v2_vals = [], []
    for cno, tmode, _ in settings:
        r0 = tree_rows[(tree_rows["clone_no"] == cno) & (tree_rows["tree_mode"] == tmode) & (tree_rows["Preset"] == "V0")]
        r2 = tree_rows[(tree_rows["clone_no"] == cno) & (tree_rows["tree_mode"] == tmode) & (tree_rows["Preset"] == "Full_v2")]
        v0_vals.append(float(r0["Macro_11Class_F1"].iloc[0]) if not r0.empty else 0.0)
        v2_vals.append(float(r2["Macro_11Class_F1"].iloc[0]) if not r2.empty else 0.0)

    w = 0.36
    ax.bar(x - w / 2, v0_vals, width=w, color="#d62728", alpha=0.82, label="CNASeek V0")
    ax.bar(x + w / 2, v2_vals, width=w, color="#1f77b4", alpha=0.88, label="CNASeek-v2 (Full)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in settings], fontsize=8)
    ax.set_ylabel("11-Class Complex hcCNA Macro-F1")
    ax.set_title("C. Robustness Across Tree Topologies & Clone Ratios (0.02x)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)

    out_fp = outdir / "fig3_coverage_and_tree_robustness.png"
    fig.savefig(out_fp, dpi=180)
    plt.close(fig)
    return out_fp


def plot_fig4_per_event_11class(events_df: pd.DataFrame, outdir: Path):
    """Per-category F1 comparison across all 11 complex hcCNA labels at 0.02x, 100 kb."""
    sub = events_df[
        events_df["suite"].isin(["coverage_sweep", "multi_seed"])
        & (events_df["coverage"].round(3) == 0.02)
        & (events_df["bin_size"] == 100_000)
        & (events_df["clone_no"] == 10)
        & (events_df["tree_mode"] == "evolved_dominance")
        & (events_df["Preset"].isin(["V0", "Full_v2"]))
        & (events_df["GT_Bins"] > 0)
    ].copy()

    grp = sub.groupby(["Event_Type", "Preset"])[["F1", "HCBench_GT_ACC"]].mean().reset_index()
    ev_order = [
        et for et in [
            "DEL", "CNL_LOH", "CNN_LOH", "CNG_LOH", "DUP",
            "ARM-DEL", "ARM-DUP", "WCL", "WCD", "WGD", "Mirrored-subclonal-CNA"
        ]
        if et in set(grp["Event_Type"])
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
    x = np.arange(len(ev_order))
    w = 0.37

    for idx, (metric_col, ylabel, title) in enumerate([
        ("F1", "Whole-Genome Event F1 (Penalizes False Positives)", "A. Whole-Genome 11-Class Event F1 (0.02x, 100 kb)"),
        ("HCBench_GT_ACC", "HCBench GT-Region Exact Phased CN Accuracy", "B. HCBench GT-Region Recovery Accuracy (0.02x, 100 kb)"),
    ]):
        ax = axes[idx]
        v0_v = [float(grp[(grp["Event_Type"] == e) & (grp["Preset"] == "V0")][metric_col].mean()) for e in ev_order]
        v2_v = [float(grp[(grp["Event_Type"] == e) & (grp["Preset"] == "Full_v2")][metric_col].mean()) for e in ev_order]
        v0_v = [0.0 if np.isnan(v) else v for v in v0_v]
        v2_v = [0.0 if np.isnan(v) else v for v in v2_v]

        ax.bar(x - w / 2, v0_v, width=w, color="#e06666", edgecolor="#222", lw=0.6, label="CNASeek V0 (Original)")
        ax.bar(x + w / 2, v2_v, width=w, color="#2b6cb0", edgecolor="#222", lw=0.6, label="CNASeek-v2 (Full)")
        ax.set_xticks(x)
        ax.set_xticklabels([e.replace("Mirrored-subclonal-CNA", "Mirrored\nCNA") for e in ev_order], rotation=28, ha="right", fontsize=8.8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=9)

    out_fp = outdir / "fig4_11class_event_breakdown.png"
    fig.savefig(out_fp, dpi=180)
    plt.close(fig)
    return out_fp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, help="Also copy the figures to this directory")
    args = parser.parse_args(argv)

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    summary_df = pd.read_csv(args.bench_dir / "ablation_summary.csv")
    events_df = pd.read_csv(args.bench_dir / "ablation_11class_events.csv")
    args.outdir.mkdir(parents=True, exist_ok=True)

    figures = (
        plot_fig1_heatmaps(args.bench_dir, args.outdir),
        plot_fig2_ablation_progression(summary_df, args.outdir),
        plot_fig3_coverage_and_trees(summary_df, args.outdir),
        plot_fig4_per_event_11class(events_df, args.outdir),
    )
    if args.stage_dir is not None and args.stage_dir.resolve() != args.outdir.resolve():
        args.stage_dir.mkdir(parents=True, exist_ok=True)
        for figure in figures:
            shutil.copy2(figure, args.stage_dir / figure.name)
    print(f"Generated {len(figures)} benchmark figures in {args.outdir}")


if __name__ == "__main__":
    main()
