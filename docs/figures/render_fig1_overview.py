"""Render CHISEL Fig. 1-style publication overview schematic for CNASeek-v2 (EN & ZH).

Outputs high-resolution PNG (300 DPI), SVG, and PDF vector figures.
Usage:
    python render_fig1_overview.py --lang en
    python render_fig1_overview.py --lang zh
    python render_fig1_overview.py --lang both
"""

import argparse
from pathlib import Path
import shutil
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle

# Harmonious Nature-inspired color palette
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_LIGHT_BG = "#F8FAFC"
C_BORDER = "#CBD5E1"
C_CORAL = "#E15759"
C_ORANGE = "#F28E2B"
C_TEAL = "#2A9D8F"
C_BLUE = "#3B82F6"
C_NAVY = "#1E3A8A"
C_PURPLE = "#8B5CF6"
C_MAGENTA = "#D946EF"
C_GOLD = "#EAB308"
C_GREEN = "#10B981"
C_NORM = "#94A3B8"

TEXTS = {
    "en": {
        "a_title": "Upstream RDR & PS-aware phased BAF",
        "a_sub": "100 kb / 5 Mb bins \u00b7 50 kb phase-set blocks \u00b7 adaptive SNP windows",
        "rc_title": "Raw read counts",
        "rc_ylabel": "Single cells",
        "rc_yticks": ["Norm", "WGD", "C1", "C2/C3"],
        "desert": "SNP desert",
        "ps_caption": "PS-split blocks \u2192 100 kb bin (adaptive desert merge)",
        "ref_modes": "Ref: matched normal BAM | diploid cells | cohort-rel.",
        "rdr_title": "Read Depth Ratio (RDR)",
        "baf_title": "Oriented B-Allele Freq. (BAF)",
        "b_title": "Heterogeneity-aware phasing & cluster-first loop (M1)",
        "b_sub": "Mirrored-safe local phasing \u2192 Wiener-SVD clones \u2192 clone-pooled Viterbi",
        "b1_title": "1. Signed cross-cell dot product (preserves 50:50 mirrored clones)",
        "flip": "flip",
        "ref_anchor": "+ ref anchor",
        "clone_a": "Clone A (2|1)",
        "clone_b": "Clone B (1|2)",
        "b2_title": "2. Cluster-first (K \u2265 1)",
        "b2_clusters": ["Normal", "WGD", "Clone 1", "Clone 2", "Clone 3"],
        "b3_title": "3. Clone-pooled Viterbi",
        "dip_gap": "diploid\ngap",
        "unphased": "Unphased",
        "viterbi": "Viterbi",
        "chr_pos": "Chr pos",
        "clone_baf": "Clone BAF",
        "recluster": "re-cluster on phased dosages",
        "c_title": "Multi-channel segmentation & joint ploidy (M2 + M3)",
        "c_sub": "WGA-calibrated PELT + focal rescue \u2192 joint RDR/BAF integer lattice",
        "private_cna_s": "private\nCNA",
        "flat_cnnloh": "Flat-RDR CNN-LOH\n(BAF-driven break)",
        "del_lbl": "DEL\n0|0",
        "dup_lbl": "DUP (2|1)",
        "pelt_x": "PELT segments (100 kb)",
        "tot_cn_x": "Total CN (P \u00b7 RDR)",
        "p2_lbl": "P \u2248 2 (2n)",
        "p2_sub": "odd-CN mismatch",
        "p4_lbl": "P \u2248 4 (WGD)",
        "p4_sub": "RDR+BAF+Tree\njoint optimum",
        "d_title": "Haplotype-specific copy numbers (hcCNA) & single-cell resolution",
        "d_sub": "Unordered {a,b} resolved into phased (a|b) states, capturing mirrored subclones & cell-private focal CNAs",
        "unord_ac": "Unordered\nacCNA {a,b}",
        "d_arrow": "Phased haplotype assignment + M2b private scan",
        "d_priv": "Cell-private\nCNA (M2b)",
        "d_mir": "Mirrored\n(2|1) \u2194 (1|2)",
        "d_clones": ["Norm", "WGD", "C1", "C2", "C3"],
        "e_title": "Signature feature: clonal phylogeny & 11-class complex hcCNA labeling (M4)",
        "e_sub": "Dual-track HCBench-aligned event taxonomy with statistical SNP / phase / ploidy evidence QC",
        "tree_title": "Clonal CNA phylogeny",
        "tr_norm": "Diploid\nNormal",
        "tr_wgd": "WGD\n(2|2)",
        "tr_c": ["Clone 1", "Clone 2", "Clone 3"],
        "tr_mir": "Mirrored\n(1|2) vs (2|1)",
        "tax_title": "11-Class Complex hcCNA Taxonomy",
        "g_loss": "Loss & LOH (4)",
        "g_gain": "Copy Gain (1)",
        "dup_sub": "a+b > P, min \u2265 1 (focal / sub-arm gain)",
        "g_broad": "Broad Chromosomal & Ploidy (5)",
        "arm_sub": "\u226580% arm",
        "chr_sub": "\u226580% chr",
        "gen_sub": "\u226580% gen",
        "g_mir": "Subclonal Haplotype Mirroring (1)",
        "mir_sub": "(a|b) \u2194 (b|a) across clones (log-BF \u2265 6)",
        "qc_title": "Dual-Track Event Output & Evidence QC:",
        "qc_t1": "Track 1 \u00b7 Raw hcCNA (100% HCBench-compatible)",
        "qc_vs": "vs",
        "qc_fail": "LOW_SNP / NON_WGD / UNMAPPABLE",
    },
    "zh": {
        "a_title": "上游深度比 (RDR) 与相位感知 BAF 提取",
        "a_sub": "100 kb / 5 Mb 多尺度分箱 \u00b7 50 kb 相位集 (PS) 单倍型块 \u00b7 SNP 荒漠自适应合并",
        "rc_title": "单细胞原始读段计数",
        "rc_ylabel": "单细胞",
        "rc_yticks": ["正常", "WGD", "克隆1", "克隆2/3"],
        "desert": "SNP 荒漠",
        "ps_caption": "PS 切分块 \u2192 100 kb 区间（荒漠自适应合并）",
        "ref_modes": "参考基线：配对正常 BAM | 二倍体细胞 | 队列均值",
        "rdr_title": "相对深度比 (RDR)",
        "baf_title": "定向等位基因频率 (BAF)",
        "b_title": "异质性感知定相与先聚类闭环 (M1)",
        "b_sub": "保真镜像局部定相 \u2192 Wiener-SVD 克隆聚类 \u2192 克隆池化 Viterbi 全局定相",
        "b1_title": "1. 跨细胞带符号内积定相（避免 50:50 镜像亚克隆相互抵消）",
        "flip": "翻转",
        "ref_anchor": "+ 参考锚定",
        "clone_a": "克隆 A (2|1)",
        "clone_b": "克隆 B (1|2)",
        "b2_title": "2. 先聚类 (支持 K \u2265 1)",
        "b2_clusters": ["正常", "WGD", "克隆1", "克隆2", "克隆3"],
        "b3_title": "3. 克隆池化 Viterbi",
        "dip_gap": "二倍体\n间隙",
        "unphased": "定相前",
        "viterbi": "Viterbi",
        "chr_pos": "染色体位置",
        "clone_baf": "克隆 BAF",
        "recluster": "基于定相剂量回流重聚类",
        "c_title": "多通道联合分割与倍性格点求解 (M2 + M3)",
        "c_sub": "WGA 慢波校准 PELT + 局灶补救 \u2192 观测空间 RDR/BAF + 进化树联合定倍",
        "private_cna_s": "私有\nCNA",
        "flat_cnnloh": "平坦 RDR 的 CNN-LOH\n（BAF 通道驱动断点）",
        "del_lbl": "纯合缺失\n0|0",
        "dup_lbl": "扩增 DUP (2|1)",
        "pelt_x": "多通道 PELT 分割片段 (100 kb)",
        "tot_cn_x": "总拷贝数 (P \u00b7 RDR)",
        "p2_lbl": "P \u2248 2 (二倍体)",
        "p2_sub": "奇数拷贝失配",
        "p4_lbl": "P \u2248 4 (WGD)",
        "p4_sub": "RDR+BAF+进化树\n联合最优",
        "d_title": "单倍型特异性拷贝数 (hcCNA) 与单细胞分辨率图谱",
        "d_sub": "将无序 {a,b} 解析为有序单倍型 (a|b)，同时刻画镜像亚克隆与单细胞私有局灶事件",
        "unord_ac": "无序 acCNA\n{a,b}",
        "d_arrow": "全局单倍型定相分配 + M2b 单细胞私有残差扫描",
        "d_priv": "单细胞私有\nCNA (M2b)",
        "d_mir": "镜像亚克隆\n(2|1) vs (1|2)",
        "d_clones": ["正常", "WGD", "克隆1", "克隆2", "克隆3"],
        "e_title": "核心特色：克隆进化树与 11 类复杂 hcCNA 显式标签体系 (M4)",
        "e_sub": "100% 对齐 HCBench 的 11 类复杂变异分类，叠加 SNP / 定相 / 倍性双轨证据质控",
        "tree_title": "克隆 CNA 系统发育树",
        "tr_norm": "二倍体\n正常细胞",
        "tr_wgd": "WGD\n(2|2)",
        "tr_c": ["克隆 1", "克隆 2", "克隆 3"],
        "tr_mir": "镜像变异\n(1|2) vs (2|1)",
        "tax_title": "11 类复杂 hcCNA 分类标签体系",
        "g_loss": "缺失与杂合性丢失 (4类)",
        "g_gain": "拷贝数增益 (1类)",
        "dup_sub": "a+b > P 且 min \u2265 1（局灶 / 亚臂增益）",
        "g_broad": "臂级 / 整条染色体与全基因组倍增 (5类)",
        "arm_sub": "\u226580% 臂长",
        "chr_sub": "\u226580% 染色体",
        "gen_sub": "\u226580% 基因组",
        "g_mir": "亚克隆单倍型镜像变异 (1类)",
        "mir_sub": "跨克隆互补态 (a|b) vs (b|a)（log-BF \u2265 6）",
        "qc_title": "双轨事件输出与统计学证据质控 (Evidence QC)：",
        "qc_t1": "轨 1 \u00b7 原始 hcCNA 标签（全量对齐 HCBench 评测）",
        "qc_vs": "对比",
        "qc_fail": "低SNP / 非WGD / 不可比对过滤",
    },
}


def _configure_fonts(lang: str):
    fonts = (
        ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
        if lang == "zh"
        else ["Arial", "DejaVu Sans", "Helvetica"]
    )
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "axes.unicode_minus": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def _clean_ax(ax, hide_all=False):
    if hide_all:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.2, width=0.65, length=2.5, pad=2)


def _add_panel_header(fig, x, y, letter, title, subtitle=None):
    fig.text(x, y, letter, fontsize=15.5, fontweight="bold", color="#0F172A",
             va="top", ha="left")
    fig.text(x + 0.017, y - 0.002, title, fontsize=10.3, fontweight="bold",
             color="#0F172A", va="top", ha="left")
    if subtitle:
        fig.text(x + 0.017, y - 0.023, subtitle, fontsize=7.8, color=C_MUTED,
                 va="top", ha="left")


def _draw_flow_arrow(fig, p0, p1, color="#475569", lw=1.55, rad=0.0):
    arr = FancyArrowPatch(
        p0, p1, transform=fig.transFigure,
        arrowstyle="-|>,head_length=5.8,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=20
    )
    fig.patches.append(arr)


def _draw_status_badge(ax, cx, cy, r, kind="check"):
    if kind == "check":
        bg, fg = "#10B981", "white"
        ax.add_patch(Circle((cx, cy), r, fc=bg, ec="none", zorder=6))
        ax.plot([cx - 0.45 * r, cx - 0.10 * r, cx + 0.48 * r],
                [cy - 0.02 * r, cy - 0.38 * r, cy + 0.36 * r],
                color=fg, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=7)
    else:
        bg, fg = "#EF4444", "white"
        ax.add_patch(Circle((cx, cy), r, fc=bg, ec="none", zorder=6))
        d = 0.38 * r
        ax.plot([cx - d, cx + d], [cy - d, cy + d], color=fg, lw=1.4, solid_capstyle="round", zorder=7)
        ax.plot([cx - d, cx + d], [cy + d, cy - d], color=fg, lw=1.4, solid_capstyle="round", zorder=7)


def build_figure(out_dir: Path, lang: str = "en", extra_png_copies=()):
    _configure_fonts(lang)
    T = TEXTS[lang]
    rng = np.random.default_rng(2026)
    fig = plt.figure(figsize=(18.6, 10.7), dpi=300, facecolor="white")

    # =========================================================================
    # PANEL A
    # =========================================================================
    _add_panel_header(fig, 0.015, 0.985, "a", T["a_title"], T["a_sub"])

    ax_rc = fig.add_axes([0.050, 0.722, 0.104, 0.196])
    n_cells_a, n_bins_a = 45, 90
    rc_mat = rng.normal(1.0, 0.14, size=(n_cells_a, n_bins_a))
    rc_mat[10:20, :] *= 1.85
    rc_mat[20:33, 30:55] *= 1.48
    rc_mat[20:33, 62:72] *= 0.08
    rc_mat[33:45, 5:28] *= 0.55
    rc_mat[33:45, 60:90] *= 1.42
    wave = 0.08 * np.sin(np.linspace(0, 7 * np.pi, n_bins_a))
    rc_mat = np.clip(rc_mat + wave[None, :], 0.02, 2.4)

    cmap_rc = LinearSegmentedColormap.from_list("rc", ["#F8FAFC", "#CBD5E1", "#64748B", "#1E293B"])
    ax_rc.imshow(rc_mat, aspect="auto", cmap=cmap_rc, vmin=0.0, vmax=2.3, interpolation="nearest")
    for xsep in (30, 60):
        ax_rc.axvline(xsep - 0.5, color="white", lw=1.0)
    ax_rc.add_patch(Rectangle((40, 0), 4, n_cells_a - 1, fill=False, ec=C_CORAL, lw=1.25))
    ax_rc.set_xticks([15, 45, 75])
    ax_rc.set_xticklabels(["Chr1", "Chr8", "Chr17"], fontsize=7.0)
    ax_rc.set_yticks([5, 15, 27, 39])
    ax_rc.set_yticklabels(T["rc_yticks"], fontsize=6.5)
    ax_rc.set_ylabel(T["rc_ylabel"], fontsize=7.8, labelpad=2)
    ax_rc.set_title(T["rc_title"], fontsize=8.2, fontweight="bold", pad=4)
    _clean_ax(ax_rc)
    for side in ("top", "right"):
        ax_rc.spines[side].set_visible(True)
        ax_rc.spines[side].set_color(C_BORDER)

    ax_zoom = fig.add_axes([0.024, 0.568, 0.154, 0.114])
    _clean_ax(ax_zoom, hide_all=True)
    ax_zoom.set_xlim(-0.2, 10.2)
    ax_zoom.set_ylim(-0.15, 4.75)
    ax_zoom.add_patch(FancyBboxPatch((0.15, 2.58), 3.05, 1.12, boxstyle="round,pad=0.08",
                                     fc="#EFF6FF", ec=C_BLUE, lw=0.9))
    ax_zoom.add_patch(FancyBboxPatch((3.55, 2.58), 3.05, 1.12, boxstyle="round,pad=0.08",
                                     fc="#F0FDF4", ec=C_TEAL, lw=0.9))
    ax_zoom.add_patch(FancyBboxPatch((6.95, 2.58), 2.90, 1.12, boxstyle="round,pad=0.08",
                                     fc="#F8FAFC", ec="#94A3B8", lw=0.85, ls="--"))
    ax_zoom.text(1.68, 4.10, "50 kb (PS1)", fontsize=6.8, ha="center", color=C_NAVY, fontweight="bold")
    ax_zoom.text(5.08, 4.10, "50 kb (PS2)", fontsize=6.8, ha="center", color="#0F766E", fontweight="bold")
    ax_zoom.text(8.40, 4.10, T["desert"], fontsize=6.6, ha="center", color=C_MUTED)
    for sx, h1, h2 in [(0.62, 0.65, 0.30), (1.32, 0.72, 0.24), (2.05, 0.62, 0.34), (2.72, 0.74, 0.22),
                       (4.02, 0.28, 0.70), (4.72, 0.22, 0.74), (5.45, 0.30, 0.68), (6.12, 0.24, 0.72)]:
        ax_zoom.plot([sx, sx], [2.72, 2.72 + h1 * 0.85], color=C_MAGENTA, lw=2.1, solid_capstyle="butt")
        ax_zoom.plot([sx + 0.16, sx + 0.16], [2.72, 2.72 + h2 * 0.85], color=C_TEAL, lw=2.1, solid_capstyle="butt")
    ax_zoom.plot([0.15, 0.15, 9.85, 9.85], [2.28, 1.98, 1.98, 2.28], color=C_SLATE, lw=0.9)
    ax_zoom.text(5.0, 1.52, T["ps_caption"], fontsize=6.3, ha="center", color=C_SLATE)
    ax_zoom.add_patch(FancyBboxPatch((0.15, 0.10), 9.70, 0.96, boxstyle="round,pad=0.06",
                                     fc="#FFF7ED", ec="#FDBA74", lw=0.85))
    ax_zoom.text(5.0, 0.58, T["ref_modes"], fontsize=6.2, ha="center", va="center",
                 color="#9A3412", fontweight="bold")

    fig.lines.append(mpl.lines.Line2D([0.094, 0.028], [0.722, 0.682], transform=fig.transFigure,
                                      color=C_CORAL, lw=0.85, ls=":", alpha=0.85))
    fig.lines.append(mpl.lines.Line2D([0.099, 0.174], [0.722, 0.682], transform=fig.transFigure,
                                      color=C_CORAL, lw=0.85, ls=":", alpha=0.85))

    ax_rdr = fig.add_axes([0.198, 0.768, 0.122, 0.150])
    ax_baf = fig.add_axes([0.198, 0.578, 0.122, 0.150])

    rdr_mat = rng.normal(1.0, 0.11, size=(n_cells_a, n_bins_a))
    rdr_mat[20:33, 30:55] = rng.normal(1.42, 0.12, size=(13, 25))
    rdr_mat[20:33, 62:72] = rng.normal(0.06, 0.04, size=(13, 10))
    rdr_mat[33:45, 5:28] = rng.normal(0.54, 0.09, size=(12, 23))
    rdr_mat[33:45, 60:90] = rng.normal(1.42, 0.12, size=(12, 30))

    baf_mat = rng.normal(0.50, 0.06, size=(n_cells_a, n_bins_a))
    baf_mat[20:33, 5:28] = rng.normal(0.92, 0.05, size=(13, 23))
    baf_mat[20:33, 30:55] = rng.normal(0.67, 0.06, size=(13, 25))
    baf_mat[33:45, 30:55] = rng.normal(0.33, 0.06, size=(12, 25))
    baf_mat[33:45, 5:28] = rng.normal(0.08, 0.05, size=(12, 23))
    baf_mat[33:45, 60:90] = rng.normal(0.67, 0.06, size=(12, 30))
    baf_mat = np.clip(baf_mat, 0.01, 0.99)

    cmap_rdr = LinearSegmentedColormap.from_list("rdr", ["#FEF3C7", "#FDBA74", "#EA580C", "#9A3412"])
    cmap_baf = LinearSegmentedColormap.from_list("baf", ["#0F766E", "#5EEAD4", "#F8FAFC", "#C084FC", "#7E22CE"])

    ax_rdr.imshow(rdr_mat, aspect="auto", cmap=cmap_rdr, vmin=0.0, vmax=1.8, interpolation="nearest")
    ax_baf.imshow(baf_mat, aspect="auto", cmap=cmap_baf, vmin=0.0, vmax=1.0, interpolation="nearest")
    for ax_h, ttl in [(ax_rdr, T["rdr_title"]), (ax_baf, T["baf_title"])]:
        for xsep in (30, 60):
            ax_h.axvline(xsep - 0.5, color="white", lw=0.9)
        ax_h.set_xticks([15, 45, 75])
        ax_h.set_xticklabels(["Chr1", "Chr8", "Chr17"], fontsize=7.0)
        ax_h.set_yticks([])
        ax_h.set_title(ttl, fontsize=8.0, fontweight="bold", pad=3)
        _clean_ax(ax_h)
        for side in ("top", "right"):
            ax_h.spines[side].set_visible(True)
            ax_h.spines[side].set_color(C_BORDER)

    cax_r = fig.add_axes([0.324, 0.768, 0.0065, 0.150])
    cb_r = plt.colorbar(ax_rdr.images[0], cax=cax_r)
    cb_r.set_ticks([0.0, 1.0, 1.8])
    cb_r.ax.tick_params(labelsize=6.3, length=1.8, pad=1.5)
    cax_b = fig.add_axes([0.324, 0.578, 0.0065, 0.150])
    cb_b = plt.colorbar(ax_baf.images[0], cax=cax_b)
    cb_b.set_ticks([0.0, 0.5, 1.0])
    cb_b.ax.tick_params(labelsize=6.3, length=1.8, pad=1.5)

    _draw_flow_arrow(fig, (0.158, 0.835), (0.194, 0.835), lw=1.4)
    _draw_flow_arrow(fig, (0.158, 0.768), (0.194, 0.670), lw=1.4)

    # =========================================================================
    # PANEL B
    # =========================================================================
    _add_panel_header(fig, 0.354, 0.985, "b", T["b_title"], T["b_sub"])

    ax_mir = fig.add_axes([0.364, 0.818, 0.278, 0.102])
    _clean_ax(ax_mir, hide_all=True)
    ax_mir.set_xlim(-0.1, 10.1)
    ax_mir.set_ylim(0.0, 3.7)
    ax_mir.add_patch(FancyBboxPatch((0.05, 0.12), 9.90, 3.42, boxstyle="round,pad=0.08",
                                    fc=C_LIGHT_BG, ec=C_BORDER, lw=0.85))
    ax_mir.text(0.32, 3.12, T["b1_title"], fontsize=7.4, fontweight="bold", color="#0F172A")
    bx = np.array([0.8, 1.6, 2.4, 3.2, 4.0, 4.8])
    c1_v = np.array([0.70, 0.68, 0.32, 0.71, 0.67, 0.69])
    c2_v = np.array([0.30, 0.32, 0.68, 0.29, 0.33, 0.31])
    for idx_b, (x0, v1, v2) in enumerate(zip(bx, c1_v, c2_v)):
        ec_box = C_CORAL if idx_b == 2 else "#94A3B8"
        ax_mir.add_patch(Rectangle((x0 - 0.26, 0.56), 0.52, 2.10, fc="white", ec=ec_box, lw=0.85))
        ax_mir.plot([x0 - 0.22, x0 + 0.22], [1.61, 1.61], color="#CBD5E1", lw=0.6, ls="--")
        ax_mir.scatter([x0], [0.66 + v1 * 1.90], color=C_PURPLE, s=25, zorder=5)
        ax_mir.scatter([x0], [0.66 + v2 * 1.90], color=C_GREEN, s=25, zorder=5)
    ax_mir.text(2.4, 0.24, T["flip"], fontsize=6.4, ha="center", color=C_CORAL, fontweight="bold")
    ax_mir.annotate("", xy=(6.25, 1.61), xytext=(5.25, 1.61),
                    arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=1.25))
    ax_mir.text(5.75, 2.08, r"$\mathbf{x}_j \!\cdot\! \mathbf{x}_{j'}$", fontsize=7.8, ha="center", color="#0F172A")
    ax_mir.text(5.75, 1.12, T["ref_anchor"], fontsize=6.2, ha="center", color=C_MUTED)
    bx2 = np.array([6.7, 7.35, 8.0, 8.65, 9.3])
    for x0 in bx2:
        ax_mir.scatter([x0], [0.66 + 0.70 * 1.90], color=C_PURPLE, s=25, zorder=5)
        ax_mir.scatter([x0], [0.66 + 0.30 * 1.90], color=C_GREEN, s=25, zorder=5)
    ax_mir.plot(bx2, np.full_like(bx2, 0.66 + 0.70 * 1.90), color=C_PURPLE, lw=1.25, alpha=0.85)
    ax_mir.plot(bx2, np.full_like(bx2, 0.66 + 0.30 * 1.90), color=C_GREEN, lw=1.25, alpha=0.85)
    ax_mir.text(8.0, 2.46, T["clone_a"], fontsize=6.7, ha="center", color=C_PURPLE, fontweight="bold")
    ax_mir.text(8.0, 0.66, T["clone_b"], fontsize=6.7, ha="center", color="#047857", fontweight="bold")

    ax_svd = fig.add_axes([0.372, 0.580, 0.120, 0.194])
    cl_names = T["b2_clusters"]
    clusters_spec = [
        (cl_names[0], (-2.1, 0.2), 0.30, C_NORM, 16, (-2.1, -1.05)),
        (cl_names[1], (-0.8, 2.05), 0.32, C_GOLD, 18, (-2.15, 2.65)),
        (cl_names[2], (1.65, 1.85), 0.34, C_CORAL, 24, (1.65, 2.90)),
        (cl_names[3], (2.05, -0.75), 0.34, C_BLUE, 26, (2.05, -2.05)),
        (cl_names[4], (-0.55, -2.0), 0.32, C_GREEN, 22, (-0.55, -3.02)),
    ]
    for lbl, (mx, my), sd, col, nc, (lx, ly) in clusters_spec:
        pts = rng.normal([mx, my], sd, size=(nc, 2))
        ax_svd.scatter(pts[:, 0], pts[:, 1], s=13, color=col, alpha=0.85, edgecolors="white", lw=0.28)
        ax_svd.add_patch(Ellipse((mx, my), sd * 4.2, sd * 3.6, fc=col, alpha=0.11, ec=col, lw=0.9, ls="--"))
        ax_svd.text(lx, ly, lbl, fontsize=6.6, ha="center", va="center",
                    fontweight="bold", color=col if col != C_GOLD else "#A16207",
                    bbox=dict(fc="white", alpha=0.82, ec="none", pad=0.6))
    ax_svd.set_xlim(-3.45, 3.45)
    ax_svd.set_ylim(-3.55, 3.45)
    ax_svd.set_xticks([])
    ax_svd.set_yticks([])
    ax_svd.set_xlabel("Wiener-SVD 1", fontsize=7.2, labelpad=2)
    ax_svd.set_ylabel("Wiener-SVD 2", fontsize=7.2, labelpad=2)
    ax_svd.set_title(T["b2_title"], fontsize=8.0, fontweight="bold", pad=4)
    _clean_ax(ax_svd)

    ax_vit = fig.add_axes([0.530, 0.580, 0.114, 0.194])
    xb = np.arange(60)
    raw_b = np.where((xb < 22), 0.69, np.where(xb < 36, 0.50, 0.31)) + rng.normal(0, 0.045, 60)
    raw_b[10:22] = 1.0 - raw_b[10:22]
    phased_b = np.where((xb < 22), 0.69, np.where(xb < 36, 0.50, 0.69)) + rng.normal(0, 0.030, 60)
    ax_vit.axvspan(22, 36, color="#F1F5F9", zorder=0)
    ax_vit.text(29, 0.94, T["dip_gap"], fontsize=6.0, ha="center", va="top", color=C_MUTED)
    ax_vit.axhline(0.5, color="#CBD5E1", lw=0.7, ls="--")
    ax_vit.scatter(xb, raw_b, s=7, color="#CBD5E1", alpha=0.85, label=T["unphased"])
    ax_vit.plot(xb, phased_b, color=C_TEAL, lw=1.45, label=T["viterbi"])
    ax_vit.scatter(xb, phased_b, s=9, color=C_TEAL, alpha=0.9)
    ax_vit.set_ylim(0.05, 0.99)
    ax_vit.set_xlim(0, 59)
    ax_vit.set_yticks([0.2, 0.5, 0.8])
    ax_vit.set_xticks([0, 30, 59])
    ax_vit.set_xticklabels(["0", T["chr_pos"], "L"], fontsize=6.6)
    ax_vit.set_ylabel(T["clone_baf"], fontsize=7.2, labelpad=1)
    ax_vit.set_title(T["b3_title"], fontsize=8.0, fontweight="bold", pad=4)
    ax_vit.legend(frameon=False, fontsize=6.1, loc="lower left", handletextpad=0.3, borderpad=0.1)
    _clean_ax(ax_vit)

    _draw_flow_arrow(fig, (0.432, 0.816), (0.432, 0.790), lw=1.25, color=C_SLATE)
    _draw_flow_arrow(fig, (0.495, 0.720), (0.511, 0.720), lw=1.25, color=C_SLATE)
    _draw_flow_arrow(fig, (0.585, 0.573), (0.434, 0.571), lw=1.05, color=C_TEAL, rad=-0.16)
    fig.text(0.510, 0.538, T["recluster"], fontsize=6.5, ha="center",
             color="#0F766E", style="italic")

    _draw_flow_arrow(fig, (0.336, 0.768), (0.360, 0.862), lw=1.5)

    # =========================================================================
    # PANEL C
    # =========================================================================
    _add_panel_header(fig, 0.662, 0.985, "c", T["c_title"], T["c_sub"])

    ax_seg_r = fig.add_axes([0.684, 0.854, 0.296, 0.068])
    ax_seg_b = fig.add_axes([0.684, 0.766, 0.296, 0.068], sharex=ax_seg_r)

    xs = np.arange(120)
    true_r = np.ones(120)
    true_r[60:72] = 0.03
    true_r[72:102] = 1.48
    obs_r = np.clip(true_r + rng.normal(0, 0.08, 120), 0.0, 2.0)

    true_b = np.full(120, 0.50)
    true_b[30:60] = 0.94
    true_b[60:72] = 0.50
    true_b[72:102] = 0.67
    obs_b = np.clip(true_b + rng.normal(0, 0.042, 120), 0.02, 0.98)

    ax_seg_r.scatter(xs, obs_r, s=6, color="#FCA5A5", alpha=0.85, zorder=2)
    ax_seg_r.step(xs, true_r, where="mid", color="#B91C1C", lw=1.6, zorder=4)
    ax_seg_r.plot([105, 115], [1.46, 1.46], color=C_PURPLE, lw=1.5, ls="--", zorder=5)
    ax_seg_r.text(110.0, 1.56, T["private_cna_s"], fontsize=5.8, ha="center", va="bottom",
                  color=C_PURPLE, fontweight="bold")

    ax_seg_b.scatter(xs, obs_b, s=6, color="#99F6E4", alpha=0.85, zorder=2)
    ax_seg_b.step(xs, true_b, where="mid", color="#0F766E", lw=1.6, zorder=4)

    for bp in (30, 60, 72, 102):
        ax_seg_r.axvline(bp, color=C_SLATE, lw=0.75, ls=":")
        ax_seg_b.axvline(bp, color=C_SLATE, lw=0.75, ls=":")

    ax_seg_r.axvspan(30, 60, color="#E0F2FE", alpha=0.45, zorder=0)
    ax_seg_b.axvspan(30, 60, color="#E0F2FE", alpha=0.45, zorder=0)
    ax_seg_r.axvspan(60, 72, color="#FEE2E2", alpha=0.55, zorder=0)
    ax_seg_b.axvspan(60, 72, color="#FEE2E2", alpha=0.55, zorder=0)

    ax_seg_r.text(45, 1.42, T["flat_cnnloh"], fontsize=5.8, ha="center",
                  color="#0369A1", fontweight="bold")
    ax_seg_r.text(66, 0.56, T["del_lbl"], fontsize=5.7, ha="center", color="#991B1B", fontweight="bold")
    ax_seg_r.text(87, 1.72, T["dup_lbl"], fontsize=6.0, ha="center", color="#9A3412", fontweight="bold")

    ax_seg_r.set_ylim(-0.12, 2.18)
    ax_seg_r.set_yticks([0.0, 1.0, 1.8])
    ax_seg_r.set_ylabel("RDR", fontsize=7.2, labelpad=2)
    plt.setp(ax_seg_r.get_xticklabels(), visible=False)
    _clean_ax(ax_seg_r)

    ax_seg_b.set_ylim(0.0, 1.05)
    ax_seg_b.set_yticks([0.0, 0.5, 1.0])
    ax_seg_b.set_ylabel("BAF", fontsize=7.2, labelpad=2)
    ax_seg_b.set_xticks([0, 60, 119])
    ax_seg_b.set_xticklabels(["0 Mb", T["pelt_x"], "12 Mb"], fontsize=6.7)
    _clean_ax(ax_seg_b)

    ax_lat = fig.add_axes([0.684, 0.576, 0.198, 0.156])
    states = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (4, 0)]
    obs_states = [(2, 2, 16, C_GOLD), (3, 2, 12, C_GREEN), (2, 1, 10, C_PURPLE),
                  (2, 0, 10, "#0284C7"), (3, 1, 9, C_CORAL), (0, 0, 5, C_NAVY)]
    for a, b, npts, col in obs_states:
        tot = a + b
        imb = 0.0 if tot == 0 else abs(0.5 - b / tot)
        px = np.clip(rng.normal(tot, 0.13, npts), 0.0, 5.4)
        py = np.clip(rng.normal(imb, 0.024, npts), 0.0, 0.50)
        ax_lat.scatter(px, py, s=16, color=col, alpha=0.72, edgecolors="white", lw=0.25, zorder=3)

    for a, b in states:
        tot = a + b
        imb = 0.0 if tot == 0 else abs(0.5 - b / tot)
        ax_lat.scatter([tot], [imb], marker="x", s=28, color="#0F172A", lw=1.1, zorder=5)
        dy = 0.036
        dx = 0.08 if (a, b) == (0, 0) else 0.0
        if (a, b) in ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (4, 0)):
            ax_lat.text(tot + dx, imb + dy, f"{{{a},{b}}}", fontsize=6.1, ha="center",
                        color="#0F172A", fontweight="bold", zorder=6)

    ax_lat.set_xlim(-0.35, 5.48)
    ax_lat.set_ylim(-0.04, 0.58)
    ax_lat.set_xticks([0, 1, 2, 3, 4, 5])
    ax_lat.set_yticks([0.0, 0.25, 0.5])
    ax_lat.set_xlabel(T["tot_cn_x"], fontsize=7.3, labelpad=2)
    ax_lat.set_ylabel("|0.5 \u2212 BAF|", fontsize=7.3, labelpad=2)
    _clean_ax(ax_lat)

    ax_dec = fig.add_axes([0.890, 0.576, 0.096, 0.156])
    _clean_ax(ax_dec, hide_all=True)
    ax_dec.set_xlim(-0.05, 1.05)
    ax_dec.set_ylim(-0.05, 1.05)
    ax_dec.set_aspect("equal", adjustable="box")
    ax_dec.add_patch(FancyBboxPatch((0.02, 0.56), 0.96, 0.42, boxstyle="round,pad=0.04",
                                    fc="#FEF2F2", ec="#FCA5A5", lw=0.95))
    _draw_status_badge(ax_dec, 0.15, 0.84, 0.072, kind="cross")
    ax_dec.text(0.58, 0.84, T["p2_lbl"], fontsize=6.6, ha="center", va="center",
                fontweight="bold", color="#991B1B")
    ax_dec.text(0.50, 0.65, T["p2_sub"], fontsize=5.9, ha="center", va="center", color="#B91C1C")

    ax_dec.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.44, boxstyle="round,pad=0.04",
                                    fc="#ECFDF5", ec="#34D399", lw=1.15))
    _draw_status_badge(ax_dec, 0.15, 0.34, 0.072, kind="check")
    ax_dec.text(0.58, 0.34, T["p4_lbl"], fontsize=6.6, ha="center", va="center",
                fontweight="bold", color="#065F46")
    ax_dec.text(0.50, 0.14, T["p4_sub"], fontsize=5.8, ha="center", va="center", color="#047857")

    _draw_flow_arrow(fig, (0.646, 0.868), (0.664, 0.868), lw=1.55)

    # =========================================================================
    # PANEL D
    # =========================================================================
    _add_panel_header(fig, 0.015, 0.505, "d", T["d_title"], T["d_sub"])

    state_colors = [
        "#E2E8F0", "#FACC15", "#8B5CF6", "#10B981", "#38BDF8",
        "#FB923C", "#E879F9", "#0F172A", "#EF4444",
    ]
    cmap_cn = ListedColormap(state_colors)

    n_rows_d, n_cols_d = 60, 150
    ac_mat = np.zeros((20, n_cols_d), dtype=int)
    ac_mat[4:8, :] = 1
    ac_mat[8:14, 0:50] = 4
    ac_mat[8:14, 50:100] = 2
    ac_mat[8:14, 112:122] = 7
    ac_mat[14:20, 0:25] = 5
    ac_mat[14:20, 50:100] = 2
    ac_mat[14:20, 100:150] = 8

    ax_ac = fig.add_axes([0.044, 0.366, 0.380, 0.080])
    ax_ac.imshow(ac_mat, aspect="auto", cmap=cmap_cn, vmin=0, vmax=8, interpolation="nearest")
    for xsep in (50, 100):
        ax_ac.axvline(xsep - 0.5, color="white", lw=1.4)
    for ysep in (4, 8, 14):
        ax_ac.axhline(ysep - 0.5, color="white", lw=0.8)
    ax_ac.text(75, 10.7, "{2,1}", fontsize=7.1, ha="center", va="center", color="white", fontweight="bold")
    ax_ac.text(75, 16.7, "{2,1}", fontsize=7.1, ha="center", va="center", color="white", fontweight="bold")
    ax_ac.text(153, 10, T["unord_ac"], fontsize=7.0, va="center", ha="left",
               color=C_MUTED, fontweight="bold")
    ax_ac.set_xticks([])
    ax_ac.set_yticks([])
    _clean_ax(ax_ac)
    for s in ax_ac.spines.values():
        s.set_visible(True)
        s.set_color(C_BORDER)

    hc_mat = np.zeros((n_rows_d, n_cols_d), dtype=int)
    hc_mat[10:22, :] = 1
    hc_mat[22:38, 0:50] = 4
    hc_mat[22:38, 50:100] = 2
    hc_mat[22:38, 112:121] = 7
    hc_mat[38:51, 0:25] = 5
    hc_mat[38:51, 50:100] = 3
    hc_mat[38:51, 100:150] = 8
    hc_mat[51:60, 0:50] = 6
    hc_mat[51:60, 50:100] = 3
    hc_mat[51:60, 125:150] = 8
    hc_mat[29:31, 132:144] = 8
    hc_mat[44:46, 30:40] = 7

    ax_hc = fig.add_axes([0.044, 0.104, 0.380, 0.220])
    ax_hc.imshow(hc_mat, aspect="auto", cmap=cmap_cn, vmin=0, vmax=8, interpolation="nearest")
    for xsep in (50, 100):
        ax_hc.axvline(xsep - 0.5, color="white", lw=1.6)
    for ysep in (10, 22, 38, 51):
        ax_hc.axhline(ysep - 0.5, color="white", lw=1.0)

    annots = [
        (25, 5, "1|1", "#334155"), (75, 5, "1|1", "#334155"), (125, 5, "1|1", "#334155"),
        (75, 16, "2|2 (WGD)", "#713F12"),
        (25, 30, "2|0\nCNN-LOH", "#0C4A6E"), (75, 30, "2|1", "white"),
        (116.5, 30, "0|0", "white"),
        (12.5, 44.5, "1|0", "#7C2D12"), (75, 44.5, "1|2", "white"), (125, 44.5, "3|2", "white"),
        (25, 55.5, "3|0", "#701A75"), (75, 55.5, "1|2", "white"), (137, 55.5, "3|2", "white"),
    ]
    for tx, ty, txt, col in annots:
        ax_hc.text(tx, ty, txt, fontsize=6.6, ha="center", va="center", color=col, fontweight="bold")

    ax_hc.add_patch(Rectangle((50, 22), 49.5, 37.5, fill=False, ec="#0F172A", lw=1.2, ls="--"))
    ax_hc.annotate(T["d_priv"], xy=(144, 30), xytext=(154, 16),
                   fontsize=6.4, color="#991B1B", fontweight="bold", va="center",
                   arrowprops=dict(arrowstyle="-|>", color="#991B1B", lw=0.95))
    ax_hc.annotate(T["d_mir"], xy=(99.5, 39), xytext=(154, 46),
                   fontsize=6.4, color="#5B21B6", fontweight="bold", va="center",
                   arrowprops=dict(arrowstyle="-|>", color="#5B21B6", lw=1.0))

    ax_cl = fig.add_axes([0.032, 0.104, 0.009, 0.220])
    cl_strip = np.zeros((n_rows_d, 1), dtype=int)
    cl_strip[0:10] = 0
    cl_strip[10:22] = 1
    cl_strip[22:38] = 2
    cl_strip[38:51] = 3
    cl_strip[51:60] = 4
    ax_cl.imshow(cl_strip, aspect="auto", cmap=ListedColormap([C_NORM, C_GOLD, C_CORAL, C_BLUE, C_GREEN]),
                 interpolation="nearest")
    ax_cl.set_xticks([])
    ax_cl.set_yticks([5, 16, 30, 44.5, 55.5])
    ax_cl.set_yticklabels(T["d_clones"], fontsize=6.5, fontweight="bold")
    _clean_ax(ax_cl)

    ax_hc.set_xticks([12, 37, 75, 112, 137])
    ax_hc.set_xticklabels(["Chr1p", "Chr1q", "Chr8", "Chr17p", "Chr17q"], fontsize=7.3, fontweight="bold")
    ax_hc.set_yticks([])
    _clean_ax(ax_hc)
    for s in ax_hc.spines.values():
        s.set_visible(True)
        s.set_color(C_BORDER)

    _draw_flow_arrow(fig, (0.233, 0.362), (0.233, 0.330), lw=1.5, color="#0F172A")
    fig.text(0.242, 0.346, T["d_arrow"], fontsize=6.8, va="center", color="#0F172A", fontweight="bold")

    ax_leg = fig.add_axes([0.028, 0.030, 0.455, 0.042])
    _clean_ax(ax_leg, hide_all=True)
    ax_leg.set_xlim(0, 9.0)
    ax_leg.set_ylim(0, 1.0)
    leg_items = [
        ("1|1", state_colors[0]), ("2|2 WGD", state_colors[1]), ("2|1", state_colors[2]),
        ("1|2", state_colors[3]), ("2|0", state_colors[4]), ("1|0", state_colors[5]),
        ("3|0", state_colors[6]), ("0|0 DEL", state_colors[7]), ("3|2 DUP", state_colors[8]),
    ]
    for i_l, (lbl, col) in enumerate(leg_items):
        x0 = i_l * 1.00
        ax_leg.add_patch(Rectangle((x0, 0.28), 0.22, 0.44, fc=col, ec="#475569", lw=0.45))
        ax_leg.text(x0 + 0.26, 0.50, lbl, fontsize=6.6, va="center", color="#0F172A", fontweight="bold")

    # =========================================================================
    # PANEL E
    # =========================================================================
    _add_panel_header(fig, 0.518, 0.505, "e", T["e_title"], T["e_sub"])

    ax_tr = fig.add_axes([0.520, 0.142, 0.194, 0.302])
    _clean_ax(ax_tr, hide_all=True)
    ax_tr.set_xlim(-0.5, 11.5)
    ax_tr.set_ylim(0.0, 10.2)

    nodes = {
        "Norm": (5.0, 9.1, C_NORM, T["tr_norm"]),
        "WGD":  (5.0, 6.6, C_GOLD, T["tr_wgd"]),
        "C1":   (2.1, 3.3, C_CORAL, T["tr_c"][0]),
        "AncB": (7.1, 4.4, "#94A3B8", ""),
        "C2":   (5.3, 1.4, C_BLUE, T["tr_c"][1]),
        "C3":   (8.7, 1.4, C_GREEN, T["tr_c"][2]),
    }
    edges = [("Norm", "WGD"), ("WGD", "C1"), ("WGD", "AncB"), ("AncB", "C2"), ("AncB", "C3")]
    for u, v in edges:
        ax_tr.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]],
                   color="#475569", lw=2.0, zorder=2)

    branch_events = [
        (5.0, 7.85, C_GOLD, "WGD (2|2)", "right"),
        (3.55, 5.05, "#38BDF8", "CNN-LOH\n+ DEL 0|0", "left"),
        (6.15, 5.55, C_GREEN, T["tr_mir"], "right"),
        (6.20, 2.95, C_ORANGE, "ARM-DEL\n+ WCD", "left"),
        (7.95, 2.95, C_MAGENTA, "CNG-LOH\n+ ARM-DUP", "right"),
    ]
    for ex, ey, ecol, elbl, side in branch_events:
        ax_tr.scatter([ex], [ey], marker="^", s=62, color=ecol, edgecolors="#0F172A", lw=0.6, zorder=6)
        dx = 0.48 if side == "right" else -0.48
        ha = "left" if side == "right" else "right"
        ax_tr.text(ex + dx, ey, elbl, fontsize=6.3, ha=ha, va="center", color="#0F172A", fontweight="bold")

    for k, (nx, ny, ncol, nlbl) in nodes.items():
        rad = 0.58 if k != "AncB" else 0.25
        ax_tr.add_patch(Circle((nx, ny), rad, fc=ncol, ec="#0F172A", lw=0.9, zorder=5))
        if nlbl:
            if k in ("C1", "C2", "C3"):
                ax_tr.text(nx, ny - 0.98, nlbl, fontsize=7.0, ha="center", va="top",
                           color="#0F172A", fontweight="bold")
            else:
                ax_tr.text(nx + 0.85, ny, nlbl, fontsize=7.0, ha="left", va="center",
                           color="#0F172A", fontweight="bold")
    ax_tr.set_title(T["tree_title"], fontsize=8.4, fontweight="bold", pad=4)

    ax_tax = fig.add_axes([0.722, 0.142, 0.266, 0.302])
    _clean_ax(ax_tax, hide_all=True)
    ax_tax.set_xlim(-0.1, 10.1)
    ax_tax.set_ylim(0.0, 10.2)
    ax_tax.set_title(T["tax_title"], fontsize=8.4, fontweight="bold", pad=4)

    groups = [
        (T["g_loss"], 7.75, 2.15, "#FFF7ED", "#FDBA74", [
            ("DEL", "0|0", "#0F172A", "white"),
            ("CNL-LOH", "1|0", "#FB923C", "#431407"),
            ("CNN-LOH", "2|0", "#38BDF8", "#0C4A6E"),
            ("CNG-LOH", "\u22653|0", "#E879F9", "#581C87"),
        ]),
        (T["g_gain"], 5.50, 1.95, "#FEF2F2", "#FCA5A5", [
            ("DUP", T["dup_sub"], "#EF4444", "white"),
        ]),
        (T["g_broad"], 2.75, 2.45, "#FEFCE8", "#FDE047", [
            ("ARM-DEL", T["arm_sub"], "#EA580C", "white"),
            ("ARM-DUP", T["arm_sub"], "#DC2626", "white"),
            ("WCL", T["chr_sub"], "#B45309", "white"),
            ("WCD", T["chr_sub"], "#991B1B", "white"),
            ("WGD", T["gen_sub"], "#EAB308", "#422006"),
        ]),
        (T["g_mir"], 0.25, 2.20, "#F5F3FF", "#C4B5FD", [
            ("Mirrored-subclonal-CNA", T["mir_sub"], "#7C3AED", "white"),
        ]),
    ]

    for gtitle, gy, gh, gbg, gec, badges in groups:
        ax_tax.add_patch(FancyBboxPatch((0.06, gy), 9.88, gh, boxstyle="round,pad=0.08",
                                        fc=gbg, ec=gec, lw=0.85))
        ax_tax.text(0.32, gy + gh - 0.36, gtitle, fontsize=7.1, fontweight="bold",
                    color="#0F172A", va="center")
        nb = len(badges)
        bw = (9.30 - 0.16 * (nb - 1)) / nb
        for ib, (bname, bsub, bcol, tcol) in enumerate(badges):
            bx0 = 0.35 + ib * (bw + 0.16)
            bh = gh - 0.85
            ax_tax.add_patch(FancyBboxPatch((bx0, gy + 0.16), bw, bh, boxstyle="round,pad=0.05",
                                            fc=bcol, ec="none"))
            if nb <= 2:
                ax_tax.text(bx0 + bw / 2, gy + 0.16 + bh * 0.62, bname, fontsize=7.2,
                            ha="center", va="center", color=tcol, fontweight="bold")
                ax_tax.text(bx0 + bw / 2, gy + 0.16 + bh * 0.24, bsub, fontsize=6.3,
                            ha="center", va="center", color=tcol)
            else:
                ax_tax.text(bx0 + bw / 2, gy + 0.16 + bh * 0.65, bname, fontsize=6.4,
                            ha="center", va="center", color=tcol, fontweight="bold")
                ax_tax.text(bx0 + bw / 2, gy + 0.16 + bh * 0.24, bsub, fontsize=5.6,
                            ha="center", va="center", color=tcol)

    ax_qc = fig.add_axes([0.520, 0.028, 0.468, 0.086])
    _clean_ax(ax_qc, hide_all=True)
    ax_qc.set_xlim(-0.12, 10.12)
    ax_qc.set_ylim(-0.12, 2.32)
    ax_qc.add_patch(FancyBboxPatch((0.02, 0.06), 9.96, 2.08, boxstyle="round,pad=0.06",
                                   fc="#F8FAFC", ec="#94A3B8", lw=0.85))
    ax_qc.text(0.28, 1.72, T["qc_title"], fontsize=7.3, fontweight="bold", color="#0F172A", va="center")
    ax_qc.add_patch(FancyBboxPatch((0.26, 0.30), 4.30, 0.94, boxstyle="round,pad=0.05",
                                   fc="#EFF6FF", ec="#60A5FA", lw=0.85))
    ax_qc.text(2.41, 0.77, T["qc_t1"], fontsize=6.6, ha="center", va="center",
               color="#1E40AF", fontweight="bold")
    ax_qc.add_patch(FancyBboxPatch((4.82, 0.30), 4.94, 0.94, boxstyle="round,pad=0.05",
                                   fc="#ECFDF5", ec="#34D399", lw=0.85))
    ax_qc.scatter([5.15], [0.77], s=26, color="#10B981", zorder=6)
    ax_qc.text(5.32, 0.77, "PASS", fontsize=6.6, ha="left", va="center", color="#065F46", fontweight="bold")
    ax_qc.text(6.14, 0.77, T["qc_vs"], fontsize=6.2, ha="center", va="center", color=C_MUTED)
    ax_qc.scatter([6.54], [0.77], s=26, color="#EF4444", zorder=6)
    ax_qc.text(6.70, 0.77, T["qc_fail"], fontsize=6.2, ha="left", va="center",
               color="#991B1B", fontweight="bold")

    _draw_flow_arrow(fig, (0.486, 0.248), (0.515, 0.248), lw=1.6, color="#334155")

    fig.lines.append(mpl.lines.Line2D([0.015, 0.985], [0.526, 0.526], transform=fig.transFigure,
                                      color="#E2E8F0", lw=0.95))
    fig.lines.append(mpl.lines.Line2D([0.344, 0.344], [0.548, 0.982], transform=fig.transFigure,
                                      color="#E2E8F0", lw=0.85))
    fig.lines.append(mpl.lines.Line2D([0.654, 0.654], [0.548, 0.982], transform=fig.transFigure,
                                      color="#E2E8F0", lw=0.85))
    fig.lines.append(mpl.lines.Line2D([0.502, 0.502], [0.025, 0.508], transform=fig.transFigure,
                                      color="#E2E8F0", lw=0.85))

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_zh" if lang == "zh" else ""
    png_path = out_dir / f"fig1_cnaseek_overview{suffix}.png"
    svg_path = out_dir / f"fig1_cnaseek_overview{suffix}.svg"
    pdf_path = out_dir / f"fig1_cnaseek_overview{suffix}.pdf"

    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    for dest in extra_png_copies:
        dest_p = Path(dest)
        dest_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, dest_p)

    print(f"Saved [{lang}]: {png_path}\nSaved [{lang}]: {svg_path}\nSaved [{lang}]: {pdf_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    args = parser.parse_args()
    out = Path(r"d:\workspace\cnaseek\docs\figures")
    langs = ["en", "zh"] if args.lang == "both" else [args.lang]
    for lg in langs:
        suf = "_zh" if lg == "zh" else ""
        build_figure(
            out_dir=out,
            lang=lg,
            extra_png_copies=[
                rf"C:\Users\cakes\.gemini\antigravity\brain\dc1071f2-e3d6-4f3a-bf9c-824962e68888\fig1_cnaseek_overview{suf}.png",
                rf"d:\workspace\scDNA-CNA-Paper\scDNA-CNA-Paper\output\benchmark_v2\figures\fig1_cnaseek_overview{suf}.png",
            ],
        )
