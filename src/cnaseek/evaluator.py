"""HCBench-aligned quantitative evaluator + whole-genome 11-class event precision/recall/F1."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, f1_score

from .binning import get_centromere_df
from .classifier import _arm_cnv_type, _classify_size_bp
from cnaseek.io.hcbench_export import align_chromosome_haplotypes_to_gt
from .pipeline import CNASeekResult


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r, _ = spearmanr(x, y)
    return float(0.0 if np.isnan(r) else r)


def _phase_binary_matrix(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Encode 1 if h1 > h2, 0 if h1 < h2, -1 if balanced (h1 == h2), matching HCBench GTBench._phase_to_binary."""
    out = np.full(h1.shape, -1, dtype=int)
    out[h1 > h2] = 1
    out[h1 < h2] = 0
    return out


def _compute_phasing_errors(
    pred_h1: np.ndarray,
    pred_h2: np.ndarray,
    gt_h1: np.ndarray,
    gt_h2: np.ndarray,
    chroms: np.ndarray,
) -> Dict[str, float]:
    """
    Compute HCBench Global CN Phasing mismatch & switch error ratios in both
    'GT-heterozygous' and 'Shared-heterozygous' modes (per chromosome global flip invariant).
    """
    p_bin = _phase_binary_matrix(pred_h1, pred_h2)  # (n_bins, n_cells)
    g_bin = _phase_binary_matrix(gt_h1, gt_h2)

    gt_het_mm, gt_het_tot = 0, 0
    sh_het_mm, sh_het_tot = 0, 0
    sw_err, sw_tot = 0, 0

    for ch in np.unique(chroms):
        m = chroms == ch
        pb = p_bin[m]  # (m_chr, n_cells)
        gb = g_bin[m]
        pb_flip = np.where(pb == 1, 0, np.where(pb == 0, 1, -1))

        # GT-heterozygous mode (all loci where gt != -1; balanced predictions count as mismatches!)
        mask_gt = gb != -1
        n_gt = int(np.sum(mask_gt))
        if n_gt > 0:
            mm0 = int(np.sum((pb != gb) & mask_gt))
            mm1 = int(np.sum((pb_flip != gb) & mask_gt))
            gt_het_mm += min(mm0, mm1)
            gt_het_tot += n_gt

        # Shared-heterozygous mode (loci imbalanced in BOTH GT and prediction)
        mask_sh = (gb != -1) & (pb != -1)
        n_sh = int(np.sum(mask_sh))
        if n_sh > 0:
            s0 = int(np.sum((pb != gb) & mask_sh))
            s1 = int(np.sum((pb_flip != gb) & mask_sh))
            sh_het_mm += min(s0, s1)
            sh_het_tot += n_sh

            # Switch error along adjacent shared-heterozygous bins per cell
            for c in range(pb.shape[1]):
                idx = np.where(mask_sh[:, c])[0]
                if len(idx) >= 2:
                    p_seq = pb[idx, c]
                    g_seq = gb[idx, c]
                    p_sw = p_seq[1:] != p_seq[:-1]
                    g_sw = g_seq[1:] != g_seq[:-1]
                    sw_err += int(np.sum(p_sw != g_sw))
                    sw_tot += len(idx) - 1

    return {
        "phasing_gt_het_mismatch": gt_het_mm / max(gt_het_tot, 1),
        "phasing_shared_het_mismatch": sh_het_mm / max(sh_het_tot, 1),
        "phasing_switch_error": sw_err / max(sw_tot, 1),
    }


def _annotate_gt_11class_bins(
    gt_h1: np.ndarray,
    gt_h2: np.ndarray,
    bin_df: pd.DataFrame,
    genome: str = "hg38",
    breadth_thresh: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, bool]]:
    """
    Annotate every (bin, cell) in GT or Prediction with its 11-class hcCNA type and scale
    matching HCBench `annotate_segments`.
    Returns:
      type_mat: (n_bins, n_cells) object array of event type strings ('NEUTRAL', 'DEL', 'CNL_LOH', ...)
      size_mat: (n_bins, n_cells) object array ('focal', 'medium', 'broad', 'none')
      cell_wgd: dict cell_idx -> bool (whether cell carries genome-wide WGD)
    """
    centro = get_centromere_df(genome).set_index("chrom")
    chroms = bin_df["chrom"].to_numpy()
    starts = bin_df["start"].to_numpy(int)
    ends = bin_df["end"].to_numpy(int)
    lengths = ends - starts + 1
    n_bins, n_cells = gt_h1.shape

    type_mat = np.full((n_bins, n_cells), "NEUTRAL", dtype=object)
    size_mat = np.full((n_bins, n_cells), "none", dtype=object)
    cell_wgd: Dict[int, bool] = {}
    total_bp = float(lengths.sum())

    for c in range(n_cells):
        a_c, b_c = gt_h1[:, c], gt_h2[:, c]
        dup_bp = float(lengths[(a_c + b_c > 2) & (a_c > 0) & (b_c > 0)].sum())
        both2_bp = float(lengths[(a_c >= 2) & (b_c >= 2)].sum())
        is_wgd = (dup_bp / max(total_bp, 1.0) >= breadth_thresh) and (both2_bp / max(total_bp, 1.0) >= 0.45)
        cell_wgd[c] = is_wgd

        diff_b = np.zeros(n_bins, dtype=bool)
        diff_b[0] = True
        if n_bins > 1:
            diff_b[1:] = (chroms[1:] != chroms[:-1]) | (a_c[1:] != a_c[:-1]) | (b_c[1:] != b_c[:-1])
        s_idxs = np.where(diff_b)[0]
        e_idxs = np.append(s_idxs[1:], n_bins)

        for i, j in zip(s_idxs, e_idxs):
            if a_c[i] == 1 and b_c[i] == 1:
                continue
            ch = str(chroms[i])
            s_bp, e_bp = int(starts[i]), int(ends[j - 1])
            sz = _classify_size_bp(e_bp - s_bp + 1, 3_000_000, 10_000_000)
            p_end, q_start, chr_len = (
                (int(centro.loc[ch, "p_arm_end"]), int(centro.loc[ch, "q_arm_start"]), int(centro.loc[ch, "chrom_length"]))
                if ch in centro.index
                else (e_bp // 2, e_bp // 2 + 1, e_bp)
            )
            tp = _arm_cnv_type(int(a_c[i]), int(b_c[i]), s_bp, e_bp, p_end, q_start, chr_len)
            type_mat[i:j, c] = tp
            size_mat[i:j, c] = sz

        # Chromosome-wide WCD / WCL promotion (when not WGD)
        if not is_wgd:
            for ch in np.unique(chroms):
                m = chroms == ch
                ch_bp = float(lengths[m].sum())
                ac, bc = a_c[m], b_c[m]
                if float(lengths[m][(ac + bc > 2) & (ac > 0) & (bc > 0)].sum()) / max(ch_bp, 1.0) >= breadth_thresh:
                    dup_m = m & np.isin(type_mat[:, c], ["DUP", "ARM-DUP"])
                    type_mat[dup_m, c] = "WCD"
                    size_mat[dup_m, c] = "broad"
                elif float(lengths[m][(ac == 0) | (bc == 0)].sum()) / max(ch_bp, 1.0) >= breadth_thresh:
                    loss_m = m & np.isin(type_mat[:, c], ["DEL", "CNL_LOH", "CNN_LOH", "CNG_LOH", "ARM-DEL"])
                    type_mat[loss_m, c] = "WCL"
                    size_mat[loss_m, c] = "broad"
        else:
            wgd_m = np.isin(type_mat[:, c], ["DUP", "ARM-DUP"])
            type_mat[wgd_m, c] = "WGD"
            size_mat[wgd_m, c] = "broad"

    return type_mat, size_mat, cell_wgd


def evaluate_result_against_gt(
    result: CNASeekResult,
    gt_info: Dict[str, object],
    preset_name: str = "Full_v2",
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Comprehensive HCBench-aligned evaluation across all 5 HCBench perspectives
    PLUS whole-genome false-positive-penalized 11-class event F1!
    Returns (summary_metrics_dict, per_event_breakdown_df).
    """
    cells = result.cell_names
    gt_h1_df: pd.DataFrame = gt_info["haplotype_1"]
    gt_h2_df: pd.DataFrame = gt_info["haplotype_2"]

    # Align chromosome global maternal/paternal label via HCBench Method S5
    aligned_dfs = align_chromosome_haplotypes_to_gt(result.to_split_dfs(), gt_h1_df, gt_h2_df)

    p_h1 = aligned_dfs["haplotype_1"][cells].to_numpy(dtype=int, copy=True)
    p_h2 = aligned_dfs["haplotype_2"][cells].to_numpy(dtype=int, copy=True)
    g_h1 = gt_h1_df[cells].to_numpy(dtype=int, copy=True)
    g_h2 = gt_h2_df[cells].to_numpy(dtype=int, copy=True)

    p_min, p_maj = np.minimum(p_h1, p_h2), np.maximum(p_h1, p_h2)
    g_min, g_maj = np.minimum(g_h1, g_h2), np.maximum(g_h1, g_h2)

    # --- 1. CNA Detection (hcCNA & acCNA values + states) ---
    hccna_acc = float(np.mean((p_h1 == g_h1) & (p_h2 == g_h2)))
    hccna_rmse = 0.5 * (
        float(np.sqrt(np.mean((p_h1 - g_h1) ** 2)))
        + float(np.sqrt(np.mean((p_h2 - g_h2) ** 2)))
    )
    hccna_scc = 0.5 * (_safe_spearman(p_h1.ravel(), g_h1.ravel()) + _safe_spearman(p_h2.ravel(), g_h2.ravel()))

    accna_acc = float(np.mean((p_min == g_min) & (p_maj == g_maj)))
    accna_rmse = 0.5 * (
        float(np.sqrt(np.mean((p_min - g_min) ** 2)))
        + float(np.sqrt(np.mean((p_maj - g_maj) ** 2)))
    )

    # State F1 (Gain >= 2, Neutral == 1, Loss == 0 across both haplotypes)
    g_flat = np.concatenate([g_h1.ravel(), g_h2.ravel()])
    p_flat = np.concatenate([p_h1.ravel(), p_h2.ravel()])
    gain_f1 = float(f1_score(g_flat >= 2, p_flat >= 2, zero_division=0))
    loss_f1 = float(f1_score(g_flat == 0, p_flat == 0, zero_division=0))
    neut_f1 = float(f1_score(g_flat == 1, p_flat == 1, zero_division=0))

    # --- 2. Clone Detection & Granularity ---
    gt_clones = gt_info["clusters"]["clone_id"].to_numpy()
    pred_clones = result.clustering.clone_ids
    clone_ari = float(adjusted_rand_score(gt_clones, pred_clones))
    clone_ami = float(adjusted_mutual_info_score(gt_clones, pred_clones))
    true_k = int(len(np.unique(gt_clones)))
    pred_k = int(result.clustering.selected_k)

    # Unique hcCNA profile count (UPC) & error
    p_comb_strs = aligned_dfs["haplotype_combined"][cells].to_numpy(dtype=str)
    g_comb_strs = gt_info["haplotype_combined"][cells].to_numpy(dtype=str)
    pred_upc = int(pd.DataFrame(p_comb_strs.T).drop_duplicates().shape[0])
    gt_upc = int(pd.DataFrame(g_comb_strs.T).drop_duplicates().shape[0])

    # --- 3. Evolution Tracking: Complete Onset Recovery (focal / medium / broad) ---
    clone_changes: pd.DataFrame = gt_info["clone_changes"]
    onset_accs: List[float] = []
    onset_by_scale: Dict[str, List[float]] = {"focal": [], "medium": [], "broad": []}
    if not clone_changes.empty:
        reg_to_idx = {r: idx for idx, r in enumerate(result.bin_df["region"])}
        chroms_b = result.bin_df["chrom"].to_numpy()
        starts_b = result.bin_df["start"].to_numpy(int)
        ends_b = result.bin_df["end"].to_numpy(int)
        for _, chg in clone_changes.iterrows():
            parent_cl = str(chg["Parent"])
            child_cl = str(chg["Child"])
            hap = str(chg["Haplotype"]).lower()
            seg = str(chg["Segment"])
            ch_s, coords = seg.split(":", 1)
            s_bp, e_bp = map(int, coords.split("-", 1))
            t_p, t_c = map(int, str(chg["Change"]).split("->"))

            p_cells = np.where(gt_clones == parent_cl)[0]
            c_cells = np.where(gt_clones == child_cl)[0]
            b_idxs = np.where((chroms_b == ch_s) & (starts_b >= s_bp) & (ends_b <= e_bp))[0]
            if len(p_cells) == 0 or len(c_cells) == 0 or len(b_idxs) == 0:
                continue

            target_mat = p_h1 if hap in ("maternal", "hap1") else p_h2
            # Bin-wise mode across GT parent & child clone cells (matching GTBench._onset_join)
            pred_p_vals = np.array([np.bincount(target_mat[b, p_cells]).argmax() for b in b_idxs])
            pred_c_vals = np.array([np.bincount(target_mat[b, c_cells]).argmax() for b in b_idxs])
            full_ok = float(np.mean((pred_p_vals == t_p) & (pred_c_vals == t_c)))
            onset_accs.append(full_ok)
            sz_cat = _classify_size_bp(int(chg["Length"]), 3_000_000, 10_000_000)
            onset_by_scale[sz_cat].append(full_ok)

    onset_acc_all = float(np.mean(onset_accs)) if onset_accs else np.nan
    onset_focal = float(np.mean(onset_by_scale["focal"])) if onset_by_scale["focal"] else np.nan
    onset_broad = float(np.mean(onset_by_scale["broad"])) if onset_by_scale["broad"] else np.nan

    # --- 4. Accumulated 11-Class Complex hcCNA Detection (GT-region ACC + Whole-Genome F1!) ---
    gt_type_mat, gt_size_mat, gt_wgd_cells = _annotate_gt_11class_bins(g_h1, g_h2, result.bin_df, result.config.genome)
    pr_type_mat, pr_size_mat, pr_wgd_cells = _annotate_gt_11class_bins(p_h1, p_h2, result.bin_df, result.config.genome)

    # Apply M4 filtered overrides onto pr_type_mat when result.config.filter_events is True
    if result.config.filter_events and not result.classification.clone_segments_df.empty:
        chroms_b = result.bin_df["chrom"].to_numpy()
        starts_b = result.bin_df["start"].to_numpy(int)
        ends_b = result.bin_df["end"].to_numpy(int)
        for _, rw in result.classification.clone_segments_df.iterrows():
            if rw["filtered_type"] != rw["raw_type"]:
                c_mask = pred_clones == rw["clone"]
                b_mask = (chroms_b == rw["Chrom"]) & (starts_b >= int(rw["Start"])) & (ends_b <= int(rw["End"]))
                pr_type_mat[np.ix_(b_mask, c_mask)] = rw["filtered_type"]

    event_rows = []
    ten_locus_types = ["DEL", "CNL_LOH", "CNN_LOH", "CNG_LOH", "DUP", "ARM-DEL", "ARM-DUP", "WCL", "WCD", "WGD"]
    f1_per_type = []
    hcbench_acc_per_type = []

    for et in ten_locus_types:
        g_m = gt_type_mat == et
        p_m = pr_type_mat == et
        n_gt = int(np.sum(g_m))
        n_pr = int(np.sum(p_m))
        tp = int(np.sum(g_m & p_m))
        # Also compute exact HCBench GT-region phased CN accuracy (match of full a|b inside GT event bins)
        hcbench_reg_acc = float(np.mean((p_h1[g_m] == g_h1[g_m]) & (p_h2[g_m] == g_h2[g_m]))) if n_gt > 0 else np.nan
        prec = tp / n_pr if n_pr > 0 else (1.0 if n_gt == 0 else 0.0)
        rec = tp / n_gt if n_gt > 0 else np.nan
        f1 = (2 * prec * rec / (prec + rec)) if (n_gt > 0 and (prec + rec) > 0) else (np.nan if n_gt == 0 else 0.0)
        if n_gt > 0:
            f1_per_type.append(f1)
            hcbench_acc_per_type.append(hcbench_reg_acc)
        event_rows.append(
            {
                "Preset": preset_name,
                "Event_Type": et,
                "GT_Bins": n_gt,
                "Pred_Bins": n_pr,
                "HCBench_GT_ACC": hcbench_reg_acc,
                "Precision": prec if n_pr > 0 or n_gt > 0 else np.nan,
                "Recall": rec,
                "F1": f1,
            }
        )

    # Scale-stratified complex hcCNA accuracy (focal <3Mb, medium 3-10Mb, broad >10Mb)
    focal_mask = (gt_type_mat != "NEUTRAL") & (gt_size_mat == "focal")
    medium_mask = (gt_type_mat != "NEUTRAL") & (gt_size_mat == "medium")
    broad_mask = (gt_type_mat != "NEUTRAL") & (gt_size_mat == "broad")
    focal_acc = float(np.mean((p_h1[focal_mask] == g_h1[focal_mask]) & (p_h2[focal_mask] == g_h2[focal_mask]))) if np.any(focal_mask) else np.nan
    medium_acc = float(np.mean((p_h1[medium_mask] == g_h1[medium_mask]) & (p_h2[medium_mask] == g_h2[medium_mask]))) if np.any(medium_mask) else np.nan
    broad_acc = float(np.mean((p_h1[broad_mask] == g_h1[broad_mask]) & (p_h2[broad_mask] == g_h2[broad_mask]))) if np.any(broad_mask) else np.nan

    # 11th class: Mirrored-Subclonal-CNA (HCBench GT-region clone accuracy + Whole-Genome Mirrored Bin F1 & False Mirror Count!)
    mir_gt_df: pd.DataFrame = gt_info["mirrored_subclonal_cnas"]
    chroms_b = result.bin_df["chrom"].to_numpy()
    starts_b = result.bin_df["start"].to_numpy(int)
    ends_b = result.bin_df["end"].to_numpy(int)

    # True mirrored genomic bins (any bin where two GT clones carry exact reciprocal CNs a|b and b|a, a != b)
    gt_mir_bin_mask = np.zeros(len(result.bin_df), dtype=bool)
    mir_hcbench_hits = []
    if not mir_gt_df.empty:
        for _, mrw in mir_gt_df.iterrows():
            bm = (chroms_b == str(mrw["Chromosome"])) & (starts_b >= int(mrw["Start"])) & (ends_b <= int(mrw["End"]))
            gt_mir_bin_mask |= bm
            c1_cells = np.where(gt_clones == str(mrw["Clone1"]))[0]
            c2_cells = np.where(gt_clones == str(mrw["Clone2"]))[0]
            t1a, t1b = map(int, str(mrw["Clone1_CNA"]).split("|"))
            t2a, t2b = map(int, str(mrw["Clone2_CNA"]).split("|"))
            for b in np.where(bm)[0]:
                if len(c1_cells) > 0 and len(c2_cells) > 0:
                    p1a = int(np.bincount(p_h1[b, c1_cells]).argmax())
                    p1b = int(np.bincount(p_h2[b, c1_cells]).argmax())
                    p2a = int(np.bincount(p_h1[b, c2_cells]).argmax())
                    p2b = int(np.bincount(p_h2[b, c2_cells]).argmax())
                    mir_hcbench_hits.append(float(p1a == t1a and p1b == t1b and p2a == t2a and p2b == t2b))

    mir_hcbench_acc = float(np.mean(mir_hcbench_hits)) if mir_hcbench_hits else np.nan

    # Predicted mirrored genomic bins (using filtered mirrors when filter_events=True, else all raw mirrors)
    pred_mir_df = result.classification.mirrored_clones_df
    if result.config.filter_events and not pred_mir_df.empty:
        active_mir_df = pred_mir_df[pred_mir_df["passed_filter"]]
    else:
        active_mir_df = pred_mir_df

    pred_mir_bin_mask = np.zeros(len(result.bin_df), dtype=bool)
    false_mirror_segments = 0
    if not active_mir_df.empty:
        for _, pmr in active_mir_df.iterrows():
            bm = (chroms_b == str(pmr["Chromosome"])) & (starts_b >= int(pmr["Start"])) & (ends_b <= int(pmr["End"]))
            pred_mir_bin_mask |= bm
            if not np.any(gt_mir_bin_mask & bm):
                false_mirror_segments += 1

    mir_tp = int(np.sum(gt_mir_bin_mask & pred_mir_bin_mask))
    mir_gt_n = int(np.sum(gt_mir_bin_mask))
    mir_pr_n = int(np.sum(pred_mir_bin_mask))
    mir_prec = mir_tp / mir_pr_n if mir_pr_n > 0 else (1.0 if mir_gt_n == 0 else 0.0)
    mir_rec = mir_tp / mir_gt_n if mir_gt_n > 0 else np.nan
    mir_f1 = (2 * mir_prec * mir_rec / (mir_prec + mir_rec)) if (mir_gt_n > 0 and (mir_prec + mir_rec) > 0) else (np.nan if mir_gt_n == 0 else 0.0)
    if mir_gt_n > 0:
        f1_per_type.append(mir_f1)
        if not np.isnan(mir_hcbench_acc):
            hcbench_acc_per_type.append(mir_hcbench_acc)

    event_rows.append(
        {
            "Preset": preset_name,
            "Event_Type": "Mirrored-subclonal-CNA",
            "GT_Bins": mir_gt_n,
            "Pred_Bins": mir_pr_n,
            "HCBench_GT_ACC": mir_hcbench_acc,
            "Precision": mir_prec,
            "Recall": mir_rec,
            "F1": mir_f1,
        }
    )

    # --- 5. Global CN Phasing ---
    phasing_metrics = _compute_phasing_errors(
        pred_h1=result.cn.cell_hap1,
        pred_h2=result.cn.cell_hap2,
        gt_h1=g_h1,
        gt_h2=g_h2,
        chroms=chroms_b,
    )

    summary = {
        "Preset": preset_name,
        "hcCNA_ACC": round(hccna_acc, 4),
        "hcCNA_RMSE": round(hccna_rmse, 4),
        "hcCNA_SCC": round(hccna_scc, 4),
        "acCNA_ACC": round(accna_acc, 4),
        "acCNA_RMSE": round(accna_rmse, 4),
        "Gain_F1": round(gain_f1, 4),
        "Loss_F1": round(loss_f1, 4),
        "Neutral_F1": round(neut_f1, 4),
        "Clone_ARI": round(clone_ari, 4),
        "Clone_AMI": round(clone_ami, 4),
        "True_K": true_k,
        "Pred_K": pred_k,
        "GT_UPC": gt_upc,
        "Pred_UPC": pred_upc,
        "Onset_All_ACC": round(onset_acc_all, 4) if not np.isnan(onset_acc_all) else np.nan,
        "Onset_Focal_ACC": round(onset_focal, 4) if not np.isnan(onset_focal) else np.nan,
        "Onset_Broad_ACC": round(onset_broad, 4) if not np.isnan(onset_broad) else np.nan,
        "Focal_hcCNA_ACC": round(focal_acc, 4) if not np.isnan(focal_acc) else np.nan,
        "Medium_hcCNA_ACC": round(medium_acc, 4) if not np.isnan(medium_acc) else np.nan,
        "Broad_hcCNA_ACC": round(broad_acc, 4) if not np.isnan(broad_acc) else np.nan,
        "Macro_11Class_F1": round(float(np.nanmean(f1_per_type)), 4) if f1_per_type else np.nan,
        "Macro_HCBench_Event_ACC": round(float(np.nanmean(hcbench_acc_per_type)), 4) if hcbench_acc_per_type else np.nan,
        "Mirrored_HCBench_ACC": round(mir_hcbench_acc, 4) if not np.isnan(mir_hcbench_acc) else np.nan,
        "Mirrored_F1": round(mir_f1, 4) if not np.isnan(mir_f1) else np.nan,
        "Mirrored_Precision": round(mir_prec, 4),
        "Mirrored_Recall": round(mir_rec, 4) if not np.isnan(mir_rec) else np.nan,
        "False_Mirror_Segments": int(false_mirror_segments),
        "Phasing_GT_Het_Err": round(phasing_metrics["phasing_gt_het_mismatch"], 4),
        "Phasing_Shared_Het_Err": round(phasing_metrics["phasing_shared_het_mismatch"], 4),
        "Phasing_Switch_Err": round(phasing_metrics["phasing_switch_error"], 4),
        "Runtime_s": round(result.elapsed_sec, 2),
        "Peak_Mem_MB": round(result.peak_memory_mb, 1),
    }

    return summary, pd.DataFrame(event_rows)
