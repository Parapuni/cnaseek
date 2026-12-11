"""11-class complex hcCNA event classification (raw HCBench-compatible rules + M4 evidence filter)."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.special import betaln

from .binning import get_centromere_df
from .config import CNASeekConfig


ALL_11_HCCNA_TYPES = (
    "DEL",
    "CNL_LOH",
    "CNN_LOH",
    "CNG_LOH",
    "DUP",
    "ARM-DEL",
    "ARM-DUP",
    "WCL",
    "WCD",
    "WGD",
    "Mirrored-subclonal-CNA",
)


@dataclass
class ClassificationOutput:
    """Dual-mode 11-class complex hcCNA annotations at clone and cell levels."""

    clone_segments_df: pd.DataFrame    # Segment-level clone annotations (raw_type, filtered_type, confidence, qc_flag)
    cell_bins_annotated_df: pd.DataFrame  # Bin-expanded cell event table matching HCBench annotate_segments schema
    mirrored_clones_df: pd.DataFrame   # Clone-pair Mirrored-subclonal-CNA table (raw + M4 filtered)
    event_summary_df: pd.DataFrame     # Counts by (level, size, type, mode)


def _classify_size_bp(length_bp: int, small_bp: int, mid_bp: int) -> str:
    if length_bp < small_bp:
        return "focal"
    if length_bp <= mid_bp:
        return "medium"
    return "broad"


def _base_cnv_type(a: int, b: int) -> str:
    s = a + b
    if a == 1 and b == 1:
        return "NEUTRAL"
    if s == 0:
        return "DEL"
    if s == 1:
        return "CNL_LOH"
    if s == 2 and (a == 0 or b == 0):
        return "CNN_LOH"
    if s > 2 and (a == 0 or b == 0):
        return "CNG_LOH"
    if s > 2 and a > 0 and b > 0:
        return "DUP"
    return "NEUTRAL"


@dataclass
class _ChromosomeArms:
    first_bin: int
    weights: np.ndarray  # Callable base pairs per bin in the whole chromosome, p arm, and q arm.
    cutoffs: np.ndarray
    p_end: int
    q_start: int
    single_arm: bool

    def broad(self, bp: np.ndarray) -> np.ndarray:
        return (self.cutoffs > 0) & (bp >= self.cutoffs)


def _chromosome_arms(chroms, starts, ends, callable_mask, centro_df, threshold):
    arms = {}
    first = 0
    boundaries = np.r_[np.flatnonzero(chroms[1:] != chroms[:-1]) + 1, len(chroms)]
    for stop in boundaries:
        ch = chroms[first]
        lo, hi = starts[first:stop], ends[first:stop]
        if ch in centro_df.index:
            p_end = int(centro_df.loc[ch, "p_arm_end"])
            q_start = int(centro_df.loc[ch, "q_arm_start"])
        else:
            p_end = (int(lo[0]) + int(hi[-1])) // 2
            q_start = p_end + 1

        weights = np.column_stack((
            hi - lo + 1,
            np.maximum(np.minimum(hi, p_end) - lo + 1, 0),
            np.maximum(hi - np.maximum(lo, q_start) + 1, 0),
        ))
        weights *= callable_mask[first:stop, None]
        total, p_bp, q_bp = weights.sum(axis=0)
        arms[ch] = _ChromosomeArms(
            first, weights, threshold * np.array([total, p_bp, q_bp]),
            p_end, q_start, p_bp < 0.15 * total or q_bp == 0,
        )
        first = stop
    return arms


def _event_breadths(a, b, arms, lengths, threshold):
    gain = (a + b > 2) & (a > 0) & (b > 0)
    loss = (a == 0) | (b == 0)
    raw_wgd = lengths[gain].sum() >= threshold * lengths.sum()
    breadths = {}
    for ch, geometry in arms.items():
        rows = slice(geometry.first_bin, geometry.first_bin + len(geometry.weights))
        breadths[ch] = (
            geometry.broad(geometry.weights.T @ gain[rows]),
            geometry.broad(geometry.weights.T @ loss[rows]),
        )
    return raw_wgd, breadths


def _promote_event(base_type, i, j, start, end, geometry, breadth, raw_wgd):
    """Return the arm label, chromosome label, and final raw label for a segment."""
    is_gain = base_type == "DUP"
    broad = breadth[0 if is_gain else 1]
    if base_type == "DEL":
        # A focal homozygous deletion keeps its own label inside a broader loss.
        first = geometry.first_bin
        broad = geometry.broad(geometry.weights[i - first:j - first].sum(axis=0))
    whole, p_arm, q_arm = broad
    covers_arm = (p_arm and start <= geometry.p_end) or (q_arm and end >= geometry.q_start)
    arm_type = ("ARM-DUP" if is_gain else "ARM-DEL") if covers_arm else base_type
    is_whole = (whole if geometry.single_arm else p_arm and q_arm)
    chrom_type = ("WCD" if is_gain else "WCL") if is_whole else arm_type
    return arm_type, chrom_type, "WGD" if raw_wgd and is_gain else chrom_type


def _log_beta_binom_marginal(a_cnt: float, b_cnt: float, alpha: float, beta: float) -> float:
    return float(betaln(a_cnt + alpha, b_cnt + beta) - betaln(alpha, beta))


def _mirror_log_bayes_factor(a1: float, b1: float, a2: float, b2: float, n_bins: int = 1) -> float:
    """
    Constrained log-likelihood ratio (Gaussian approx.) for opposite allelic imbalance directions:
    H1: sign(p1 - 0.5) = -sign(p2 - 0.5), both imbalanced  vs  H0: at least one clone balanced or same side.
    LLR = min(z1^2, z2^2) / 2 when z1, z2 have opposite signs, else -max(...) penalty.
    Effective counts are capped at 40 reads per bin to temper overdispersion / correlated noise.
    """
    cap = 40.0 * max(1, n_bins)

    def _z(a, b):
        n = a + b
        if n <= 0:
            return 0.0
        scale = min(1.0, cap / n)
        return (a - b) * scale / np.sqrt(max(n * scale, 1e-9))

    z1, z2 = _z(a1, b1), _z(a2, b2)
    if z1 * z2 < 0:
        return float(0.5 * min(z1 * z1, z2 * z2))
    return float(-0.5 * min(z1 * z1, z2 * z2))


def _mirror_log_bayes_factor_soft(a1: float, b1: float, a2: float, b2: float) -> float:
    """Legacy soft-Beta version (kept for reference; saturates at large counts)."""
    # H_mirror_1: Clone1 favors A (Beta(3, 1.2)), Clone2 favors B (Beta(1.2, 3))
    ll_m1 = _log_beta_binom_marginal(a1, b1, 3.0, 1.2) + _log_beta_binom_marginal(a2, b2, 1.2, 3.0)
    # H_mirror_2: Clone1 favors B (Beta(1.2, 3)), Clone2 favors A (Beta(3, 1.2))
    ll_m2 = _log_beta_binom_marginal(a1, b1, 1.2, 3.0) + _log_beta_binom_marginal(a2, b2, 3.0, 1.2)
    ll_mirror = np.logaddexp(ll_m1, ll_m2) - np.log(2.0)

    # Nulls: both favor A, both favor B, or one/both balanced (Beta(2, 2) / point 0.5)
    ll_same_a = _log_beta_binom_marginal(a1, b1, 3.0, 1.2) + _log_beta_binom_marginal(a2, b2, 3.0, 1.2)
    ll_same_b = _log_beta_binom_marginal(a1, b1, 1.2, 3.0) + _log_beta_binom_marginal(a2, b2, 1.2, 3.0)
    ll_bal = float(-(a1 + b1 + a2 + b2) * np.log(2.0))
    ll_one_bal_1 = _log_beta_binom_marginal(a1, b1, 2.5, 1.2) - (a2 + b2) * np.log(2.0)
    ll_one_bal_2 = -(a1 + b1) * np.log(2.0) + _log_beta_binom_marginal(a2, b2, 2.5, 1.2)

    nulls = np.array([ll_same_a, ll_same_b, ll_bal, ll_one_bal_1, ll_one_bal_2])
    m_null = float(np.max(nulls))
    ll_null = m_null + float(np.log(np.mean(np.exp(nulls - m_null))))
    return float(ll_mirror - ll_null)


def classify_hccna_events(
    cell_hap1: np.ndarray,
    cell_hap2: np.ndarray,
    clone_hap1: np.ndarray,
    clone_hap2: np.ndarray,
    cell_names: List[str],
    unique_clones: List[str],
    clone_int: np.ndarray,
    clone_ploidy_ambiguous: Dict[str, bool],
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    rdr: np.ndarray,
    phase_conf: np.ndarray,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
) -> ClassificationOutput:
    """
    M4 Dual-Mode 11-Class Complex hcCNA Classifier:
    - Generates exact HCBench-compatible annotations (`raw_type`) AND evidence-calibrated
      annotations (`filtered_type`, `confidence`, `qc_flag`).
    - Filters three major false-positive sources when cfg.filter_events=True:
      (1) Zero/low-SNP false LOH calls (`LOW_SNP_SUPPORT`),
      (2) Non-WGD triploid (2|1) misclassified as WGD by naive >80% DUP breadth (`NON_WGD_BROAD_GAIN`),
      (3) Phase-switch or balanced-collapse false Mirrored-subclonal-CNAs (`LOW_MIRROR_EVIDENCE`).
    - Uses the callability mask to flag predominantly uncallable segments as `UNMAPPABLE`.
    """
    centro_df = get_centromere_df(cfg.genome).set_index("chrom")

    chroms = bin_df["chrom"].to_numpy()
    starts = bin_df["start"].to_numpy(int)
    ends = bin_df["end"].to_numpy(int)
    lengths = ends - starts + 1
    n_bins = len(bin_df)
    n_clones = len(unique_clones)
    callable_bins = np.ones(n_bins, dtype=bool) if callable_mask is None else callable_mask
    arms = _chromosome_arms(chroms, starts, ends, callable_bins, centro_df, cfg.event_breadth_thresh)
    wgd_cutoff = 0.45 * lengths.sum()

    # 1. Clone-level contiguous segment table + evidence metrics
    clone_seg_rows = []

    for g, cname in enumerate(unique_clones):
        mask_c = clone_int == g
        c_A = bin_A[:, mask_c].sum(axis=1)
        c_B = bin_B[:, mask_c].sum(axis=1)
        c_N = c_A + c_B
        c_rdr = rdr[:, mask_c].mean(axis=1)

        a_arr = clone_hap1[:, g]
        b_arr = clone_hap2[:, g]

        raw_wgd, breadths = _event_breadths(a_arr, b_arr, arms, lengths, cfg.event_breadth_thresh)
        true_wgd = raw_wgd and lengths[(a_arr >= 2) & (b_arr >= 2)].sum() >= wgd_cutoff

        # Extract contiguous non-neutral segments per chromosome
        i = 0
        while i < n_bins:
            if a_arr[i] == 1 and b_arr[i] == 1:
                i += 1
                continue
            j = i + 1
            while (
                j < n_bins
                and chroms[j] == chroms[i]
                and a_arr[j] == a_arr[i]
                and b_arr[j] == b_arr[i]
            ):
                j += 1

            ch = str(chroms[i])
            s_bp = int(starts[i])
            e_bp = int(ends[j - 1])
            seg_len = e_bp - s_bp + 1
            a_val, b_val = int(a_arr[i]), int(b_arr[i])
            val_str = f"{a_val}|{b_val}"

            state_type = _base_cnv_type(a_val, b_val)
            base_t, chr_t, raw_t = _promote_event(
                state_type, i, j, s_bp, e_bp, arms[ch], breadths[ch], raw_wgd,
            )
            sz = _classify_size_bp(seg_len, cfg.small_event_bp, cfg.mid_event_bp)
            raw_sz = "broad" if raw_t in ("WGD", "WCD", "WCL") else sz

            # M4 Evidence calibration & QC flag
            snp_reads = float(c_N[i:j].sum())
            p_conf = float(np.mean(phase_conf[i:j]))
            mean_r = float(np.mean(c_rdr[i:j]))

            filt_t = raw_t
            qc_flags = []
            conf = 0.90

            if clone_ploidy_ambiguous.get(cname, False):
                qc_flags.append("PLOIDY_AMBIGUOUS")
                conf = min(conf, 0.65)

            if state_type in ("CNL_LOH", "CNN_LOH", "CNG_LOH"):
                if snp_reads < cfg.min_loh_snp_reads_clone:
                    qc_flags.append("LOW_SNP_SUPPORT")
                    conf = min(conf, 0.30)
                    if cfg.filter_events:
                        filt_t = "UNRESOLVED_LOW_SNP"
                else:
                    # Verify allelic extremity in pooled clone SNP counts
                    maj = max(float(c_A[i:j].sum()), float(c_B[i:j].sum()))
                    allelic_purity = maj / max(snp_reads, 1.0)
                    conf = min(conf, float(np.clip(2.0 * (allelic_purity - 0.5), 0.1, 0.99)))
                    if allelic_purity < 0.72:
                        qc_flags.append("WEAK_LOH_IMBALANCE")
                        if cfg.filter_events:
                            filt_t = "DUP" if (a_val + b_val > 2) else "NEUTRAL"

            if raw_t == "WGD" and not true_wgd:
                qc_flags.append("NON_WGD_BROAD_GAIN")
                conf = min(conf, 0.55)
                if cfg.filter_events:
                    filt_t = chr_t

            if a_val != b_val and p_conf < 0.35:
                qc_flags.append("PHASE_UNCERTAIN")
                conf = min(conf, 0.50)

            if base_t == "DUP" and (j - i) == 1 and mean_r < 1.18:
                qc_flags.append("WEAK_SINGLE_BIN_GAIN")
                conf = min(conf, 0.40)
                if cfg.filter_events:
                    filt_t = "NEUTRAL"

            qc_str = "PASS" if not qc_flags else ";".join(qc_flags)
            if callable_mask is not None and 2 * np.count_nonzero(callable_mask[i:j]) < j - i:
                filt_t = qc_str = "UNMAPPABLE"
            clone_seg_rows.append(
                {
                    "clone": cname,
                    "Chrom": ch,
                    "Start": s_bp,
                    "End": e_bp,
                    "Segment": f"{ch}:{s_bp}-{e_bp}",
                    "n_bins": j - i,
                    "value": val_str,
                    "size": raw_sz,
                    "base_type": base_t,
                    "raw_type": raw_t,
                    "filtered_type": filt_t,
                    "snp_reads": int(round(snp_reads)),
                    "phase_conf": round(p_conf, 4),
                    "confidence": round(float(conf), 4),
                    "qc_flag": qc_str,
                }
            )
            i = j

    clone_segments_df = pd.DataFrame(clone_seg_rows)

    # 2. Cell-level segment summary table (compact segment representation instead of O(bins*cells) Python dicts)
    cell_seg_rows = []
    for c_idx, cell_id in enumerate(cell_names):
        g = int(clone_int[c_idx])
        cname = unique_clones[g]
        a_c = cell_hap1[:, c_idx]
        b_c = cell_hap2[:, c_idx]

        raw_wgd, breadths = _event_breadths(a_c, b_c, arms, lengths, cfg.event_breadth_thresh)

        # Fast vectorized run-length boundary detection per cell!
        diff_break = np.zeros(n_bins, dtype=bool)
        diff_break[0] = True
        if n_bins > 1:
            diff_break[1:] = (
                (chroms[1:] != chroms[:-1])
                | (a_c[1:] != a_c[:-1])
                | (b_c[1:] != b_c[:-1])
            )
        seg_starts_idx = np.where(diff_break)[0]
        seg_ends_idx = np.append(seg_starts_idx[1:], n_bins)

        for i, j in zip(seg_starts_idx, seg_ends_idx):
            a_v, b_v = int(a_c[i]), int(b_c[i])
            if a_v == 1 and b_v == 1:
                continue
            ch = str(chroms[i])
            s_bp, e_bp = int(starts[i]), int(ends[j - 1])
            seg_str = f"{ch}:{s_bp}-{e_bp}"
            sz = _classify_size_bp(e_bp - s_bp + 1, cfg.small_event_bp, cfg.mid_event_bp)
            val_str = f"{a_v}|{b_v}"
            _, _, tp = _promote_event(
                _base_cnv_type(a_v, b_v), i, j, s_bp, e_bp, arms[ch], breadths[ch], raw_wgd,
            )
            if tp in ("WGD", "WCD", "WCL"):
                sz = "broad"
            cell_seg_rows.append(
                {
                    "cell": cell_id,
                    "clone": cname,
                    "Chrom": ch,
                    "Start": s_bp,
                    "End": e_bp,
                    "Segment": seg_str,
                    "size": sz,
                    "value": val_str,
                    "type": tp,
                }
            )

    cell_bins_df = pd.DataFrame(cell_seg_rows)

    # 3. Clone-pair Mirrored-Subclonal-CNA detection (raw + M4 Bayes-factor & phase-stability filter)
    mirror_rows = []
    if n_clones >= 2:
        # Precompute clone pooled allele counts per bin: (n_bins, n_clones)
        cl_A = np.zeros((n_bins, n_clones), dtype=float)
        cl_B = np.zeros((n_bins, n_clones), dtype=float)
        for g in range(n_clones):
            m_g = clone_int == g
            cl_A[:, g] = bin_A[:, m_g].sum(axis=1)
            cl_B[:, g] = bin_B[:, m_g].sum(axis=1)

        for g1 in range(n_clones):
            for g2 in range(g1 + 1, n_clones):
                c1_name, c2_name = unique_clones[g1], unique_clones[g2]
                if c1_name > c2_name:
                    g1_use, g2_use = g2, g1
                    c1_name, c2_name = c2_name, c1_name
                else:
                    g1_use, g2_use = g1, g2

                a1_arr, b1_arr = clone_hap1[:, g1_use], clone_hap2[:, g1_use]
                a2_arr, b2_arr = clone_hap1[:, g2_use], clone_hap2[:, g2_use]
                is_mir = (a1_arr == b2_arr) & (b1_arr == a2_arr) & (a1_arr != b1_arr)

                i = 0
                while i < n_bins:
                    if not is_mir[i]:
                        i += 1
                        continue
                    j = i + 1
                    while (
                        j < n_bins
                        and is_mir[j]
                        and chroms[j] == chroms[i]
                        and a1_arr[j] == a1_arr[i]
                        and b1_arr[j] == b1_arr[i]
                    ):
                        j += 1

                    ch = str(chroms[i])
                    s_bp, e_bp = int(starts[i]), int(ends[j - 1])
                    seg_len = e_bp - s_bp + 1
                    sz = _classify_size_bp(seg_len, cfg.small_event_bp, cfg.mid_event_bp)

                    sum_a1 = float(cl_A[i:j, g1_use].sum())
                    sum_b1 = float(cl_B[i:j, g1_use].sum())
                    sum_a2 = float(cl_A[i:j, g2_use].sum())
                    sum_b2 = float(cl_B[i:j, g2_use].sum())
                    lbf = _mirror_log_bayes_factor(sum_a1, sum_b1, sum_a2, sum_b2, n_bins=j - i)
                    p_conf = float(np.mean(phase_conf[i:j]))

                    passed = (
                        (lbf >= cfg.min_mirror_bf)
                        and ((sum_a1 + sum_b1) >= 6)
                        and ((sum_a2 + sum_b2) >= 6)
                        and (p_conf >= 0.35)
                    )
                    conf_m = float(1.0 / (1.0 + np.exp(-0.5 * (lbf - 2.0)))) * np.clip(p_conf + 0.2, 0.2, 1.0)
                    qc_m = "PASS" if passed else ("PHASE_UNCERTAIN" if p_conf < 0.35 else "LOW_MIRROR_EVIDENCE")

                    mirror_rows.append(
                        {
                            "Chromosome": ch,
                            "Start": s_bp,
                            "End": e_bp,
                            "region": f"{ch}:{s_bp}-{e_bp}",
                            "Segment": f"{ch}:{s_bp}-{e_bp}",
                            "size": sz,
                            "Clone1": c1_name,
                            "Clone2": c2_name,
                            "Clone1_CNA": f"{a1_arr[i]}|{b1_arr[i]}",
                            "Clone2_CNA": f"{a2_arr[i]}|{b2_arr[i]}",
                            "n_bins": j - i,
                            "clone1_snp_reads": int(round(sum_a1 + sum_b1)),
                            "clone2_snp_reads": int(round(sum_a2 + sum_b2)),
                            "log_bf": round(lbf, 3),
                            "phase_conf": round(p_conf, 4),
                            "confidence": round(conf_m, 4),
                            "qc_flag": qc_m,
                            "passed_filter": bool(passed),
                        }
                    )
                    i = j

    mirrored_df = pd.DataFrame(mirror_rows)

    # 4. Summary counts across raw vs filtered modes
    summary_rows = []
    if not clone_segments_df.empty:
        for mode_col, mode_name in [("raw_type", "raw"), ("filtered_type", "filtered")]:
            grp = clone_segments_df.groupby(["size", mode_col]).size().reset_index(name="count")
            for _, r in grp.iterrows():
                summary_rows.append(
                    {"level": "clone_segment", "mode": mode_name, "size": r["size"], "type": r[mode_col], "count": int(r["count"])}
                )
    if not mirrored_df.empty:
        for sz, grp in mirrored_df.groupby("size"):
            summary_rows.append(
                {"level": "clone_pair", "mode": "raw", "size": sz, "type": "Mirrored-subclonal-CNA", "count": len(grp)}
            )
            summary_rows.append(
                {
                    "level": "clone_pair",
                    "mode": "filtered",
                    "size": sz,
                    "type": "Mirrored-subclonal-CNA",
                    "count": int(grp["passed_filter"].sum()),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    return ClassificationOutput(
        clone_segments_df=clone_segments_df,
        cell_bins_annotated_df=cell_bins_df,
        mirrored_clones_df=mirrored_df,
        event_summary_df=summary_df,
    )
