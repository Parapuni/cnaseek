"""Haplotype-specific integer copy number inference (V0 peak rounding & M3 joint ploidy + M2b private scan)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ._parallel import effective_workers, limit_worker_threads, run_bounded_pool
from .config import CNASeekConfig
from .segmentation import Segment, _chromosome_spans, _pelt_weighted_multichannel


@dataclass
class CopyNumberOutput:
    """Clone- and cell-level haplotype-resolved integer copy numbers and ploidy metadata."""

    cell_hap1: np.ndarray              # (n_bins, n_cells) int matrix
    cell_hap2: np.ndarray              # (n_bins, n_cells) int matrix
    clone_hap1: np.ndarray             # (n_bins, n_clones) int matrix
    clone_hap2: np.ndarray             # (n_bins, n_clones) int matrix
    clone_ploidy: Dict[str, float]     # Inferred mean ploidy per clone
    clone_beta: Dict[str, float]       # Single-copy dosage scale beta_g = 1 / ploidy_g
    clone_ploidy_ambiguous: Dict[str, bool]
    callable_mask: Optional[np.ndarray] = None  # (n_bins,) bool array


def _quarter_positive_median(counts: np.ndarray) -> float:
    positive = counts[counts > 0]
    return 0.25 * float(np.median(positive)) if positive.size else np.inf


def compute_callable_bin_mask(
    rdr: np.ndarray,
    raw_counts: Optional[np.ndarray],
    normal_ref_counts: Optional[np.ndarray],
    clone_int: np.ndarray,
    unique_clones: List[str],
    normal_clones: Dict[str, bool],
    cfg: CNASeekConfig,
) -> np.ndarray:
    """Identify bins with depth support from normal cells, a reference, or a tumor clone."""
    normal_groups = np.array([normal_clones.get(name, False) for name in unique_clones], dtype=bool)
    normal_members = normal_groups[clone_int]
    min_rdr = cfg.homdel_normal_min_rdr
    if np.any(normal_members):
        low_normal_depth = rdr[:, normal_members].mean(axis=1) < min_rdr
        if raw_counts is not None:
            normal_raw = raw_counts[:, normal_members].mean(axis=1)
            low_normal_depth &= normal_raw < _quarter_positive_median(normal_raw)
        callable_mask = ~low_normal_depth
        if normal_ref_counts is not None:
            callable_mask &= normal_ref_counts > 0
        return callable_mask

    callable_mask = np.zeros(rdr.shape[0], dtype=bool)
    if normal_ref_counts is not None:
        callable_mask |= (
            (normal_ref_counts > 0) & (normal_ref_counts >= _quarter_positive_median(normal_ref_counts))
        )
    for g in range(len(unique_clones)):
        members = clone_int == g
        if np.any(members):
            callable_mask |= rdr[:, members].mean(axis=1) >= min_rdr
    if normal_ref_counts is not None:
        callable_mask &= normal_ref_counts > 0
    return callable_mask


def refine_clonal_homdels(
    c_rdr: np.ndarray,
    c_A: np.ndarray,
    c_B: np.ndarray,
    c_raw: Optional[np.ndarray],
    ploidy: float,
    chroms: np.ndarray,
    callable_mask: np.ndarray,
    cfg: CNASeekConfig,
) -> np.ndarray:
    """Return validated homozygous-deletion bins for one clone at its fixed ploidy."""
    ploidy = max(1.0, ploidy)
    rdr_threshold = min(cfg.homdel_rdr_thresh, 0.35 / ploidy)
    min_bins = 1 if cfg.bin_size > 250_000 else max(2, cfg.homdel_min_bins)
    if c_raw is None:
        min_bins = max(min_bins, 3)
    candidates = callable_mask & (c_rdr <= rdr_threshold)
    validated = np.zeros_like(callable_mask)
    if not np.any(candidates):
        return validated

    snp_counts = c_A + c_B
    one_copy_reads_per_bin = 0.0 if c_raw is None else float(np.median(c_raw[callable_mask])) / ploidy
    chrom_breaks = np.flatnonzero(chroms[1:] != chroms[:-1]) + 1
    chrom_edges = np.r_[0, chrom_breaks, len(c_rdr)]
    for lo, hi in zip(chrom_edges[:-1], chrom_edges[1:]):
        run_edges = lo + np.flatnonzero(np.diff(np.r_[False, candidates[lo:hi], False]))
        if not run_edges.size:
            continue
        median_snp_reads = float(np.median(snp_counts[lo:hi]))
        for s, e in zip(run_edges[::2], run_edges[1::2]):
            length = e - s
            if length < min_bins:
                continue
            obs_snp = float(snp_counts[s:e].sum())
            if median_snp_reads > 0 and obs_snp > max(3.0, 0.18 * length * median_snp_reads / ploidy):
                continue

            if c_raw is None:
                if float(c_rdr[s:e].mean()) > 0.5 * rdr_threshold:
                    continue
                flanks = [b for b in (s - 1, e) if lo <= b < hi and callable_mask[b]]
                if not flanks or float(c_rdr[flanks].min()) < 0.5 / ploidy:
                    continue
            else:
                expected = length * one_copy_reads_per_bin
                observed = float(c_raw[s:e].sum())
                if expected <= 0 or expected < cfg.homdel_min_expected_1copy_reads or observed > 0.12 * expected:
                    continue
                mu0 = max(0.25, 0.015 * expected)
                dispersion = 3.0 * length / (1.0 + 0.35 * min(length - 1, 8))
                # The terms in the NB log likelihood depending only on observed reads and dispersion cancel.
                log_ratio = np.log1p(expected / dispersion) - np.log1p(mu0 / dispersion)
                llr = (dispersion + observed) * log_ratio + observed * np.log(mu0 / expected)
                if llr < cfg.homdel_min_nb_llr:
                    continue
            validated[s:e] = True
    return validated


def _callable_segment_bins(segments: List[Segment], callable_mask: np.ndarray) -> List[np.ndarray]:
    return [
        seg.start_bin + np.flatnonzero(callable_mask[seg.start_bin:seg.end_bin])
        for seg in segments
    ]


def _write_segment_states(
    segments: List[Segment],
    callable_mask: np.ndarray,
    seg_len: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    out_a: np.ndarray,
    out_b: np.ndarray,
) -> None:
    has_callable = seg_len > 0
    nonzero = (seg_a + seg_b) > 0
    flank_indices = np.flatnonzero(has_callable & nonzero)
    for i, seg in enumerate(segments):
        s, e = seg.start_bin, seg.end_bin
        out_a[s:e], out_b[s:e] = seg_a[i], seg_b[i]
        if has_callable[i] and (nonzero[i] or seg_len[i] == e - s):
            continue

        # Uncallable bins can inherit a flanking state with positive copy number on the same chromosome.
        flank = min(
            (j for j in flank_indices if segments[j].chrom == seg.chrom),
            key=lambda j: max(s - segments[j].end_bin, segments[j].start_bin - e),
            default=None,
        )
        missing = s + np.flatnonzero(~callable_mask[s:e])
        out_a[missing] = 1 if flank is None else seg_a[flank]
        out_b[missing] = 1 if flank is None else seg_b[flank]


def _estimate_beta_v0(dosages: np.ndarray, mode: str = "leftmost") -> float:
    """
    Original CNASeek Step 7b baseline estimation:
    Finds histogram modes of pooled allele dosages and picks leftmost (or highest) peak.
    """
    vals = dosages[np.isfinite(dosages) & (dosages > 0.02) & (dosages < 2.2)]
    if len(vals) < 10:
        return 0.5

    hist, edges = np.histogram(vals, bins=66, range=(0.0, 2.2), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Light 3-bin smoothing over full range (no boundary truncation artifact)
    smooth = np.convolve(hist, np.array([0.25, 0.5, 0.25]), mode="same")
    peaks, _ = find_peaks(smooth, height=0.15 * np.max(smooth), distance=3)
    # Exclude near-zero homozygous deletion / LOH noise peak (< 0.20)
    peaks = np.array([p for p in peaks if centers[p] >= 0.20], dtype=int)

    if len(peaks) == 0:
        valid_c = np.where(centers >= 0.20)[0]
        best_c = valid_c[int(np.argmax(smooth[valid_c]))]
        return float(np.clip(centers[best_c], 0.20, 1.0))

    if mode == "highest":
        best_p = peaks[int(np.argmax(smooth[peaks]))]
    else:
        # Default V0: leftmost detected single-copy peak
        best_p = peaks[0]

    return float(np.clip(centers[best_p], 0.20, 1.0))


def _round_v0_segment_states(
    phi1: np.ndarray,
    phi2: np.ndarray,
    beta: float,
    seg_bins: List[np.ndarray],
    max_cn: int,
) -> Tuple[np.ndarray, np.ndarray]:
    a = np.zeros(len(seg_bins), dtype=int)
    b = np.zeros(len(seg_bins), dtype=int)
    for i, bins in enumerate(seg_bins):
        if bins.size:
            a[i] = int(np.clip(np.round(phi1[bins].mean() / beta), 0, max_cn))
            b[i] = int(np.clip(np.round(phi2[bins].mean() / beta), 0, max_cn))
    return a, b


def call_copy_numbers_v0(
    phi1: np.ndarray,
    phi2: np.ndarray,
    segments: List[Segment],
    clone_ids: np.ndarray,
    clone_int: np.ndarray,
    unique_clones: List[str],
    normal_cells: np.ndarray,
    normal_clones: Dict[str, bool],
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
) -> CopyNumberOutput:
    """
    Original CNASeek Step 7b-c (Eq. 17-18):
    - beta = 0.5 for normal cells/clones; histogram peak (default leftmost) for aneuploid.
    - Segment mean dosage divided by beta and rounded to integer CN.
    """
    n_bins, n_cells = phi1.shape
    n_clones = len(unique_clones)
    callable_bins = np.ones(n_bins, dtype=bool) if callable_mask is None else callable_mask
    seg_bins = _callable_segment_bins(segments, callable_bins)
    seg_len = np.array([bins.size for bins in seg_bins])

    clone_hap1 = np.ones((n_bins, n_clones), dtype=int)
    clone_hap2 = np.ones((n_bins, n_clones), dtype=int)
    clone_ploidy: Dict[str, float] = {}
    clone_beta: Dict[str, float] = {}
    clone_ambig: Dict[str, bool] = {}

    for g, cname in enumerate(unique_clones):
        mask = clone_int == g
        c_phi1 = phi1[:, mask].mean(axis=1)
        c_phi2 = phi2[:, mask].mean(axis=1)
        if normal_clones.get(cname, False):
            beta = 0.5
        else:
            dosages = np.concatenate([c_phi1[callable_bins], c_phi2[callable_bins]])
            beta = _estimate_beta_v0(dosages, mode=cfg.v0_peak_mode)
        clone_beta[cname] = beta
        clone_ploidy[cname] = 1.0 / beta
        clone_ambig[cname] = False

        a, b = _round_v0_segment_states(c_phi1, c_phi2, beta, seg_bins, cfg.max_cn)
        _write_segment_states(segments, callable_bins, seg_len, a, b, clone_hap1[:, g], clone_hap2[:, g])

    cell_hap1 = np.ones((n_bins, n_cells), dtype=int)
    cell_hap2 = np.ones((n_bins, n_cells), dtype=int)
    for c in range(n_cells):
        g = int(clone_int[c])
        cname = unique_clones[g]
        if normal_cells[c] or normal_clones.get(cname, False):
            beta_c = 0.5
        elif cfg.cluster_first:
            # When M1 clone pooling is active, use clone-level baseline beta_g rather than noisy single-cell histogram
            beta_c = clone_beta[cname]
        else:
            dosages = np.concatenate([phi1[callable_bins, c], phi2[callable_bins, c]])
            beta_c = _estimate_beta_v0(dosages, mode=cfg.v0_peak_mode)
        a, b = _round_v0_segment_states(phi1[:, c], phi2[:, c], beta_c, seg_bins, cfg.max_cn)
        _write_segment_states(segments, callable_bins, seg_len, a, b, cell_hap1[:, c], cell_hap2[:, c])

    return CopyNumberOutput(
        cell_hap1=cell_hap1,
        cell_hap2=cell_hap2,
        clone_hap1=clone_hap1,
        clone_hap2=clone_hap2,
        clone_ploidy=clone_ploidy,
        clone_beta=clone_beta,
        clone_ploidy_ambiguous=clone_ambig,
        callable_mask=callable_mask,
    )


def _build_state_table(max_cn: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all integer haplotype states (a, b) with 0 <= a, b <= max_cn and a + b <= max(max_cn, 12)."""
    pairs = []
    cap_sum = max(max_cn + 2, 12)
    for a in range(max_cn + 1):
        for b in range(max_cn + 1):
            if a + b <= cap_sum:
                pairs.append((a, b))
    arr = np.array(pairs, dtype=int)
    a_vec = arr[:, 0]
    b_vec = arr[:, 1]
    t_vec = a_vec + b_vec
    eps = 0.012  # Per-read sequencing / mapping error rate (invariant across 1|0, 2|0, 3|0!)
    raw_f = np.where(t_vec > 0, b_vec / np.maximum(t_vec, 1), 0.5)
    p_vec = (1.0 - 2.0 * eps) * raw_f + eps
    return a_vec, b_vec, t_vec, p_vec


def _infer_clone_joint_ploidy_and_cn(
    seg_rdr: np.ndarray,
    seg_A: np.ndarray,
    seg_B: np.ndarray,
    seg_len: np.ndarray,
    sigma_rdr: float,
    is_normal: bool,
    raw_lib_ratio: float,
    cfg: CNASeekConfig,
    state_table: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """
    M3 Multi-Candidate Ploidy & Integer Copy Number Joint Solver:
    Evaluates candidate mean ploidies P in [min_ploidy, max_ploidy] jointly across all segments
    using RDR Gaussian likelihood + overdispersion-adjusted allelic Binomial likelihood +
    genome-wide RDR normalization self-consistency!
    """
    a_vec, b_vec, t_vec, p_vec = state_table
    log_p = np.log(p_vec)
    log_1mp = np.log(1.0 - p_vec)
    # Mild biological tie-break prior: when SNP counts are 0 (SNP desert), prefer balanced states
    # (e.g. 1|1 over 0|2!) instead of arbitrary lexicographic order!
    state_prior = -0.02 * np.abs(a_vec - b_vec) - 0.005 * (np.abs(a_vec - 1) + np.abs(b_vec - 1))

    total_bins = float(np.sum(seg_len))
    seg_w = seg_len / max(total_bins, 1.0)
    eff_len = seg_len / (1.0 + 0.20 * np.minimum(seg_len, 20.0))

    # Conditional on SNP depth N_seg, allelic reads (A, B) are NOT correlated by WGA coverage waves
    # (local amplification bias cancels out in B / (A + B)!). Use 0.55x overdispersion scaling for
    # multi-SNP reads with a soft cap so 500-bin chromosomes tolerate minor ~1.5% mapping bias.
    N_seg = seg_A + seg_B
    n_cap = np.minimum(0.55 * N_seg, 750.0 + 2.0 * seg_len)
    eff_scale = np.where(N_seg > 0, n_cap / np.maximum(N_seg, 1.0), 0.0)
    A_eff = seg_A * eff_scale
    B_eff = seg_B * eff_scale

    # Precompute allelic log-likelihood matrix: shape (n_segs, n_states)
    # Subtract null max per segment for numerical stability
    p_hat = np.clip(np.where(N_seg > 0, seg_B / np.maximum(N_seg, 1.0), 0.5), 0.012, 0.988)
    ll_baf_null = A_eff * np.log(1.0 - p_hat) + B_eff * np.log(p_hat)
    ll_baf = (A_eff[:, None] * log_1mp[None, :] + B_eff[:, None] * log_p[None, :]) - ll_baf_null[:, None]

    if is_normal:
        P_grid = np.array([2.0])
    else:
        # Fine grid of candidate mean ploidies + exact candidates implied by dominant segment RDR modes
        P_grid = np.linspace(cfg.min_ploidy, cfg.max_ploidy, 209)
        top_segs = np.argsort(-seg_len)[:5]
        extra_P = []
        for s_idx in top_segs:
            xr = float(seg_rdr[s_idx])
            if xr > 0.25:
                for int_t in range(1, 7):
                    cand_p = int_t / xr
                    if cfg.min_ploidy <= cand_p <= cfg.max_ploidy:
                        extra_P.append(cand_p)
        if extra_P:
            P_grid = np.unique(np.concatenate([P_grid, np.array(extra_P)]))

    var_seg = max(sigma_rdr ** 2, 0.005)
    best_score = -float("inf")
    best_P = 2.0
    best_states = np.zeros(len(seg_len), dtype=int)
    scores_by_P = np.zeros(len(P_grid), dtype=float)

    for idx_p, P in enumerate(P_grid):
        # Measure RDR fit in copy-number units |P * seg_rdr - t|^2 / (4 * var_seg)!
        # False ploidy doubling multiplies WGA noise squared-error by 4x automatically,
        # whereas true WGD with odd post-WGD states (3|2, 2|1) avoids 0.5^2 = 0.25 half-integer crash + BAF crash!
        cn_resid_sq = (P * seg_rdr[:, None] - t_vec[None, :]) ** 2
        ll_rdr = -0.5 * eff_len[:, None] * cn_resid_sq / (4.0 * var_seg)

        total_ll_mat = ll_rdr + ll_baf + state_prior[None, :]  # (n_segs, n_states)
        st_idx = np.argmax(total_ll_mat, axis=1)
        seg_best_ll = total_ll_mat[np.arange(len(seg_len)), st_idx]

        # Self-consistency: since RDR has genome-wide mean ~1.0, mean inferred total CN must match P!
        mean_inferred_cn = float(np.sum(seg_w * t_vec[st_idx]))
        consistency_pen = -30.0 * len(seg_len) * ((mean_inferred_cn - P) / P) ** 2

        # Tiny tie-break parsimony only when noiseless balanced states have 0 residual
        use_lib = cfg.use_library_size_prior and raw_lib_ratio > 0
        parsimony_pen = 0.0 if use_lib else -0.02 * float(np.sum(eff_len)) * max(0.0, P - 2.0)

        # Optional library-size prior (OFF by default for strict normalized RDR+BAF fairness).
        # In HCDSIM (and plate protocols with fixed per-genome coverage) reads scale with DNA content.
        lib_pen = 0.0
        if use_lib:
            expected_P_from_lib = 2.0 * raw_lib_ratio
            lib_pen = -0.5 * float(np.sum(eff_len)) * ((P - expected_P_from_lib) / expected_P_from_lib) ** 2

        score = float(np.sum(seg_best_ll)) + consistency_pen + parsimony_pen + lib_pen
        scores_by_P[idx_p] = score
        if score > best_score:
            best_score = score
            best_P = float(P)
            best_states = st_idx

    # Check balanced ploidy ambiguity: e.g. is 2*P or 0.5*P nearly identical in data likelihood (ignoring parsimony)?
    ambiguous = False
    if not is_normal and len(P_grid) > 1:
        # Check if all segments are balanced (a == b) so doubling/halving gives identical RDR & BAF fit
        a_sel = a_vec[best_states]
        b_sel = b_vec[best_states]
        frac_balanced = float(np.sum(seg_w * (a_sel == b_sel)))
        # Check if nearly all genome bins are balanced (a == b) so doubling/halving gives identical RDR & BAF fit
        frac_even = float(np.sum(seg_w * (((a_sel + b_sel) % 2) == 0)))
        if frac_balanced > 0.94 and frac_even > 0.94:
            ambiguous = True
            # If the clone has a completely flat RDR profile across the genome (pure 2|2 WGD with 0 focal steps!)
            # AND internal normal reference cells confirm ~2x DNA library size, resolve flat WGD scale!
            rdr_spread = float(np.sqrt(np.sum(seg_w * (seg_rdr - 1.0) ** 2)))
            if rdr_spread < 0.14 and raw_lib_ratio > 1.55:
                mult = max(2, int(np.round(raw_lib_ratio)))
                wgd_idx = np.where((a_vec == mult) & (b_vec == mult))[0]
                if len(wgd_idx) > 0:
                    best_states = np.full(len(seg_len), int(wgd_idx[0]), dtype=int)
                    best_P = float(2 * mult)

    return a_vec[best_states], b_vec[best_states], best_P, ambiguous


def _scan_cell_private_cnas(
    cell_rdr: np.ndarray,
    cell_A: np.ndarray,
    cell_B: np.ndarray,
    clone_a: np.ndarray,
    clone_b: np.ndarray,
    ploidy: float,
    chrom_spans: List[Tuple[int, int]],
    state_table: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    M2b High-Threshold Single-Cell Residual Scan for Cell-Private CNAs:
    Starts from the clean parent clone profile (clone_a, clone_b), runs fast 1D PELT on the
    cell-minus-clone standardized RDR & BAF residuals per chromosome, and overrides a span ONLY
    when a private integer state (a', b') improves joint log-likelihood over (clone_a, clone_b)
    by >= cfg.private_bic_penalty!
    """
    out_a = clone_a.copy()
    out_b = clone_b.copy()
    n_bins = len(cell_rdr)

    a_vec, b_vec, t_vec, p_vec = state_table
    log_p = np.log(p_vec)
    log_1mp = np.log(1.0 - p_vec)
    # Mild biological tie-break prior: when SNP counts are 0 (SNP desert), prefer balanced states
    # (e.g. 1|1 over 0|2!) instead of arbitrary lexicographic order!
    state_prior = -0.02 * np.abs(a_vec - b_vec) - 0.005 * (np.abs(a_vec - 1) + np.abs(b_vec - 1))

    exp_rdr = (clone_a + clone_b).astype(float) / ploidy
    res_rdr = cell_rdr - exp_rdr

    # Robust multi-lag single-cell RDR noise variance (accounts for 0.5-1.5 Mb WGA spatial correlation)
    var_lags = []
    for lag in (1, 5, 12):
        if len(res_rdr) > lag + 5:
            dl = res_rdr[lag:] - res_rdr[:-lag]
            if callable_mask is not None:
                dl = dl[callable_mask[lag:] & callable_mask[:-lag]]
            if not dl.size:
                continue
            mad_l = float(np.median(np.abs(dl - np.median(dl)))) * 1.4826 / np.sqrt(2.0)
            var_lags.append(mad_l ** 2)
    raw_var = max(var_lags + [0.04])
    corr_inf = max(1.0, raw_var / max(var_lags[0] if var_lags else raw_var, 1e-4))
    var_r = raw_var * min(3.0, corr_inf)

    N_cell = cell_A + cell_B
    exp_p = np.where((clone_a + clone_b) > 0, (1.0 - 0.024) * (clone_b / np.maximum(clone_a + clone_b, 1)) + 0.012, 0.5)
    obs_p = np.where(N_cell > 0, cell_B / np.maximum(N_cell, 1.0), exp_p)
    res_baf = obs_p - exp_p

    X_res = np.column_stack([res_rdr, res_baf])
    W_res = np.column_stack([np.full(n_bins, 1.0 / var_r), N_cell / 0.25])
    if callable_mask is not None:
        res_rdr[~callable_mask] = 0.0
        N_cell[~callable_mask] = 0
        W_res[~callable_mask] = 0.0

    w_min = max(2, cfg.private_min_bins)
    kernel = np.ones(w_min, dtype=float)
    for i, j in chrom_spans:
        m = j - i
        if m >= cfg.private_min_bins * 2:
            # Fast O(m) vectorized max-window excursion pre-screen: skip PELT on quiet chromosomes
            r_sub = res_rdr[i:j]
            win_r_z2 = (np.convolve(r_sub, kernel, mode="valid") ** 2) / (w_min * var_r)
            b_num = np.convolve(N_cell[i:j] * res_baf[i:j], kernel, mode="valid")
            b_den = np.maximum(np.convolve(N_cell[i:j], kernel, mode="valid") * 0.25, 1.0)
            win_b_z2 = (b_num ** 2) / b_den
            if float(np.max(win_r_z2 + win_b_z2)) < 0.65 * cfg.private_bic_penalty:
                continue

            pen = cfg.private_bic_penalty * 1.8
            cand_segs = _pelt_weighted_multichannel(
                X_res[i:j], W_res[i:j], penalty=pen, min_seg_len=cfg.private_min_bins, max_cands=55
            )
            # Only inspect chromosomes where PELT actually detected a residual jump (len > 1)
            # OR where whole-chromosome residual is massive!
            for s_rel, e_rel in cand_segs:
                s, e = i + s_rel, i + e_rel
                L = e - s
                bins = slice(s, e)
                if callable_mask is not None:
                    bins = s + np.flatnonzero(callable_mask[s:e])
                    if 2 * bins.size < L:
                        continue
                    L = bins.size
                if L < cfg.private_min_bins:
                    continue
                # Quick filter: skip segments whose mean RDR & BAF residuals are tiny
                mean_dr = float(np.mean(res_rdr[bins]))
                tot_n = float(np.sum(N_cell[bins]))
                if abs(mean_dr) * ploidy < 0.55 and tot_n < 6:
                    continue

                # Evaluate joint log-likelihood of all integer states vs clone mode state on [s, e)
                c_a = int(np.bincount(clone_a[bins]).argmax())
                c_b = int(np.bincount(clone_b[bins]).argmax())
                # Account for mild spatial autocorrelation in single-cell read counts
                eff_L = L / (1.0 + 0.15 * min(L, 15))
                mean_x = float(np.mean(cell_rdr[bins]))
                sum_A = float(np.sum(cell_A[bins])) * 0.75
                sum_B = float(np.sum(cell_B[bins])) * 0.75

                ll_r_all = -0.5 * eff_L * ((mean_x - t_vec / ploidy) ** 2) / var_r
                ll_b_all = sum_A * log_1mp + sum_B * log_p
                ll_tot = ll_r_all + ll_b_all + state_prior

                base_mask = (a_vec == c_a) & (b_vec == c_b)
                if not np.any(base_mask):
                    continue
                ll_base = float(ll_tot[np.where(base_mask)[0][0]])
                best_st = int(np.argmax(ll_tot))
                ll_best = float(ll_tot[best_st])

                # Require strict BIC gain over parent clone state to prevent false fragmentation
                req_gain = cfg.private_bic_penalty + 1.5 * np.log(max(10.0, float(m)))
                if (ll_best - ll_base) >= req_gain and (a_vec[best_st] != c_a or b_vec[best_st] != c_b):
                    out_a[bins] = int(a_vec[best_st])
                    out_b[bins] = int(b_vec[best_st])
    return out_a, out_b


def _init_private_scan_worker(clone_hap1, clone_hap2, clone_ploidy, chrom_spans, state_table,
                              cfg, callable_mask):
    global _private_scan_context
    limit_worker_threads()
    _private_scan_context = (clone_hap1, clone_hap2, clone_ploidy, chrom_spans, state_table,
                             cfg, callable_mask)


def _scan_private_chunk(task):
    indices, clone_indices, rdr, bin_A, bin_B = task
    hap1, hap2, ploidy, spans, states, cfg, mask = _private_scan_context
    return [
        (cell, *_scan_cell_private_cnas(rdr[:, k], bin_A[:, k], bin_B[:, k], hap1[:, g], hap2[:, g],
                                       ploidy[g], spans, states, cfg, mask))
        for k, (cell, g) in enumerate(zip(indices, clone_indices))
    ]


def scan_cells_private_cnas(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    clone_hap1: np.ndarray,
    clone_hap2: np.ndarray,
    clone_int: np.ndarray,
    unique_clones: List[str],
    normal_clones: Dict[str, bool],
    clone_ploidy: Dict[str, float],
    bin_df: pd.DataFrame,
    state_table: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
    *,
    min_parallel_cells: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inherit each clone profile and scan cells belonging to tumor clones."""
    cell_hap1 = clone_hap1[:, clone_int]
    cell_hap2 = clone_hap2[:, clone_int]
    eligible = [c for c in range(rdr.shape[1]) if not normal_clones.get(unique_clones[int(clone_int[c])], False)]
    if not eligible:
        return cell_hap1, cell_hap2

    spans = _chromosome_spans(bin_df["chrom"].to_numpy())
    ploidy = np.array([clone_ploidy[name] for name in unique_clones])
    # With at least two cells per task (except the tail), this is the maximum chunk count.
    workers = 1
    if cfg.n_jobs != 1 and len(eligible) >= min_parallel_cells:
        workers = effective_workers(cfg.n_jobs, (len(eligible) + 1) // 2)
    if workers <= 1:
        for c in eligible:
            g = int(clone_int[c])
            cell_hap1[:, c], cell_hap2[:, c] = _scan_cell_private_cnas(
                rdr[:, c], bin_A[:, c], bin_B[:, c], clone_hap1[:, g], clone_hap2[:, g],
                ploidy[g], spans, state_table, cfg, callable_mask,
            )
        return cell_hap1, cell_hap2

    chunk_size = max(2, (len(eligible) + 2 * workers - 1) // (2 * workers))

    def chunks():
        for start in range(0, len(eligible), chunk_size):
            indices = eligible[start:start + chunk_size]
            yield indices, clone_int[indices], rdr[:, indices], bin_A[:, indices], bin_B[:, indices]

    for _, profiles in run_bounded_pool(
        "M2b private scan", chunks(), _scan_private_chunk, max_workers=workers,
        initializer=_init_private_scan_worker,
        initargs=(clone_hap1, clone_hap2, ploidy, spans, state_table, cfg, callable_mask),
    ):
        for c, pa, pb in profiles:
            cell_hap1[:, c] = pa
            cell_hap2[:, c] = pb
    return cell_hap1, cell_hap2


def call_copy_numbers_m3(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    raw_counts: Optional[np.ndarray],
    segments: List[Segment],
    clone_ids: np.ndarray,
    clone_int: np.ndarray,
    unique_clones: List[str],
    normal_cells: np.ndarray,
    normal_clones: Dict[str, bool],
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
    normal_ref_counts: Optional[np.ndarray] = None,
) -> CopyNumberOutput:
    """
    M3 Joint Ploidy & Integer Copy Number Caller (+ optional M2b Single-Cell Private Scan):
    1. Pools RDR and oriented allele counts per clone across all segments.
    2. Jointly optimizes clone ploidy P_g = 1/beta_g and integer haplotype states (a, b) using
       both RDR step spacing, allelic Binomial likelihood, and genome-wide normalization consistency.
    3. Propagates clean clone profiles to cells and optionally scans single-cell residuals for
       high-confidence cell-private CNAs.
    """
    n_bins = rdr.shape[0]
    n_clones = len(unique_clones)
    n_segs = len(segments)
    state_table = _build_state_table(cfg.max_cn)
    callable_mask = compute_callable_bin_mask(
        rdr, raw_counts, normal_ref_counts, clone_int, unique_clones, normal_clones, cfg
    )
    seg_bins = _callable_segment_bins(segments, callable_mask)
    seg_len = np.array([bins.size for bins in seg_bins])
    has_callable = seg_len > 0
    callable_segments = [bins for bins in seg_bins if bins.size]
    chroms = bin_df["chrom"].to_numpy()
    private_mask = None if callable_mask.all() else callable_mask

    clone_hap1 = np.ones((n_bins, n_clones), dtype=int)
    clone_hap2 = np.ones((n_bins, n_clones), dtype=int)
    clone_ploidy: Dict[str, float] = {}
    clone_beta: Dict[str, float] = {}
    clone_ambig: Dict[str, bool] = {}

    # Compute mean raw library size of normal cells if raw_counts available
    norm_lib_mean = 0.0
    if raw_counts is not None and np.any(normal_cells):
        norm_lib_mean = float(np.mean(np.sum(raw_counts[:, normal_cells], axis=0)))

    for g, cname in enumerate(unique_clones):
        mask = clone_int == g
        c_rdr = rdr[:, mask].mean(axis=1)
        c_A = bin_A[:, mask].sum(axis=1)
        c_B = bin_B[:, mask].sum(axis=1)

        var_lags = []
        for lag in (1, 5, 15):
            if len(c_rdr) > lag + 5:
                valid = callable_mask[lag:] & callable_mask[:-lag]
                dl = (c_rdr[lag:] - c_rdr[:-lag])[valid]
                if not dl.size:
                    continue
                mad_l = float(np.median(np.abs(dl - np.median(dl)))) * 1.4826 / np.sqrt(2.0)
                var_lags.append(mad_l)
        sigma_rdr = max(var_lags + [0.06])

        seg_rdr = np.array([c_rdr[bins].mean() for bins in callable_segments])
        seg_A = np.array([c_A[bins].sum() for bins in callable_segments])
        seg_B = np.array([c_B[bins].sum() for bins in callable_segments])

        raw_ratio = 0.0
        if raw_counts is not None and norm_lib_mean > 0:
            raw_ratio = float(np.mean(np.sum(raw_counts[:, mask], axis=0))) / norm_lib_mean

        is_norm = normal_clones.get(cname, False)
        seg_a = np.zeros(n_segs, dtype=int)
        seg_b = np.zeros(n_segs, dtype=int)
        P_best, ambig = 2.0, False
        if callable_segments:
            seg_a[has_callable], seg_b[has_callable], P_best, ambig = _infer_clone_joint_ploidy_and_cn(
                seg_rdr=seg_rdr,
                seg_A=seg_A,
                seg_B=seg_B,
                seg_len=seg_len[has_callable],
                sigma_rdr=sigma_rdr,
                is_normal=is_norm,
                raw_lib_ratio=raw_ratio,
                cfg=cfg,
                state_table=state_table,
            )

        clone_ploidy[cname] = P_best
        clone_beta[cname] = 1.0 / P_best
        clone_ambig[cname] = ambig

        _write_segment_states(segments, callable_mask, seg_len, seg_a, seg_b, clone_hap1[:, g], clone_hap2[:, g])
        if cfg.detect_clonal_homdel and not is_norm:
            c_raw = raw_counts[:, mask].sum(axis=1) if raw_counts is not None else None
            deleted = refine_clonal_homdels(c_rdr, c_A, c_B, c_raw, P_best, chroms, callable_mask, cfg)
            clone_hap1[deleted, g] = 0
            clone_hap2[deleted, g] = 0

    if cfg.scan_cell_private:
        cell_hap1, cell_hap2 = scan_cells_private_cnas(
            rdr, bin_A, bin_B, clone_hap1, clone_hap2, clone_int, unique_clones, normal_clones,
            clone_ploidy, bin_df, state_table, cfg, private_mask,
        )
    else:
        cell_hap1 = clone_hap1[:, clone_int]
        cell_hap2 = clone_hap2[:, clone_int]

    return CopyNumberOutput(
        cell_hap1=cell_hap1,
        cell_hap2=cell_hap2,
        clone_hap1=clone_hap1,
        clone_hap2=clone_hap2,
        clone_ploidy=clone_ploidy,
        clone_beta=clone_beta,
        clone_ploidy_ambiguous=clone_ambig,
        callable_mask=callable_mask,
    )
