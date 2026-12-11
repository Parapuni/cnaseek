"""Haplotype-specific integer copy number inference (V0 peak rounding & M3 joint ploidy + M2b private scan)."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ._parallel import effective_workers, limit_worker_threads, run_bounded_pool
from .config import CNASeekConfig
from ._ploidy_tree import PloidyMode, _resolve_tree_coherent_ploidies
from .segmentation import (
    Segment, _chromosome_spans, _pelt_weighted_multichannel,
    estimate_spatial_rdr_covariance, segment_mean_variance,
)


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


def _rdr_log_likelihood(
    seg_rdr: np.ndarray, totals: np.ndarray, ploidy: float, variance: np.ndarray,
) -> np.ndarray:
    """Gaussian relative log likelihood in normalized RDR units."""
    return -0.5 * (seg_rdr[:, None] - totals[None, :] / ploidy)**2 / variance[:, None]


def _rank_ploidy_modes(modes: list[PloidyMode]) -> list[PloidyMode]:
    return sorted(modes, key=lambda m: (round(m.score, 9), m.tie_break), reverse=True)


def _segment_baf_log_likelihood(seg_A, seg_B, seg_mb, p_vec):
    n_snp = seg_A + seg_B
    n_cap = np.minimum(0.55 * n_snp, 30.0 + 45.0 * seg_mb)
    eff_scale = n_cap / np.maximum(n_snp, 1.0)
    a_eff, b_eff = seg_A * eff_scale, seg_B * eff_scale
    p_hat = np.full(len(n_snp), 0.5)
    np.divide(seg_B, n_snp, out=p_hat, where=n_snp > 0)
    p_hat = np.clip(p_hat, 0.012, 0.988)
    null = a_eff * np.log1p(-p_hat) + b_eff * np.log(p_hat)
    return a_eff[:, None] * np.log1p(-p_vec) + b_eff[:, None] * np.log(p_vec) - null[:, None]


def _potts_viterbi(log_likelihood: np.ndarray, penalty: float) -> np.ndarray:
    """Maximize emission scores minus a uniform cost for each state switch."""
    states = np.arange(log_likelihood.shape[1])
    back = np.empty(log_likelihood.shape, dtype=int)
    scores = log_likelihood[0]
    for s, emission in enumerate(log_likelihood[1:], start=1):
        best = int(np.argmax(scores))
        switch = scores[best] - penalty
        # For the best state itself, staying always beats its penalized score.
        back[s] = np.where(switch > scores, best, states)
        scores = emission + np.maximum(scores, switch)

    path = np.empty(len(log_likelihood), dtype=int)
    path[-1] = np.argmax(scores)
    for s in range(len(path) - 1, 0, -1):
        path[s - 1] = back[s, path[s]]
    return path


def _infer_clone_ploidy_modes(
    seg_rdr: np.ndarray,
    seg_A: np.ndarray,
    seg_B: np.ndarray,
    seg_mb: np.ndarray,
    variance: np.ndarray,
    cfg: CNASeekConfig,
    state_table: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    library: Optional[Tuple[float, float] | Callable[[], Optional[Tuple[float, float]]]] = None,
    verified_library: bool = False,
    *,
    is_normal: bool = False,
) -> tuple[list[PloidyMode], bool]:
    """Refine data-likelihood peaks and rank them with scale aliases for joint inference."""
    a_vec, b_vec, t_vec, p_vec = state_table
    genome_mb = float(seg_mb.sum())
    n_eff_dom = max(4.0, genome_mb / 50.0)
    seg_w = seg_mb / genome_mb
    target_r = float(seg_w @ seg_rdr)
    ll_baf = _segment_baf_log_likelihood(seg_A, seg_B, seg_mb, p_vec)
    desert = np.flatnonzero(seg_A + seg_B == 0)
    balance = -1e-4 * np.abs(a_vec - b_vec)
    log_inlier = np.log(0.98)
    log_outlier = np.log(0.02) - np.maximum(6.0, 3.0 * seg_mb)
    evaluated: dict[float, tuple[PloidyMode, np.ndarray, np.ndarray]] = {}

    def score(ploidy: float) -> tuple[PloidyMode, np.ndarray, np.ndarray]:
        if ploidy not in evaluated:
            ll = _rdr_log_likelihood(seg_rdr, t_vec, ploidy, variance)
            ll += ll_baf
            selected = np.argmax(ll, axis=1)
            best_ll = np.take_along_axis(ll, selected[:, None], axis=1).ravel()
            inlier_ll = log_inlier + best_ll
            mixture_ll = np.logaddexp(inlier_ll, log_outlier)
            data_ll = float(mixture_ll.sum())
            if desert.size:
                # Among numerically equal likelihoods, choose the most balanced SNP-desert state.
                desert_ll = ll[desert]
                tied = desert_ll >= best_ll[desert, None] - 1e-12
                selected[desert] = np.argmax(np.where(tied, balance, -np.inf), axis=1)
            a_sel, b_sel, totals = a_vec[selected], b_vec[selected], t_vec[selected]
            mean_cn = float(seg_w @ totals)
            consistency = -0.08 * genome_mb * (mean_cn / ploidy - target_r)**2
            n_states = np.count_nonzero(np.bincount(selected))
            mdl_pen = (-cfg.ploidy_state_penalty * n_states
                       - cfg.ploidy_occam_scale * n_eff_dom * np.log(max(1.0, ploidy / 2.0)))
            evaluated[ploidy] = (PloidyMode(
                ploidy, a_sel, b_sel, data_ll, consistency + mdl_pen,
                -cfg.ploidy_parsimony_prior * ploidy,
            ), totals, np.exp(inlier_ll - mixture_ll))
        return evaluated[ploidy]

    if is_normal:
        return [score(2.0)[0]], False

    grid = np.linspace(cfg.min_ploidy, cfg.max_ploidy, 209)
    dominant = seg_rdr[np.argsort(-seg_mb, kind="stable")[:5]]
    implied = np.arange(1, 7)[:, None] / dominant[dominant > 0.25]
    grid = np.unique(np.r_[grid, implied[(implied >= cfg.min_ploidy) & (implied <= cfg.max_ploidy)]])
    grid_modes = [score(float(p))[0] for p in grid]
    grid_data_ll = np.array([mode.data_ll for mode in grid_modes])
    grid_scores = np.array([mode.score for mode in grid_modes])
    peak_indices = []
    for values in (grid_data_ll, grid_scores):
        local = np.flatnonzero((values >= np.r_[-np.inf, values[:-1]]) &
                               (values >= np.r_[values[1:], -np.inf]))
        peak_indices.append(local[np.argsort(-values[local], kind="stable")[:12]])
    peak_modes = []
    for i in np.union1d(*peak_indices):
        mode, totals, inlier_prob = score(float(grid[i]))
        # Alternate the mixture's inlier probabilities with the weighted RDR
        # optimum in 1/P, using observation likelihood alone for refinement.
        for _ in range(8):
            weights = inlier_prob / variance
            denominator = float(np.sum(weights * totals * seg_rdr))
            if denominator <= 0:
                break
            optimum = np.clip(np.sum(weights * totals**2) / denominator, cfg.min_ploidy, cfg.max_ploidy)
            if abs(optimum - mode.ploidy) < 1e-12:
                break
            refined, new_totals, new_inlier_prob = score(float(optimum))
            if refined.data_ll < mode.data_ll - 1e-12:
                break
            mode, totals, inlier_prob = refined, new_totals, new_inlier_prob
        peak_modes.append(mode)

    ranked = _rank_ploidy_modes(peak_modes)
    top = ranked[0]
    balanced = top.a == top.b
    flat_frac = 0.0
    if balanced.any():
        dominant = np.argmax(np.bincount(top.a[balanced], weights=seg_mb[balanced]))
        flat_frac = seg_w[balanced & (top.a == dominant)].sum()
    is_flat_balanced = bool(flat_frac >= 0.92)
    if not (cfg.use_library_size_prior or (cfg.auto_resolve_flat_wgd and verified_library and is_flat_balanced)):
        library = None
    if callable(library):
        library = library()

    third = top.ploidy / 3.0
    aliases = [score(third)[0]] if cfg.min_ploidy <= third <= cfg.max_ploidy else []
    ambiguous = is_flat_balanced
    retained = [top]
    for scale in (0.5, 2.0):
        target = top.ploidy * scale
        if cfg.min_ploidy <= target <= cfg.max_ploidy:
            exact = score(target)[0]
            if scale == 2.0 and is_flat_balanced and library is not None:
                retained.append(exact)
            nearby = [mode for mode in ranked if abs(mode.ploidy - target) <= 0.20]
            competitors = [exact, *nearby]
            aliases.append(_rank_ploidy_modes(competitors)[0])
            best_alias = max(competitors, key=lambda mode: mode.data_ll)
            # Test the exact scale and the best observation fit on either side of it.
            ambiguous = bool(ambiguous or min(abs(top.data_ll - exact.data_ll), abs(top.data_ll - best_alias.data_ll)) <= 2.5)

    # Give scale aliases first claim on the four distinct slots.
    for mode in [*aliases, *ranked]:
        if all(abs(mode.ploidy - old.ploidy) >= 0.40 for old in retained):
            retained.append(mode)
        if len(retained) == 4:
            break

    if library is not None:
        ratio, variance_library = library
        for mode in retained:
            mode.auxiliary_ll -= 0.5 * (ratio - np.log(mode.ploidy / 2.0))**2 / variance_library
    return _rank_ploidy_modes(retained), ambiguous


def _segment_rdr_variances(
    seg_bins: List[np.ndarray], sigma0_sq: float, sigmaw_sq: float, rho: float,
) -> np.ndarray:
    lengths = np.array([bins.size for bins in seg_bins])
    variances = segment_mean_variance(lengths, sigma0_sq, sigmaw_sq, rho)
    if sigmaw_sq > 0 and rho > 0:
        for s, bins in enumerate(seg_bins):
            gaps = np.diff(bins)
            if np.any(gaps > 1):
                # Skip missing observations while preserving their physical separation.
                previous_covariance = cross_sum = 0.0
                for correlation in rho**gaps:
                    previous_covariance = correlation * (1.0 + previous_covariance)
                    cross_sum += previous_covariance
                length = lengths[s]
                variances[s] = (sigma0_sq + sigmaw_sq * (1.0 + 2.0 * cross_sum / length)) / length
    return variances + 1e-3


def _library_size_evidence(
    library_sizes: np.ndarray, members: np.ndarray, normals: np.ndarray,
) -> Optional[Tuple[float, float]]:
    clone = np.log(library_sizes[members & (library_sizes > 0)])
    normal = np.log(library_sizes[normals & (library_sizes > 0)])
    if not clone.size or not normal.size:
        return None
    pooled = ((clone.size * np.var(clone) + normal.size * np.var(normal))
              / max(1, clone.size + normal.size - 2))
    return float(clone.mean() - normal.mean()), float(pooled * (1 / clone.size + 1 / normal.size) + 0.10**2)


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
                ll_mode = float(ll_tot[np.where(base_mask)[0][0]])
                # When [s, e) spans multiple distinct parent clone segments, score the
                # parent clone using its actual per-bin expected RDR and BAF rather than
                # its mode state so well-phased heterogeneous chromosomes are never
                # overwritten as a single whole-chromosome "private" state.
                if np.any(clone_a[bins] != c_a) or np.any(clone_b[bins] != c_b):
                    exp_r_seg = float(np.mean(exp_rdr[bins]))
                    ll_r_parent = -0.5 * eff_L * ((mean_x - exp_r_seg) ** 2) / var_r
                    ll_b_parent = float(
                        np.sum(cell_A[bins] * np.log1p(-exp_p[bins]) + cell_B[bins] * np.log(exp_p[bins]))
                    ) * 0.75
                    ll_base = max(ll_mode, ll_r_parent + ll_b_parent)
                else:
                    ll_base = ll_mode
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
    callable_mask: Optional[np.ndarray] = None,
    verified_normals: Optional[np.ndarray] = None,
    *,
    clone_segments: Optional[Dict[int, List[Segment]]] = None,
) -> CopyNumberOutput:
    """
    M3 Joint Ploidy & Integer Copy Number Caller (+ optional M2b Single-Cell Private Scan):
    1. Pools RDR and oriented allele counts on each clone's segments when supplied.
    2. Jointly optimizes clone ploidy P_g = 1/beta_g and integer haplotype states (a, b) using
       both RDR step spacing, allelic Binomial likelihood, and genome-wide normalization consistency.
    3. Couples ploidies on the shared grid, then optionally smooths each tumor clone's local states.
    4. Propagates clone profiles to cells and optionally scans for high-confidence cell-private CNAs.
    """
    n_bins = rdr.shape[0]
    n_clones = len(unique_clones)
    state_table = _build_state_table(cfg.max_cn)
    if callable_mask is None:
        callable_mask = compute_callable_bin_mask(
            rdr, raw_counts, normal_ref_counts, clone_int, unique_clones, normal_clones, cfg,
        )
    seg_bins = _callable_segment_bins(segments, callable_mask)
    chroms = bin_df["chrom"].to_numpy()
    private_mask = None if callable_mask.all() else callable_mask

    clone_hap1 = np.ones((n_bins, n_clones), dtype=int)
    clone_hap2 = np.ones((n_bins, n_clones), dtype=int)
    clone_ploidy: Dict[str, float] = {}
    clone_beta: Dict[str, float] = {}
    clone_ambig: Dict[str, bool] = {}

    has_verified = verified_normals is not None and verified_normals.any()
    normal_mask = verified_normals if has_verified else normal_cells
    libraries = raw_counts.sum(axis=0, dtype=float) if raw_counts is not None else None
    calibrated_normals = has_verified
    if cfg.auto_resolve_flat_wgd and not has_verified and libraries is not None:
        normal_libraries = libraries[normal_cells & (libraries > 0)]
        calibrated_normals = normal_libraries.size >= 2 and np.std(np.log(normal_libraries)) < 0.35
    starts, ends = bin_df["start"].to_numpy(), bin_df["end"].to_numpy()
    widths = ends - starts + 1
    all_modes: list[list[PloidyMode]] = []
    tumor_indices = []
    selected_modes: dict[int, PloidyMode] = {}
    clone_grids: dict[int, tuple[List[Segment], np.ndarray]] = {}
    smoothing_inputs = {}
    for g, cname in enumerate(unique_clones):
        clone_ploidy[cname], clone_beta[cname], clone_ambig[cname] = 2.0, 0.5, False
        is_normal = normal_clones.get(cname, False)
        members = clone_int == g
        if not members.any():
            continue
        spans = segments
        if clone_segments is not None and not (n_clones == 1 and is_normal):
            spans = clone_segments.get(g, segments)
        bins_by_segment = seg_bins if spans is segments else _callable_segment_bins(spans, callable_mask)
        seg_len = np.array([bins.size for bins in bins_by_segment], dtype=int)
        callable_segments = [bins for bins in bins_by_segment if bins.size]
        if not callable_segments:
            continue
        clone_grids[g] = spans, seg_len
        seg_mb = np.array([widths[bins].sum() / 1e6 for bins in callable_segments])
        c_rdr = rdr[:, members].mean(axis=1)
        c_A = bin_A[:, members].sum(axis=1)
        c_B = bin_B[:, members].sum(axis=1)
        covariance = estimate_spatial_rdr_covariance(c_rdr, chroms, callable_mask, cfg.bin_size)
        variances = _segment_rdr_variances(callable_segments, *covariance)
        seg_rdr = np.array([c_rdr[bins].mean() for bins in callable_segments])
        seg_A = np.array([c_A[bins].sum() for bins in callable_segments])
        seg_B = np.array([c_B[bins].sum() for bins in callable_segments])
        library = None
        if not is_normal and libraries is not None and normal_mask.any() and (
            cfg.use_library_size_prior or (cfg.auto_resolve_flat_wgd and calibrated_normals)
        ):
            library = partial(_library_size_evidence, libraries, members, normal_mask)
        modes, clone_ambig[cname] = _infer_clone_ploidy_modes(
            seg_rdr, seg_A, seg_B, seg_mb, variances, cfg, state_table, library, calibrated_normals,
            is_normal=is_normal,
        )
        if is_normal:
            selected_modes[g] = modes[0]
        else:
            all_modes.append(modes)
            tumor_indices.append(g)
            if cfg.segment_viterbi_penalty > 0 and len(callable_segments) > 1:
                smoothing_inputs[g] = seg_rdr, seg_A, seg_B, seg_mb, variances

    mode_indices = [0] * len(all_modes)
    union_callable = [bins for bins in seg_bins if bins.size]
    if cfg.use_tree_ploidy_coupling and all_modes and union_callable:
        tree_modes = all_modes
        if clone_segments is not None:
            # Each union segment lies inside one local segment. Only callable segments have states.
            union_starts = [bins[0] for bins in union_callable]
            tree_modes = []
            for g, modes in zip(tumor_indices, all_modes):
                spans, seg_len = clone_grids[g]
                local_ends = [seg.end_bin for seg, length in zip(spans, seg_len) if length]
                covering = np.searchsorted(local_ends, union_starts, side="right")
                tree_modes.append([replace(mode, a=mode.a[covering], b=mode.b[covering]) for mode in modes])
        # Represent each callable run once. Missing bins and chromosome boundaries
        # interrupt edit coalescence, even inside a segment.
        callable_indices = np.concatenate(union_callable)
        segment_indices = np.repeat(np.arange(len(union_callable)), [bins.size for bins in union_callable])
        neighboring = (
            (np.diff(callable_indices) == 1)
            & (chroms[callable_indices[1:]] == chroms[callable_indices[:-1]])
            & (starts[callable_indices[1:]] == ends[callable_indices[:-1]] + 1)
        )
        interval_starts = np.r_[True, ~neighboring | (np.diff(segment_indices) != 0)]
        contiguous = np.r_[False, neighboring][interval_starts]
        mode_indices = _resolve_tree_coherent_ploidies(
            tree_modes, segment_indices[interval_starts], contiguous, cfg,
        )

    selected_modes.update((g, modes[i]) for g, modes, i in zip(tumor_indices, all_modes, mode_indices))
    for g, mode in selected_modes.items():
        cname = unique_clones[g]
        clone_ploidy[cname], clone_beta[cname] = mode.ploidy, 1.0 / mode.ploidy
        spans, seg_len = clone_grids[g]
        has_callable = seg_len > 0
        seg_a = np.zeros(len(spans), dtype=int)
        seg_b = np.zeros(len(spans), dtype=int)
        seg_a[has_callable], seg_b[has_callable] = mode.a, mode.b
        if g in smoothing_inputs:
            seg_rdr, seg_A, seg_B, seg_mb, variances = smoothing_inputs[g]
            a_vec, b_vec, totals, p_vec = state_table
            emissions = _rdr_log_likelihood(seg_rdr, totals, mode.ploidy, variances)
            emissions += _segment_baf_log_likelihood(seg_A, seg_B, seg_mb, p_vec)
            emissions[seg_A + seg_B == 0] -= 1e-4 * np.abs(a_vec - b_vec)
            callable_positions = np.flatnonzero(has_callable)
            segment_chroms = np.array([spans[i].chrom for i in callable_positions])
            for lo, hi in _chromosome_spans(segment_chroms):
                if hi - lo > 1:
                    states = _potts_viterbi(emissions[lo:hi], cfg.segment_viterbi_penalty)
                    indices = callable_positions[lo:hi]
                    seg_a[indices], seg_b[indices] = a_vec[states], b_vec[states]
        _write_segment_states(spans, callable_mask, seg_len, seg_a, seg_b, clone_hap1[:, g], clone_hap2[:, g])
        if cfg.detect_clonal_homdel and not normal_clones.get(cname, False):
            members = clone_int == g
            c_raw = raw_counts[:, members].sum(axis=1) if raw_counts is not None else None
            deleted = refine_clonal_homdels(
                rdr[:, members].mean(axis=1), bin_A[:, members].sum(axis=1), bin_B[:, members].sum(axis=1),
                c_raw, mode.ploidy, chroms, callable_mask, cfg,
            )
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
