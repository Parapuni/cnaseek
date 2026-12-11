"""Genome segmentation modules (V0 intra/inter DP baseline and M2 candidate-set multi-channel DP)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ._parallel import effective_workers, limit_worker_threads, run_bounded_pool
from .config import CNASeekConfig


@dataclass
class Segment:
    """Contiguous genomic segment on a single chromosome."""

    chrom: str
    start_bin: int   # 0-based inclusive index into global bin_df
    end_bin: int     # 0-based exclusive index into global bin_df


def _chromosome_spans(chroms: np.ndarray) -> List[Tuple[int, int]]:
    if not chroms.size:
        return []
    ends = (np.flatnonzero(chroms[1:] != chroms[:-1]) + 1).tolist()
    return list(zip([0, *ends], [*ends, len(chroms)]))


def estimate_spatial_rdr_covariance(
    r: np.ndarray, chroms: np.ndarray, callable_mask: np.ndarray, bin_size: int,
) -> Tuple[float, float, float]:
    """Fit nugget, wave variance and one-bin correlation from robust semivariances."""
    lags = sorted({max(1, round(bp / bin_size)) for bp in
                   (100_000, 200_000, 500_000, 1_000_000, 2_000_000, 4_000_000)})
    if len(lags) == 1:
        lags.append(2)
    callable_mask = callable_mask & np.isfinite(r)
    observed_lags, gamma = [], []
    for lag in lags:
        if lag >= len(r):
            continue
        valid = callable_mask[:-lag] & callable_mask[lag:] & (chroms[:-lag] == chroms[lag:])
        if np.count_nonzero(valid) >= 15:
            diffs = (r[lag:] - r[:-lag])[valid]
            mad = np.median(np.abs(diffs - np.median(diffs)))
            observed_lags.append(lag)
            gamma.append(0.5 * (1.4826 * mad) ** 2)

    floor = 4e-4
    if len(gamma) < 2 or gamma[-1] <= gamma[0]:
        return max(floor, float(np.median(gamma)) if gamma else 0.0), 0.0, 0.0

    # For each physical correlation length, solve the two-coefficient nonnegative
    # least-squares problem analytically (interior and either boundary).
    y = np.asarray(gamma)
    distances = bin_size * np.asarray(observed_lags, dtype=float)
    best = (float(np.sum((y - y.mean()) ** 2)), max(floor, float(y.mean())), 0.0, 0.0)
    for xi in np.geomspace(500_000, 4_000_000, 32):
        x = -np.expm1(-distances / xi)
        centered = x - x.mean()
        slope = np.dot(centered, y) / np.dot(centered, centered)
        intercept = y.mean() - slope * x.mean()
        if intercept < 0:
            intercept = 0.0
            slope = np.dot(x, y) / np.dot(x, x)
        if slope <= 0:
            continue
        error = float(np.sum((y - (intercept + slope * x)) ** 2))
        if error < best[0]:
            best = (error, max(float(intercept), floor - float(slope)), float(slope),
                    float(np.exp(-bin_size / xi)))
    return best[1:]


def segment_mean_variance(L: int | np.ndarray, sigma0_sq: float, sigmaw_sq: float,
                          rho: float) -> float | np.ndarray:
    """Variance of a contiguous mean under nugget plus stationary exponential noise."""
    length = np.maximum(1, L)
    if rho <= 0.0:
        return (sigma0_sq + sigmaw_sq) / length
    if rho >= 1.0:
        return sigma0_sq / length + sigmaw_sq
    # The expansion near one avoids cancellation between the two closed-form terms.
    delta = 1.0 - rho
    mean_factor = ((1.0 + rho) - 2.0 * rho * -np.expm1(length * np.log(rho))
                   / (length * delta)) / (length * delta)
    near_one = length * delta < 1e-3
    if np.any(near_one):
        q = length * delta
        inverse = 1.0 / length
        expansion = 1.0 - q * (1.0 - inverse**2) / 3.0
        expansion += q**2 * (1.0 - inverse**2) * (1.0 - 2.0 * inverse) / 12.0
        expansion -= q**3 * (1.0 - inverse**2) * (1.0 - 2.0 * inverse) * (1.0 - 3.0 * inverse) / 60.0
        mean_factor = np.where(near_one, expansion, mean_factor)
    return sigma0_sq / length + sigmaw_sq * np.where(length == 1, 1.0, mean_factor)


def segment_genome_v0(
    phi1: np.ndarray,
    phi2: np.ndarray,
    clone_int: np.ndarray,
    n_clones: int,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
) -> List[Segment]:
    """
    Original CNASeek Step 6b (Eq. 9-15):
    - Averages phi1, phi2 within each clone.
    - Runs O(m^2 * K_max * n_clones) prefix-sum DP per chromosome with intra-segment SSE
      minus inter-segment mean divergence plus complexity penalty gamma*(k-1).
    - Note: For m > 600 (e.g. 100 kb bins where chr1 has ~2490 bins), naive O(m^2 * K_max)
      would require ~10^8 Python loop iterations; we vectorize the inner b' loop in NumPy
      while preserving the exact recurrence of Eq. (12)-(15) + complexity term gamma*(k-1)!
    """
    n_bins = len(bin_df)
    clone_phi1 = np.zeros((n_bins, n_clones), dtype=float)
    clone_phi2 = np.zeros((n_bins, n_clones), dtype=float)
    for g in range(n_clones):
        mask = clone_int == g
        if np.any(mask):
            clone_phi1[:, g] = phi1[:, mask].mean(axis=1)
            clone_phi2[:, g] = phi2[:, mask].mean(axis=1)

    chroms = bin_df["chrom"].to_numpy()
    segments: List[Segment] = []

    lam = cfg.v0_seg_lambda
    eta = cfg.v0_seg_eta
    gam = cfg.v0_seg_gamma

    i = 0
    while i < n_bins:
        ch = chroms[i]
        j = i
        while j < n_bins and chroms[j] == ch:
            j += 1
        m = j - i
        if m <= 2:
            segments.append(Segment(chrom=ch, start_bin=i, end_bin=j))
            i = j
            continue

        k_max = min(cfg.v0_seg_kmax, m)
        # Stack both haplotypes as 2*n_clones channels: shape (m, 2*G)
        Y = np.hstack([clone_phi1[i:j], clone_phi2[i:j]])
        S1 = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, axis=0)])       # (m+1, 2G)
        S2 = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y ** 2, axis=0)])  # (m+1, 2G)

        D = np.full((m + 1, k_max + 1), np.inf, dtype=float)
        prev_bp = np.zeros((m + 1, k_max + 1), dtype=int)

        # k = 1: D[b, 1] = lam * d_intra(0, b)
        b_arr = np.arange(1, m + 1)
        d_intra_0 = np.sum(S2[1:] - (S1[1:] ** 2) / b_arr[:, None], axis=1)
        D[1:, 1] = lam * d_intra_0

        for k in range(2, k_max + 1):
            for b in range(k, m + 1):
                bp = np.arange(k - 1, b)  # candidate starts of k-th segment
                lengths = (b - bp)[:, None]
                diff_s1 = S1[b] - S1[bp]
                intra = np.sum((S2[b] - S2[bp]) - (diff_s1 ** 2) / lengths, axis=1)

                bpp = prev_bp[bp, k - 1]
                prev_len = np.maximum(1, bp - bpp)[:, None]
                mean_prev = (S1[bp] - S1[bpp]) / prev_len
                mean_curr = diff_s1 / lengths
                inter = np.sum((mean_prev - mean_curr) ** 2, axis=1)

                cand = D[bp, k - 1] + lam * intra - eta * inter
                best_idx = int(np.argmin(cand))
                D[b, k] = cand[best_idx]
                prev_bp[b, k] = int(bp[best_idx])

        # Select optimal k* combining Eq. (11) normalization & complexity penalty
        k_cands = np.arange(1, k_max + 1)
        # Evaluate full chromosome cost with complexity penalty gamma * (k - 1)
        final_scores = D[m, 1:] / k_cands + gam * (k_cands - 1)
        best_k = int(k_cands[int(np.argmin(final_scores))])

        # Backtrack breakpoints
        bps = [m]
        cur_b = m
        for k in range(best_k, 1, -1):
            cur_b = int(prev_bp[cur_b, k])
            bps.append(cur_b)
        bps.append(0)
        bps.reverse()

        for s_idx in range(len(bps) - 1):
            if bps[s_idx + 1] > bps[s_idx]:
                segments.append(Segment(chrom=ch, start_bin=i + bps[s_idx], end_bin=i + bps[s_idx + 1]))

        i = j

    return segments


def _propose_candidate_boundaries(
    X: np.ndarray, W: np.ndarray, max_cands: int = 180, bin_size: int = 100_000,
    min_seg_len: int = 1, transition_edges: Optional[np.ndarray] = None,
    *, prefix_sums: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Propose physical-scale jump peaks, coverage transitions and sparse anchors."""
    m, n_ch = X.shape
    if m + 1 <= max_cands:
        return np.arange(m + 1, dtype=int)

    score = np.zeros(m + 1, dtype=float)
    direction = np.zeros((m + 1, n_ch), dtype=float)
    if prefix_sums is None:
        Sw = np.vstack([np.zeros((1, n_ch)), np.cumsum(W, axis=0)])
        Swx = np.vstack([np.zeros((1, n_ch)), np.cumsum(W * X, axis=0)])
    else:
        Sw, Swx = prefix_sums
    windows = sorted({max(1, round(bp / bin_size)) for bp in
                      (200_000, 600_000, 1_600_000, 4_000_000)})
    for w in windows:
        b = np.arange(w, m - w + 1)
        wl = np.maximum(Sw[b] - Sw[b - w], 0.0)
        wr = np.maximum(Sw[b + w] - Sw[b], 0.0)
        ml = (Swx[b] - Swx[b - w]) / np.maximum(wl, 1e-12)
        mr = (Swx[b + w] - Swx[b]) / np.maximum(wr, 1e-12)
        harmonic = wl * wr / np.maximum(wl + wr, 1e-12)
        jump = np.sqrt(harmonic) * (mr - ml)
        energy = np.sum(jump**2, axis=1)
        if not b.size:
            continue
        peak = (energy > np.r_[0.0, energy[:-1]]) & (energy >= np.r_[energy[1:], 0.0])
        if min_seg_len == 1 and b.size > 1:
            # Adjacent opposite jumps can delimit a single-bin focal event.
            opposed = np.sum(jump[:-1] * jump[1:], axis=1) < 0
            peak |= (energy > 0) & np.r_[False, opposed]
            peak |= (energy > 0) & np.r_[opposed, False]
        winning = peak & (energy > score[b])
        score[b[winning]] = energy[winning]
        direction[b[winning]] = jump[winning]

    supported = np.any(W > 0, axis=1)
    mandatory = np.r_[0, m, np.flatnonzero(supported[1:] != supported[:-1]) + 1]
    if transition_edges is not None:
        mandatory = np.r_[mandatory, transition_edges]
    # Include physical gaps and mask transitions when possible, while bounding DP work.
    mandatory = np.unique(mandatory)
    if len(mandatory) >= max_cands:
        order = np.argsort(-score[mandatory[1:-1]], kind="stable")
        return np.sort(np.r_[0, mandatory[1:-1][order[:max_cands - 2]], m])

    selected = np.zeros(m + 1, dtype=bool)
    selected[mandatory] = True
    peaks = np.zeros(m + 1, dtype=bool)
    spacing = max(2, min_seg_len)
    stride = max(1, round(2_000_000 / bin_size), int(np.ceil(m / max(1, max_cands // 3))))
    anchors = np.arange(stride, m, stride)
    budget = max_cands - len(mandatory)
    anchors = anchors[~selected[anchors]][:budget // 3]
    # Greedy NMS with stable leftmost ties. Peaks exactly min_seg_len apart
    # remain eligible at the fine resolution where min_seg_len >= 2.
    cand_b = np.flatnonzero(score[1:m] > 0) + 1
    for b in cand_b[np.argsort(-score[cand_b], kind="stable")]:
        if budget <= len(anchors):
            break
        if selected[b]:
            continue
        lo = max(0, b - spacing + 1)
        hi = b + spacing
        if min_seg_len > 1:
            if peaks[lo:hi].any():
                continue
        else:
            nearby = lo + np.flatnonzero(peaks[lo:hi])
            if nearby.size and np.any(direction[nearby] @ direction[b] >= 0):
                continue
        selected[b] = peaks[b] = True
        budget -= 1
    selected[anchors] = True
    return np.flatnonzero(selected)


def _pelt_weighted_multichannel(
    X: np.ndarray,
    W: np.ndarray,
    penalty: float,
    min_seg_len: int = 1,
    max_cands: int = 200,
    bin_size: int = 100_000,
    transition_edges: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """
    Exact DP for multi-channel weighted SSE over the proposed boundaries:
      Cost(s, e) = sum_{c} sum_{t=s}^{e-1} W[t, c] * (X[t, c] - mu_{s:e, c})^2
    """
    m, n_ch = X.shape
    if m <= min_seg_len:
        return [(0, m)]

    WX = W * X
    WX2 = W * (X ** 2)

    Sw = np.vstack([np.zeros((1, n_ch)), np.cumsum(W, axis=0)])
    Swx = np.vstack([np.zeros((1, n_ch)), np.cumsum(WX, axis=0)])
    Swx2 = np.vstack([np.zeros((1, n_ch)), np.cumsum(WX2, axis=0)])

    cands = _propose_candidate_boundaries(
        X, W, max_cands, bin_size, min_seg_len, transition_edges, prefix_sums=(Sw, Swx),
    )
    n_c = len(cands)
    Sw, Swx, Swx2 = Sw[cands], Swx[cands], Swx2[cands]
    stops = np.searchsorted(cands, cands - min_seg_len, side="right")

    F = np.full(n_c, np.inf, dtype=float)
    F[0] = -penalty
    back = np.zeros(n_c, dtype=int)
    for ei in range(1, n_c):
        stop = stops[ei]
        if not stop:
            continue
        dw = Sw[ei] - Sw[:stop]
        dwx = Swx[ei] - Swx[:stop]
        dwx2 = Swx2[ei] - Swx2[:stop]
        mean_term = np.where(dw > 1e-12, dwx**2 / np.maximum(dw, 1e-12), 0.0)
        seg_cost = np.maximum(0.0, np.sum(dwx2 - mean_term, axis=1))
        totals = F[:stop] + seg_cost + penalty
        best_pos = int(np.argmin(totals))
        F[ei] = totals[best_pos]
        back[ei] = best_pos

    segs: List[Tuple[int, int]] = []
    cur_i = n_c - 1
    while cur_i > 0:
        prv_i = int(back[cur_i])
        segs.append((int(cands[prv_i]), int(cands[cur_i])))
        cur_i = prv_i
    segs.reverse()
    return segs


def _segment_chromosome(task) -> List[Tuple[int, int]]:
    *_, values, weights, penalty, min_len, bin_size, edges = task
    return _pelt_weighted_multichannel(values, weights, penalty, min_len, bin_size=bin_size,
                                       transition_edges=edges)


def _clone_m2_channels(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    members: np.ndarray,
    chroms: np.ndarray,
    cfg: CNASeekConfig,
    callable_bins: np.ndarray,
    norm_factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    r_g = rdr[:, members].mean(axis=1)
    A_g = bin_A[:, members].sum(axis=1)
    B_g = bin_B[:, members].sum(axis=1)
    N_g = A_g + B_g
    baf = np.where(N_g > 0, B_g / np.maximum(N_g, 1.0), 0.5).astype(float, copy=False)

    sigma0_sq, sigmaw_sq, rho = estimate_spatial_rdr_covariance(r_g, chroms, callable_bins, cfg.bin_size)
    long_run_variance = sigma0_sq + sigmaw_sq * (1.0 + rho) / (1.0 - rho)
    depth_scale = np.maximum(1.0, 0.5 + 0.5 * np.clip(r_g[callable_bins], 0.0, 10.0))

    # Estimate BAF overdispersion from callable, within-chromosome pairs.
    inf_b = np.flatnonzero(callable_bins & (N_g >= 5))
    if len(inf_b) > 10:
        n_inf = 0.5 * (N_g[inf_b[:-1]] + N_g[inf_b[1:]])
        # Expected binomial difference variance at p~0.5 is 0.5 / n_inf.
        same_chrom = chroms[inf_b[:-1]] == chroms[inf_b[1:]]
        std_z = (np.abs(np.diff(baf[inf_b])) * np.sqrt(2.0 * n_inf))[same_chrom]
    else:
        std_z = np.empty(0)
    od_factor = max(1.0, (1.4826 * float(np.median(std_z))) ** 2) if std_z.size else 1.25

    X = np.zeros((len(chroms), 2), dtype=float)
    W = np.zeros_like(X)
    X[callable_bins, 0] = r_g[callable_bins]
    X[callable_bins, 1] = baf[callable_bins]
    W[callable_bins, 0] = norm_factor / (long_run_variance * depth_scale)
    W[callable_bins, 1] = norm_factor * cfg.baf_channel_weight * (N_g[callable_bins] / (0.22 * od_factor))
    return X, W


def _m2_chromosome_tasks(group, X, W, n_active, chroms, bin_df, cfg):
    coordinates = {"start", "end"} <= set(bin_df.columns)
    if coordinates:
        starts, ends = bin_df["start"].to_numpy(), bin_df["end"].to_numpy()
    min_len = 2 if cfg.bin_size <= 250_000 else 1
    for i, j in _chromosome_spans(chroms):
        # Dimensionless BIC penalty per breakpoint across active channels
        pen = cfg.seg_penalty_scale * (2.0 * n_active + 1.5) * np.log(max(10.0, float(j - i)))
        edges = np.flatnonzero(starts[i + 1:j] > ends[i:j - 1] + 1) + 1 if coordinates else None
        yield (group, chroms[i], i, X[i:j], W[i:j], pen, min_len, cfg.bin_size, edges)


def _run_m2_tasks(tasks, cfg):
    workers = effective_workers(cfg.n_jobs, len(tasks))
    if workers <= 1:
        return [_segment_chromosome(task) for task in tasks]
    by_chromosome = [[] for _ in tasks]
    for ordinal, spans in run_bounded_pool(
        "M2 segmentation", tasks, _segment_chromosome, max_workers=workers, initializer=limit_worker_threads,
    ):
        by_chromosome[ordinal] = spans
    return by_chromosome


def segment_genome_m2(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    clone_int: np.ndarray,
    n_clones: int,
    normal_clones_mask: np.ndarray,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
) -> List[Segment]:
    """Segment clone-pooled RDR and BAF on a shared grid."""
    chroms = bin_df["chrom"].to_numpy()
    callable_bins = np.ones(len(chroms), dtype=bool) if callable_mask is None else callable_mask
    X = np.zeros((len(chroms), 2 * n_clones), dtype=float)
    X[callable_bins, n_clones:] = 0.5
    W = np.zeros_like(X)
    for g in range(n_clones):
        members = clone_int == g
        if members.any():
            norm_factor = 0.25 if normal_clones_mask[g] else 1.0
            values, weights = _clone_m2_channels(rdr, bin_A, bin_B, members, chroms, cfg, callable_bins, norm_factor)
            X[:, (g, n_clones + g)] = values
            W[:, (g, n_clones + g)] = weights
    n_active = max(1, int(np.sum(~normal_clones_mask)))
    tasks = list(_m2_chromosome_tasks(None, X, W, n_active, chroms, bin_df, cfg))
    return [Segment(chrom, start + left, start + right)
            for (_, chrom, start, *_), spans in zip(tasks, _run_m2_tasks(tasks, cfg))
            for left, right in spans]


def segment_clones_m2(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    clone_int: np.ndarray,
    n_clones: int,
    normal_clones_mask: np.ndarray,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
    callable_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[int, List[Segment]], List[Segment]]:
    """Segment each tumor clone independently and return their common refinement."""
    chroms = bin_df["chrom"].to_numpy()
    callable_bins = np.ones(len(chroms), dtype=bool) if callable_mask is None else callable_mask
    chromosome_segments = [Segment(chroms[lo], lo, hi) for lo, hi in _chromosome_spans(chroms)]
    breakpoints = {edge for seg in chromosome_segments for edge in (seg.start_bin, seg.end_bin)}
    clone_segments: Dict[int, List[Segment]] = {}
    tasks = []
    for g in range(n_clones):
        if normal_clones_mask[g]:
            clone_segments[g] = chromosome_segments.copy()
            continue
        members = clone_int == g
        if not members.any():
            continue
        X, W = _clone_m2_channels(rdr, bin_A, bin_B, members, chroms, cfg, callable_bins)
        clone_segments[g] = []
        tasks.extend(_m2_chromosome_tasks(g, X, W, 1, chroms, bin_df, cfg))

    for (g, chrom, start, *_), spans in zip(tasks, _run_m2_tasks(tasks, cfg)):
        for left, right in spans:
            clone_segments[g].append(Segment(chrom, start + left, start + right))
            breakpoints.update((start + left, start + right))
    edges = sorted(breakpoints)
    union_segments = [Segment(chroms[lo], lo, hi) for lo, hi in zip(edges, edges[1:])]
    return clone_segments, union_segments
