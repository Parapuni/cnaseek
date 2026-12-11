"""Local and global haplotype phasing modules (V0 baseline and M1 heterogeneity-aware upgrades)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from .config import CNASeekConfig


@dataclass
class PhasingOutput:
    """Phased bin-level allele counts, BAFs, haplotype dosages, and phase confidence."""

    bin_A: np.ndarray            # (n_bins, n_cells) oriented haplotype-1 allele counts
    bin_B: np.ndarray            # (n_bins, n_cells) oriented haplotype-2 allele counts
    baf: np.ndarray              # (n_bins, n_cells) B / (A + B), 0.5 where A+B == 0
    phi1: np.ndarray             # (n_bins, n_cells) rdr * (1 - baf)  -> haplotype 1 dosage
    phi2: np.ndarray             # (n_bins, n_cells) rdr * baf        -> haplotype 2 dosage
    bin_signs: np.ndarray        # (n_bins,) +1 or -1 relative to input reference phase
    phase_conf: np.ndarray       # (n_bins,) posterior confidence in [0, 1]


def _em_binomial_mixture_1d(
    T: np.ndarray,
    M: np.ndarray,
    restarts: int,
    rng: np.random.Generator,
    max_iter: int = 30,
) -> Tuple[float, np.ndarray]:
    """
    Vectorized multi-restart symmetric 2-component Binomial EM (CNASeek Eq. 2-3).
    T, M: 1D arrays of shape (K,) for K haplotype blocks in a bin.
    Returns (p_hat in (0, 0.5], z_hat of shape (K,)).
    """
    tot = float(T.sum())
    if tot <= 0 or len(T) == 0:
        return 0.5, np.full(len(T), 0.5, dtype=float)

    # Shape (R, 1)
    p = rng.uniform(0.02, 0.48, size=(restarts, 1))
    T_row = T[None, :].astype(float)
    M_row = M[None, :].astype(float)
    diff = T_row - 2.0 * M_row  # (1, K)

    for _ in range(max_iter):
        p_clip = np.clip(p, 1e-4, 0.5)
        logit = diff * (np.log(p_clip) - np.log(1.0 - p_clip))
        logit = np.clip(logit, -50.0, 50.0)
        z = 1.0 / (1.0 + np.exp(logit))  # (R, K)
        num = np.sum(T_row * (1.0 - z) + M_row * (2.0 * z - 1.0), axis=1, keepdims=True)
        p_new = np.clip(num / tot, 1e-4, 0.5)
        if np.max(np.abs(p_new - p)) < 1e-5:
            p = p_new
            break
        p = p_new

    p_clip = np.clip(p, 1e-4, 0.5)
    # Mixture log-likelihood per restart: sum_k log(0.5*p^M*(1-p)^(T-M) + 0.5*(1-p)^M*p^(T-M))
    ll1 = M_row * np.log(p_clip) + (T_row - M_row) * np.log(1.0 - p_clip)
    ll2 = M_row * np.log(1.0 - p_clip) + (T_row - M_row) * np.log(p_clip)
    m_max = np.maximum(ll1, ll2)
    ll = np.sum(m_max + np.log(0.5 * np.exp(ll1 - m_max) + 0.5 * np.exp(ll2 - m_max)), axis=1)
    best = int(np.argmax(ll))
    p_best = float(p_clip[best, 0])
    logit_b = np.clip(diff[0] * (np.log(p_best) - np.log(1.0 - p_best)), -50.0, 50.0)
    z_best = 1.0 / (1.0 + np.exp(logit_b))
    return p_best, z_best


def local_phasing_v0(
    block_A: np.ndarray,
    block_B: np.ndarray,
    block_to_bin: np.ndarray,
    n_bins: int,
    cfg: CNASeekConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Original CNASeek Step 4 (Eq. 2-4):
    - Pools allele counts across ALL cells per block.
    - Runs symmetric Binomial EM + parametric bootstrap per bin.
    - Orients imbalanced bins so globally minor allele is B; RANDOMIZES block signs when balanced!
    """
    rng = np.random.default_rng(cfg.random_seed)
    n_cells = block_A.shape[1]
    bin_A = np.zeros((n_bins, n_cells), dtype=float)
    bin_B = np.zeros((n_bins, n_cells), dtype=float)

    # Group block indices by bin
    order = np.argsort(block_to_bin, kind="mergesort")
    sorted_bins = block_to_bin[order]
    uniq_bins, starts, counts = np.unique(sorted_bins, return_index=True, return_counts=True)

    for b, st, cnt in zip(uniq_bins, starts, counts):
        b_idx = order[st : st + cnt]
        A_sub = block_A[b_idx]  # (K, n_cells)
        B_sub = block_B[b_idx]
        A_pool = A_sub.sum(axis=1)
        B_pool = B_sub.sum(axis=1)
        T = A_pool + B_pool

        if T.sum() <= 0:
            continue

        p_hat, z_hat = _em_binomial_mixture_1d(T, B_pool, restarts=cfg.v0_em_restarts, rng=rng)

        # Parametric bootstrap under null Binomial(T, 0.5) (CNASeek Eq. 4)
        if cfg.v0_bootstrap_iters > 0 and len(T) > 0:
            M_boot = rng.binomial(T[None, :].astype(int), 0.5, size=(cfg.v0_bootstrap_iters, len(T)))
            # Fast 3-step EM on bootstrap samples
            p_b = np.full((cfg.v0_bootstrap_iters, 1), 0.35)
            T_row = T[None, :].astype(float)
            diff_b = T_row - 2.0 * M_boot
            for _ in range(8):
                p_c = np.clip(p_b, 1e-3, 0.5)
                lg = np.clip(diff_b * (np.log(p_c) - np.log(1.0 - p_c)), -40.0, 40.0)
                zb = 1.0 / (1.0 + np.exp(lg))
                p_b = np.clip(
                    np.sum(T_row * (1.0 - zb) + M_boot * (2.0 * zb - 1.0), axis=1, keepdims=True) / T.sum(),
                    1e-3,
                    0.5,
                )
            q_alpha = float(np.quantile(p_b[:, 0], 0.05))
            tau_t = max(cfg.v0_tau_min, 0.5 - q_alpha)
        else:
            tau_t = max(cfg.v0_tau_min, 0.05)

        if abs(p_hat - 0.5) >= tau_t:
            # Imbalanced: orient blocks consistently so B is the minor allele
            flip = z_hat < 0.5
        else:
            # Balanced in pooled cells: V0 randomizes block orientations!
            flip = rng.random(len(T)) < 0.5

        A_oriented = np.where(flip[:, None], B_sub, A_sub)
        B_oriented = np.where(flip[:, None], A_sub, B_sub)
        bin_A[b] = A_oriented.sum(axis=0)
        bin_B[b] = B_oriented.sum(axis=0)

    denom = bin_A + bin_B
    baf = np.where(denom > 0, bin_B / np.maximum(denom, 1.0), 0.5)
    return bin_A, bin_B, baf


def global_phasing_v0(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    baf: np.ndarray,
    bin_df: pd.DataFrame,
) -> PhasingOutput:
    """
    Original CNASeek Step 5 (Eq. 5-8):
    Chromosome-level 2-state DP minimizing unweighted squared L2 dosage jump across adjacent bins.
    Note: convention hap1 = A allele (1 - baf), hap2 = B allele (baf) when sign = +1.
    """
    n_bins = len(bin_df)
    signs = np.ones(n_bins, dtype=int)
    u = rdr * (2.0 * baf - 1.0)  # Signed allelic dosage difference: phi2 - phi1
    chroms = bin_df["chrom"].to_numpy()

    i = 0
    while i < n_bins:
        ch = chroms[i]
        j = i
        while j < n_bins and chroms[j] == ch:
            j += 1
        m = j - i
        if m > 1:
            # D[l, 0] -> sign +1, D[l, 1] -> sign -1
            D = np.zeros((m, 2), dtype=float)
            back = np.zeros((m, 2), dtype=int)
            u_chr = u[i:j]  # (m, n_cells)
            for l in range(1, m):
                # Cost of same sign vs opposite sign (constant RDR term cancels)
                c_same = 0.5 * float(np.sum((u_chr[l - 1] - u_chr[l]) ** 2))
                c_diff = 0.5 * float(np.sum((u_chr[l - 1] + u_chr[l]) ** 2))

                # Target state 0 (+1)
                cand0 = np.array([D[l - 1, 0] + c_same, D[l - 1, 1] + c_diff])
                back[l, 0] = int(np.argmin(cand0))
                D[l, 0] = cand0[back[l, 0]]

                # Target state 1 (-1)
                cand1 = np.array([D[l - 1, 0] + c_diff, D[l - 1, 1] + c_same])
                back[l, 1] = int(np.argmin(cand1))
                D[l, 1] = cand1[back[l, 1]]

            state = int(np.argmin(D[m - 1]))
            chr_signs = np.empty(m, dtype=int)
            for l in range(m - 1, -1, -1):
                chr_signs[l] = 1 if state == 0 else -1
                state = back[l, state]
            signs[i:j] = chr_signs
        i = j

    flip_mask = signs < 0
    out_A = np.where(flip_mask[:, None], bin_B, bin_A)
    out_B = np.where(flip_mask[:, None], bin_A, bin_B)
    denom = out_A + out_B
    out_baf = np.where(denom > 0, out_B / np.maximum(denom, 1.0), 0.5)
    # Match HCDSIM convention: hap1 = A, hap2 = B -> phi1 = rdr * (1 - out_baf), phi2 = rdr * out_baf
    phi1 = rdr * (1.0 - out_baf)
    phi2 = rdr * out_baf
    conf = np.where(denom.sum(axis=1) > 0, 0.5, 0.0)
    return PhasingOutput(
        bin_A=out_A,
        bin_B=out_B,
        baf=out_baf,
        phi1=phi1,
        phi2=phi2,
        bin_signs=signs,
        phase_conf=conf,
    )


_MAX_PHASE_LINK_BP = 1_500_000


def _phase_continuity(distance_bp, switch_prob: float):
    return (1.0 - 2.0 * switch_prob) ** (np.maximum(distance_bp, 0) / 100_000.0)


def _switch_log_odds(continuity):
    p_switch = np.clip(0.5 * (1.0 - continuity), 1e-4, 0.499)
    return np.log((1.0 - p_switch) / p_switch)


def _block_midpoints(bin_df, block_to_bin, block_regions):
    if block_regions is not None:
        return np.array([
            (int(start) + int(end)) / 2.0
            for start, end in (region.rsplit(":", 1)[1].split("-") for region in block_regions)
        ])

    # Count matrices without block coordinates place their ordered blocks evenly within each bin.
    _, first, inverse, counts = np.unique(
        block_to_bin, return_index=True, return_inverse=True, return_counts=True,
    )
    starts = bin_df["start"].to_numpy()[block_to_bin]
    ends = bin_df["end"].to_numpy()[block_to_bin]
    fraction = (np.arange(len(block_to_bin)) - first[inverse] + 0.5) / counts[inverse]
    return starts + (ends - starts + 1) * fraction - 0.5


def local_phasing_m1(
    block_A: np.ndarray,
    block_B: np.ndarray,
    block_to_bin: np.ndarray,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
    *,
    block_regions: Optional[List[str]] = None,
    block_phase_sets: Optional[List[Optional[str]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    M1a Multi-Cell Heterogeneity-Aware Local Block Phasing with Reference Phase Anchor:
    - Never randomizes balanced regions (preserves reference-panel phase continuity).
    - Detects intra-chromosome block switch errors using the cross-cell signed allele inner product
      C(k-1, k) = sum_c (B_{k-1,c} - A_{k-1,c})(B_{k,c} - A_{k,c}), whose expectation
      z_{k-1} z_k sum_c T_{k-1,c} T_{k,c} (2*theta_c - 1)^2 is strictly positive even for 50:50
      mirrored subclones!
    Returns (oriented_block_A, oriented_block_B, bin_A, bin_B).
    """
    n_blocks, n_cells = block_A.shape
    n_bins = len(bin_df)
    block_chroms = bin_df["chrom"].to_numpy()[block_to_bin]

    D_mat = (block_B - block_A).astype(float)  # (n_blocks, n_cells)
    T_mat = (block_B + block_A).astype(float)
    # Signal strength per block across cells: excess squared imbalance over Binomial(T, 0.5) variance (= T)
    excess = np.sum(D_mat ** 2 - T_mat, axis=1)  # E[D^2 - T] = sum_c T_c(T_c - 1)(2*theta_c - 1)^2

    sw_p = float(np.clip(cfg.phase_switch_prob, 0.0, 0.5))
    midpoints = _block_midpoints(bin_df, block_to_bin, block_regions)
    phase_sets = block_phase_sets if block_phase_sets is not None else [None] * n_blocks

    block_signs = np.ones(n_blocks, dtype=int)
    cur_sign = 1
    last_inf: Optional[int] = None
    for k in range(n_blocks):
        if k == 0 or block_chroms[k] != block_chroms[k - 1]:
            cur_sign = 1
            last_inf = None

        across_ps = (
            last_inf is not None and phase_sets[k] is not None
            and phase_sets[last_inf] is not None and phase_sets[k] != phase_sets[last_inf]
        )
        if excess[k] <= 4.0:
            block_signs[k] = 1 if across_ps else cur_sign
            continue

        if last_inf is not None:
            distance = abs(midpoints[k] - midpoints[last_inf])
            dot = 0.0
            if distance <= _MAX_PHASE_LINK_BP:
                dot = float(np.dot(D_mat[last_inf], D_mat[k]))
                norm = np.sqrt(np.dot(T_mat[last_inf], T_mat[last_inf]) * np.dot(T_mat[k], T_mat[k]))
                continuity = _phase_continuity(distance, sw_p)
                score_same = dot / np.sqrt(norm + 1.0) * continuity
                if -2.0 * score_same > _switch_log_odds(continuity):
                    cur_sign = -cur_sign
            if across_ps and dot == 0.0:
                cur_sign = 1
        last_inf = k
        block_signs[k] = cur_sign

    flip = block_signs < 0
    ori_bA = np.where(flip[:, None], block_B, block_A)
    ori_bB = np.where(flip[:, None], block_A, block_B)

    # Aggregate into atomic 100 kb bins
    bin_A = np.zeros((n_bins, n_cells), dtype=float)
    bin_B = np.zeros((n_bins, n_cells), dtype=float)
    np.add.at(bin_A, block_to_bin, ori_bA)
    np.add.at(bin_B, block_to_bin, ori_bB)
    return ori_bA, ori_bB, bin_A, bin_B


def global_phasing_m1(
    rdr: np.ndarray,
    block_A: np.ndarray,
    block_B: np.ndarray,
    block_to_bin: np.ndarray,
    bin_df: pd.DataFrame,
    clone_labels: np.ndarray,
    cfg: CNASeekConfig,
    windows=None,
) -> PhasingOutput:
    """
    M1c Clone-Pooled Precision-Weighted Global Phasing (Window-Aggregated two-state chain):
    - Aggregates clone allele counts on Adaptive Windows (so even 0.01x-0.02x data achieves high
      per-window SNP read counts instead of starving on 50 kb blocks!).
    - Combines multi-clone allelic vector continuity (preserving 50:50 and rare mirrors) with
      a reference-panel Markov continuity prior across balanced diploid stretches.
    """
    n_cells = block_A.shape[1]
    n_bins = len(bin_df)
    uniq_clones = np.unique(clone_labels)
    n_clones = len(uniq_clones)

    # First aggregate blocks into atomic bins
    raw_bin_A = np.zeros((n_bins, n_cells), dtype=float)
    raw_bin_B = np.zeros((n_bins, n_cells), dtype=float)
    np.add.at(raw_bin_A, block_to_bin, block_A)
    np.add.at(raw_bin_B, block_to_bin, block_B)

    # Map bins to coarse phasing units (AdaptiveWindows if provided, otherwise atomic bins)
    if windows is not None:
        n_units = windows.n_windows
        unit_chroms = np.array(windows.window_chroms)
        unit_bins = windows.window_bins
        bin_to_unit = windows.bin_to_window
    else:
        unit_bins = [np.array([b], dtype=int) for b in range(n_bins)]
        n_units = n_bins
        unit_chroms = bin_df["chrom"].to_numpy()
        bin_to_unit = np.arange(n_bins, dtype=int)

    starts = bin_df["start"].to_numpy()
    ends = bin_df["end"].to_numpy()
    unit_starts = np.array([starts[bins[0]] for bins in unit_bins])
    unit_ends = np.array([ends[bins[-1]] for bins in unit_bins])
    unit_midpoints = (unit_starts + unit_ends) / 2.0

    clone_A = np.zeros((n_units, n_clones), dtype=float)
    clone_B = np.zeros((n_units, n_clones), dtype=float)
    clone_R = np.zeros((n_units, n_clones), dtype=float)
    for u_i, b_arr in enumerate(unit_bins):
        sub_A = raw_bin_A[b_arr].sum(axis=0)
        sub_B = raw_bin_B[b_arr].sum(axis=0)
        sub_R = rdr[b_arr].mean(axis=0)
        for g_idx, cl in enumerate(uniq_clones):
            mask = clone_labels == cl
            clone_A[u_i, g_idx] = float(sub_A[mask].sum())
            clone_B[u_i, g_idx] = float(sub_B[mask].sum())
            clone_R[u_i, g_idx] = float(sub_R[mask].mean())

    clone_N = clone_A + clone_B
    v_mat = (clone_B - clone_A) / np.sqrt(clone_N + 1.0)  # (n_units, n_clones)
    chi2_stat = np.sum(v_mat ** 2, axis=1)

    sw_p = float(np.clip(cfg.phase_switch_prob, 0.0, 0.5))
    unit_signs = np.ones(n_units, dtype=int)
    unit_conf = np.ones(n_units, dtype=float)
    inf_thresh = max(4.0, 1.6 * n_clones)

    i = 0
    while i < n_units:
        j = i + 1
        while j < n_units and unit_chroms[j] == unit_chroms[i]:
            j += 1
        if j - i == 1:
            i = j
            continue

        local_support = chi2_stat[i:j].copy()
        adjacent_j = 0.5 * _switch_log_odds(_phase_continuity(np.diff(unit_midpoints[i:j]), sw_p))
        local_support[1:] += adjacent_j
        local_support[:-1] += adjacent_j

        informative = i + np.flatnonzero(chi2_stat[i:j] >= inf_thresh)
        prev, curr = informative[:-1], informative[1:]
        continuity = _phase_continuity(unit_midpoints[curr] - unit_midpoints[prev], sw_p)
        coupling = 0.5 * _switch_log_odds(continuity)

        edge_gap = unit_starts[curr] - unit_ends[prev] - 1
        rdr_jump = np.max(np.abs(clone_R[curr] - clone_R[prev]), axis=1)
        can_link = (edge_gap <= _MAX_PHASE_LINK_BP) & (rdr_jump < 0.20)
        prev_links, curr_links = prev[can_link], curr[can_link]
        norms = np.sqrt(chi2_stat[prev_links] * chi2_stat[curr_links])
        cos_sim = np.sum(v_mat[prev_links] * v_mat[curr_links], axis=1) / (norms + 1e-6)
        strength = np.where(np.abs(cos_sim) > 0.65, np.minimum(18.0, 0.45 * norms) * cos_sim, 0.0)
        coupling[can_link] += strength * continuity[can_link]

        # The two-state chain has only relative sign scores. With its first orientation
        # anchored to the reference, each edge independently selects same or opposite phase.
        # The orientation of intervening balanced windows follows the preceding anchor.
        if len(informative):
            signs = np.r_[1, np.cumprod(np.where(coupling < 0, -1, 1))]
            anchor = np.searchsorted(informative, np.arange(i, j), side="right") - 1
            unit_signs[i:j] = signs[np.maximum(anchor, 0)]
            local_support[prev - i] += np.abs(coupling) - adjacent_j[prev - i]
            local_support[curr - i] += np.abs(coupling) - adjacent_j[curr - i - 1]

        unit_conf[i:j] = 1.0 - np.exp(-0.25 * local_support)
        i = j

    bin_signs = unit_signs[bin_to_unit]
    bin_conf = unit_conf[bin_to_unit]
    flip_b = bin_signs < 0
    bin_A = np.where(flip_b[:, None], raw_bin_B, raw_bin_A)
    bin_B = np.where(flip_b[:, None], raw_bin_A, raw_bin_B)

    denom = bin_A + bin_B
    # Borrow clone-pooled bin BAF as weak Empirical-Bayes prior (1 pseudo-read) so zero-SNP
    # single-cell 100kb bins at 0.01x-0.02x do not collapse allelic dosages phi1/phi2 toward 0.5*rdr!
    clone_prior_baf = np.full((n_bins, n_cells), 0.5, dtype=float)
    for cl in uniq_clones:
        cmask = clone_labels == cl
        c_tot = np.sum(denom[:, cmask], axis=1)
        c_b = np.sum(bin_B[:, cmask], axis=1)
        cbaf = (c_b + 1.0) / (c_tot + 2.0)
        clone_prior_baf[:, cmask] = cbaf[:, None]
    baf = (bin_B + 1.0 * clone_prior_baf) / (denom + 1.0)
    phi1 = rdr * (1.0 - baf)
    phi2 = rdr * baf

    return PhasingOutput(
        bin_A=bin_A,
        bin_B=bin_B,
        baf=baf,
        phi1=phi1,
        phi2=phi2,
        bin_signs=bin_signs,
        phase_conf=np.clip(bin_conf, 0.0, 1.0),
    )
