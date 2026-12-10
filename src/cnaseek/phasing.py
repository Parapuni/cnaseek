"""Local and global haplotype phasing modules (V0 baseline and M1 heterogeneity-aware upgrades)."""

from dataclasses import dataclass
from typing import Optional, Tuple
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


def local_phasing_m1(
    block_A: np.ndarray,
    block_B: np.ndarray,
    block_to_bin: np.ndarray,
    bin_df: pd.DataFrame,
    cfg: CNASeekConfig,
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

    sw_p = np.clip(cfg.phase_switch_prob, 1e-4, 0.45)
    prior_pen = float(np.log((1.0 - sw_p) / sw_p))

    block_signs = np.ones(n_blocks, dtype=int)
    i = 0
    while i < n_blocks:
        ch = block_chroms[i]
        j = i
        while j < n_blocks and block_chroms[j] == ch:
            j += 1

        # Chain along informative blocks on chromosome ch while anchoring across long diploid gaps
        # to the input reference-panel phase (never flip independent CNAs across >6-block diploid gaps!)
        cur_sign = 1
        last_inf: Optional[int] = None
        gap_blocks = 0
        for k in range(i, j):
            if excess[k] > 4.0:
                if last_inf is not None and gap_blocks <= 6:
                    # Cross-cell inner product normalized by noise scale (stitch local block switch errors)
                    dot = float(np.dot(D_mat[last_inf], D_mat[k]))
                    denom_scale = float(np.sqrt(np.sum(T_mat[last_inf] ** 2) * np.sum(T_mat[k] ** 2)) + 1.0)
                    score_same = (dot / np.sqrt(denom_scale))
                    p_eff = 0.5 * (1.0 - (1.0 - 2.0 * sw_p) ** max(1, gap_blocks))
                    p_eff = float(np.clip(p_eff, 1e-4, 0.49))
                    pen_eff = float(np.log((1.0 - p_eff) / p_eff))
                    if -score_same > score_same + pen_eff:
                        cur_sign = -cur_sign
                last_inf = k
                gap_blocks = 1
            else:
                gap_blocks += 1
            block_signs[k] = cur_sign
        i = j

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
    M1c Clone-Pooled Precision-Weighted Global Phasing (Window-Aggregated 2-state Viterbi):
    - Aggregates clone allele counts on Adaptive Windows (so even 0.01x-0.02x data achieves high
      per-window SNP read counts instead of starving on 50 kb blocks!).
    - Combines multi-clone allelic vector continuity (preserving 50:50 and rare mirrors) with
      a reference-panel Markov continuity prior across balanced diploid stretches.
    """
    n_blocks, n_cells = block_A.shape
    n_bins = len(bin_df)
    uniq_clones = np.unique(clone_labels)
    n_clones = len(uniq_clones)

    # First aggregate blocks into atomic bins
    raw_bin_A = np.zeros((n_bins, n_cells), dtype=float)
    raw_bin_B = np.zeros((n_bins, n_cells), dtype=float)
    np.add.at(raw_bin_A, block_to_bin, block_A)
    np.add.at(raw_bin_B, block_to_bin, block_B)

    # Map bins to coarse phasing units (AdaptiveWindows if provided, else 5-bin ~500kb chunks)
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

    sw_p = float(np.clip(cfg.phase_switch_prob, 1e-4, 0.45))
    unit_signs = np.ones(n_units, dtype=int)
    unit_conf = np.ones(n_units, dtype=float)

    i = 0
    while i < n_units:
        ch = unit_chroms[i]
        j = i
        while j < n_units and unit_chroms[j] == ch:
            j += 1
        m = j - i
        if m == 1:
            unit_signs[i] = 1
            unit_conf[i] = 1.0
            i = j
            continue

        J = np.zeros(m - 1, dtype=float)
        v_chr = v_mat[i:j]
        r_chr = clone_R[i:j]
        chi_chr = chi2_stat[i:j]
        inf_thresh = max(4.0, 1.6 * n_clones)

        # Effective reference-panel switch probability per adaptive window (~5-10 blocks)
        avg_bins_per_unit = max(1.0, float(sum(len(unit_bins[u]) for u in range(i, j))) / m)
        p_unit = 0.5 * (1.0 - (1.0 - 2.0 * sw_p) ** avg_bins_per_unit)
        p_unit = float(np.clip(p_unit, 1e-4, 0.45))
        ref_J = 0.5 * float(np.log((1.0 - p_unit) / p_unit))
        J[:] = ref_J

        prev_inf: Optional[int] = None
        for l in range(m):
            if chi_chr[l] >= inf_thresh:
                if prev_inf is not None and (l - prev_inf) <= 2:
                    max_rdr_jump = float(np.max(np.abs(r_chr[l] - r_chr[prev_inf])))
                    # Only stitch across contiguous uniform-RDR segments (avoid flipping independent trans CNAs!)
                    if max_rdr_jump < 0.20:
                        dot = float(np.dot(v_chr[prev_inf], v_chr[l]))
                        norm_prod = float(np.linalg.norm(v_chr[prev_inf]) * np.linalg.norm(v_chr[l]) + 1e-6)
                        cos_sim = dot / norm_prod
                        if abs(cos_sim) > 0.65:
                            strength = min(18.0, 0.45 * np.sqrt(chi_chr[prev_inf] * chi_chr[l])) * cos_sim
                            if l == prev_inf + 1:
                                J[l - 1] += strength
                            else:
                                J[l - 1] += 0.65 * strength
                prev_inf = l

        h0 = 0.25
        dp = np.zeros((m, 2), dtype=float)
        back = np.zeros((m, 2), dtype=int)
        dp[0, 0] = h0
        dp[0, 1] = -h0
        for l in range(1, m):
            jl = J[l - 1]
            s0 = np.array([dp[l - 1, 0] + jl, dp[l - 1, 1] - jl])
            back[l, 0] = int(np.argmax(s0))
            dp[l, 0] = s0[back[l, 0]]
            s1 = np.array([dp[l - 1, 0] - jl, dp[l - 1, 1] + jl])
            back[l, 1] = int(np.argmax(s1))
            dp[l, 1] = s1[back[l, 1]]

        st = int(np.argmax(dp[m - 1]))
        chr_signs = np.empty(m, dtype=int)
        for l in range(m - 1, -1, -1):
            chr_signs[l] = 1 if st == 0 else -1
            st = back[l, st]
        unit_signs[i:j] = chr_signs

        local_support = chi_chr.copy()
        local_support[1:] += np.abs(J)
        local_support[:-1] += np.abs(J)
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
