"""Cell-to-clone clustering modules (V0 4-metric Ward baseline and M1b K=1-capable weighted clustering)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import logsumexp
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.decomposition import TruncatedSVD

from .binning import AdaptiveWindowSet
from .config import CNASeekConfig


@dataclass
class ClusteringOutput:
    """Inferred clone assignments, normal flags, and clone quality metadata."""

    clone_ids: np.ndarray              # (n_cells,) string labels e.g. 'normal', 'clone1', ...
    clone_int: np.ndarray              # (n_cells,) integer indices 0..G-1
    unique_clones: List[str]           # Ordered list of unique clone IDs
    normal_cells: np.ndarray           # (n_cells,) bool mask of normal diploid cells
    normal_clones: Dict[str, bool]     # Map clone_id -> is_normal_clone
    selected_k: int                    # Total number of clones G
    cell_confidence: np.ndarray        # (n_cells,) assignment confidence in [0, 1]


def detect_normal_cells(
    raw_counts: Optional[np.ndarray],
    normal_ref_counts: Optional[np.ndarray],
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    cfg: CNASeekConfig,
    use_allelic_check: bool = True,
) -> np.ndarray:
    """
    Identify normal diploid cells (CNASeek Eq. 16 + optional M1b genome-wide allelic balance check).
    Note: Eq. 16 compares mean-normalized cell coverage vs normal reference coverage; adding
    an allelic imbalance check prevents aneuploid cells with scattered balanced/LOH regions from
    passing if their RDR variance is small, while keeping balanced WGD flagged for M3 ploidy check.
    """
    n_bins, n_cells = rdr.shape
    if raw_counts is not None and normal_ref_counts is not None:
        valid = (normal_ref_counts > 0) & (np.mean(raw_counts, axis=1) > 0)
        if np.sum(valid) > 10:
            n_tilde = normal_ref_counts[valid] / np.mean(normal_ref_counts[valid])
            c_sub = raw_counts[valid].astype(float)
            c_means = np.maximum(np.mean(c_sub, axis=0, keepdims=True), 1e-8)
            r_tilde = c_sub / c_means
            # Coarse-bin smoothing (20-bin blocks = 2 Mb at 100 kb) so low-pass 0.01x Poisson noise
            # does not inflate |r_tilde - n_tilde| above 0.2 on true normal cells!
            block = max(1, int(round(2_000_000 / max(1, cfg.bin_size))))
            n_blk = len(n_tilde) // block
            if n_blk >= 5:
                r_coarse = r_tilde[: n_blk * block].reshape(n_blk, block, n_cells).mean(axis=1)
                n_coarse = n_tilde[: n_blk * block].reshape(n_blk, block).mean(axis=1)[:, None]
                delta = np.mean(np.abs(r_coarse - n_coarse) / np.maximum(n_coarse, 0.1), axis=0)
            else:
                delta = np.mean(np.abs(r_tilde - n_tilde[:, None]) / np.maximum(n_tilde[:, None], 0.1), axis=0)
        else:
            delta = np.mean(np.abs(rdr - 1.0), axis=0)
    else:
        block = max(1, int(round(2_000_000 / max(1, cfg.bin_size))))
        n_blk = n_bins // block
        if n_blk >= 5:
            r_coarse = rdr[: n_blk * block].reshape(n_blk, block, n_cells).mean(axis=1)
            delta = np.mean(np.abs(r_coarse - 1.0), axis=0)
        else:
            delta = np.mean(np.abs(rdr - 1.0), axis=0)

    is_norm = delta < cfg.normal_delta_thresh

    if use_allelic_check:
        # Check coarse 5 Mb allelic balance so pure CNN-LOH tumor clones (RDR == 1.0!) are NEVER miscalled normal!
        block_a = max(1, int(round(5_000_000 / max(1, cfg.bin_size))))
        n_blk_a = n_bins // block_a
        if n_blk_a >= 3:
            A_c = bin_A[: n_blk_a * block_a].reshape(n_blk_a, block_a, n_cells).sum(axis=1)
            B_c = bin_B[: n_blk_a * block_a].reshape(n_blk_a, block_a, n_cells).sum(axis=1)
            N_c = A_c + B_c
            # Excess standardized allelic chi-square per cell: E[(B-A)^2 / N] = 1 under balanced Binomial(N, 0.5)
            from scipy.stats import chi2 as chi2_dist

            valid_n = N_c >= 4
            pass_allelic = np.ones(n_cells, dtype=bool)
            for c in range(n_cells):
                vm = valid_n[:, c]
                df = int(np.sum(vm))
                if df >= 3:
                    stat = float(np.sum(((B_c[vm, c] - A_c[vm, c]) ** 2) / N_c[vm, c]))
                    # 1.3x overdispersion allowance (seq error / amplification), p < 1e-4 rejection
                    pass_allelic[c] = stat < 1.3 * chi2_dist.ppf(0.9999, df)
            is_norm = is_norm & pass_allelic

    return is_norm


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def cluster_cells_v0(
    phi1: np.ndarray,
    phi2: np.ndarray,
    raw_counts: Optional[np.ndarray],
    normal_ref_counts: Optional[np.ndarray],
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    cfg: CNASeekConfig,
    verified_normals: Optional[np.ndarray] = None,
) -> ClusteringOutput:
    """
    Original CNASeek Step 6:
    - Concatenates (phi1, phi2) into 2m features per cell, column-wise z-scores, Ward linkage.
    - Evaluates K in {2, ..., K_max} (never K=1!) via weighted CH + Silhouette + MergeGap + RelGap.
    """
    n_cells = phi1.shape[1]
    if verified_normals is not None and verified_normals.any():
        tumor = ~verified_normals
        clone_int = np.zeros(n_cells, dtype=int)
        confidence = np.ones(n_cells)
        names = ["normal"]
        if tumor.any():
            sub = cluster_cells_v0(
                phi1[:, tumor], phi2[:, tumor], None, normal_ref_counts,
                rdr[:, tumor], bin_A[:, tumor], bin_B[:, tumor], cfg,
            )
            clone_int[tumor] = sub.clone_int + 1
            confidence[tumor] = sub.cell_confidence
            names.extend(f"clone{i}" for i in range(1, sub.selected_k + 1))
        return ClusteringOutput(
            np.asarray(names, dtype=object)[clone_int], clone_int, names, verified_normals,
            {name: name == "normal" for name in names}, len(names), confidence,
        )
    normal_cells = verified_normals
    if normal_cells is None:
        normal_cells = detect_normal_cells(
            raw_counts, normal_ref_counts, rdr, bin_A, bin_B, cfg, use_allelic_check=False,
        )

    if n_cells <= 2:
        c_ids = np.array(["clone1"] * n_cells, dtype=object)
        return ClusteringOutput(
            clone_ids=c_ids,
            clone_int=np.zeros(n_cells, dtype=int),
            unique_clones=["clone1"],
            normal_cells=normal_cells,
            normal_clones={"clone1": bool(np.mean(normal_cells) >= cfg.normal_clone_frac)},
            selected_k=1,
            cell_confidence=np.ones(n_cells, dtype=float),
        )

    X = np.hstack([phi1.T, phi2.T])  # (n_cells, 2*n_bins)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    X_z = (X - mean) / std

    Z = linkage(X_z, method="ward")
    heights = Z[:, 2]  # length n_cells - 1; merge at index (n_cells - K) transitions K -> K-1

    k_upper = min(cfg.k_max, n_cells - 1)
    cand_ks = list(range(2, max(3, k_upper + 1)))

    ch_scores, sil_scores, gaps, rel_gaps = [], [], [], []
    labels_by_k = {}
    for K in cand_ks:
        lbl = fcluster(Z, t=K, criterion="maxclust")
        labels_by_k[K] = lbl
        if len(np.unique(lbl)) < 2:
            ch_scores.append(0.0)
            sil_scores.append(-1.0)
        else:
            ch_scores.append(float(calinski_harabasz_score(X_z, lbl)))
            sil_scores.append(float(silhouette_score(X_z, lbl)))

        # h_K is height creating K clusters: Z[n_cells - K - 1, 2]; h_{K-1} is Z[n_cells - K, 2]
        h_km1 = float(heights[n_cells - K])
        h_k = float(heights[n_cells - K - 1]) if (n_cells - K - 1) >= 0 else 0.0
        gap = max(0.0, h_km1 - h_k)
        gaps.append(gap)
        rel_gaps.append(gap / max(h_k, 1e-6))

    w1, w2, w3, w4 = cfg.metric_weights
    comb = (
        w1 * _minmax_norm(np.array(ch_scores))
        + w2 * _minmax_norm(np.array(sil_scores))
        + w3 * _minmax_norm(np.array(gaps))
        + w4 * _minmax_norm(np.array(rel_gaps))
    )
    best_idx = int(np.argmax(comb))
    best_k = cand_ks[best_idx]
    raw_lbl = labels_by_k[best_k]

    # Name clones and identify normal clones per CNASeek Step 7a
    uniq_raw = np.unique(raw_lbl)
    clone_ids = np.empty(n_cells, dtype=object)
    normal_clones: Dict[str, bool] = {}
    tumor_idx = 1
    norm_assigned = False
    ordered_clones: List[str] = []

    for r in uniq_raw:
        mask = raw_lbl == r
        is_norm_clone = float(np.mean(normal_cells[mask])) >= cfg.normal_clone_frac
        if is_norm_clone and not norm_assigned:
            cname = "normal"
            norm_assigned = True
        elif is_norm_clone:
            cname = f"normal_{r}"
        else:
            cname = f"clone{tumor_idx}"
            tumor_idx += 1
        clone_ids[mask] = cname
        normal_clones[cname] = is_norm_clone
        ordered_clones.append(cname)

    clone_to_int = {c: idx for idx, c in enumerate(ordered_clones)}
    clone_int = np.array([clone_to_int[c] for c in clone_ids], dtype=int)
    return ClusteringOutput(
        clone_ids=clone_ids,
        clone_int=clone_int,
        unique_clones=ordered_clones,
        normal_cells=normal_cells,
        normal_clones=normal_clones,
        selected_k=len(ordered_clones),
        cell_confidence=np.full(n_cells, 0.8, dtype=float),
    )


def _build_m1_cell_features(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    windows: AdaptiveWindowSet,
) -> Tuple[np.ndarray, float]:
    """
    Construct precision-weighted, noise-floor-calibrated cell features over adaptive windows.
    Avoids V0's fatal column-z-score bug (which amplifies diploid noise bins to unit variance!).
    Returns (X_feat of shape (n_cells, n_features), excess_signal_ratio).
    """
    n_cells = rdr.shape[1]
    n_win = windows.n_windows

    win_rdr = np.zeros((n_win, n_cells), dtype=float)
    win_imb = np.zeros((n_win, n_cells), dtype=float)  # Signed allelic dosage contrast
    win_len = np.zeros(n_win, dtype=float)
    win_snp_n = np.zeros((n_win, n_cells), dtype=float)

    for w_idx, b_arr in enumerate(windows.window_bins):
        win_len[w_idx] = float(len(b_arr))
        r_w = np.mean(rdr[b_arr], axis=0)
        A_w = np.sum(bin_A[b_arr], axis=0)
        B_w = np.sum(bin_B[b_arr], axis=0)
        N_w = A_w + B_w
        win_rdr[w_idx] = r_w
        win_snp_n[w_idx] = N_w
        # Shrink noisy low-count BAF smoothly toward 0.5: (B - A) / (N + 4)
        baf_shrunk_diff = (B_w - A_w) / (N_w + 4.0)
        win_imb[w_idx] = r_w * baf_shrunk_diff

    # Estimate sampling noise floor per window from median absolute cell-to-median differences
    # Across adjacent windows in the same cell, pure Poisson noise fluctuates independently while
    # true clonal CNAs persist across windows AND produce across-cell variance > within-window noise!
    if n_win > 2:
        # High-frequency window-to-window diff along genome estimates per-cell noise variance
        diff_rdr = np.diff(win_rdr, axis=0)
        noise_var_rdr = 0.5 * float(np.median(np.var(diff_rdr, axis=1))) + 1e-5
        diff_imb = np.diff(win_imb, axis=0)
        noise_var_imb = 0.5 * float(np.median(np.var(diff_imb, axis=1))) + 1e-5
    else:
        noise_var_rdr = 0.02
        noise_var_imb = 0.01

    var_rdr = np.var(win_rdr, axis=1)
    var_imb = np.var(win_imb, axis=1)

    # Excess variance shrinkage weight (James-Stein / Wiener filter per window!)
    # Diploid quiet windows get weight ~0; true subclonal RDR or mirrored BAF windows get weight ~1!
    snr_rdr = np.maximum(0.0, var_rdr - 1.15 * noise_var_rdr) / (var_rdr + 1e-6)
    snr_imb = np.maximum(0.0, var_imb - 1.15 * noise_var_imb) / (var_imb + 1e-6)

    len_w = np.sqrt(win_len / np.mean(win_len))
    f_rdr = (win_rdr - np.mean(win_rdr, axis=1, keepdims=True)) * (np.sqrt(snr_rdr) * len_w)[:, None]
    f_imb = (win_imb - np.mean(win_imb, axis=1, keepdims=True)) * (np.sqrt(snr_imb) * len_w * 1.6)[:, None]

    excess_ratio = float(
        (np.mean(np.maximum(0.0, var_rdr - noise_var_rdr)) / noise_var_rdr)
        + (np.mean(np.maximum(0.0, var_imb - noise_var_imb)) / noise_var_imb)
    )

    X_raw = np.hstack([f_rdr.T, f_imb.T])  # (n_cells, 2 * n_win)

    # Denoise with TruncatedSVD if dimensionality is large relative to cells
    max_comp = min(25, n_cells - 1, X_raw.shape[1] - 1)
    if max_comp >= 3 and np.sum(X_raw ** 2) > 1e-8:
        svd = TruncatedSVD(n_components=max_comp, random_state=42)
        X_svd = svd.fit_transform(X_raw)
        return X_svd, excess_ratio
    return X_raw, excess_ratio


def _merge_tiny_clusters(X: np.ndarray, lbl: np.ndarray, min_cells: int) -> np.ndarray:
    """Merge clusters smaller than min_cells into their nearest valid cluster centroid."""
    lbl = lbl.copy()
    while True:
        uniq, cnts = np.unique(lbl, return_counts=True)
        if len(uniq) <= 1:
            break
        tiny = uniq[cnts < min_cells]
        if len(tiny) == 0:
            break
        valid = uniq[cnts >= min_cells]
        if len(valid) == 0:
            lbl[:] = uniq[int(np.argmax(cnts))]
            break
        t_cl = tiny[0]
        t_center = X[lbl == t_cl].mean(axis=0)
        best_v = valid[0]
        best_dist = float("inf")
        for v in valid:
            d = float(np.sum((X[lbl == v].mean(axis=0) - t_center) ** 2))
            if d < best_dist:
                best_dist = d
                best_v = v
        lbl[lbl == t_cl] = best_v
    # Relabel 1..K'
    _, inv = np.unique(lbl, return_inverse=True)
    return inv + 1


def _split_flat_library_sizes(lib_sizes: np.ndarray, min_clone_cells: int) -> np.ndarray:
    """Return upper-mixture membership when log libraries support two distinct modes."""
    upper = np.zeros(len(lib_sizes), dtype=bool)
    valid = lib_sizes > 0
    x = np.log(lib_sizes[valid])
    n = len(x)
    if n < max(2, 2 * min_clone_cells):
        return upper

    variance_floor = 0.05**2
    variance = max(float(np.var(x)), variance_floor)
    ll_one = -0.5 * np.sum(np.log(2.0 * np.pi * variance) + (x - x.mean())**2 / variance)
    best_ll = -np.inf
    best_means = best_density = None
    for q in (0.15, 0.30, 0.50, 0.70, 0.85):
        # Start at several empirical splits to handle unbalanced clone sizes.
        low = x <= np.quantile(x, q)
        if low.all() or not low.any():
            continue
        means = np.array([x[low].mean(), x[~low].mean()])
        variances = np.full(2, variance)
        weights = np.array([low.mean(), (~low).mean()])
        last_ll = -np.inf
        for _ in range(100):
            log_density = np.log(weights) - 0.5 * (
                np.log(2.0 * np.pi * variances) + (x[:, None] - means)**2 / variances
            )
            log_total = logsumexp(log_density, axis=1)
            ll = float(log_total.sum())
            if ll - last_ll < 1e-8:
                break
            last_ll = ll
            responsibility = np.exp(log_density - log_total[:, None])
            mass = np.maximum(responsibility.sum(axis=0), 1e-12)
            means = (responsibility * x[:, None]).sum(axis=0) / mass
            variances = np.maximum(
                (responsibility * (x[:, None] - means)**2).sum(axis=0) / mass, variance_floor,
            )
            weights = mass / mass.sum()
        if ll > best_ll:
            best_ll, best_means, best_density = ll, means, log_density

    if best_means is None or 2.0 * (best_ll - ll_one) <= 3.0 * np.log(n) + 6.0:
        return upper
    hi = np.argmax(best_means)
    members = np.argmax(best_density, axis=1) == hi
    if np.ptp(best_means) >= np.log(1.50) and min(members.sum(), (~members).sum()) >= min_clone_cells:
        upper[valid] = members
    return upper


def cluster_cells_m1(
    rdr: np.ndarray,
    bin_A: np.ndarray,
    bin_B: np.ndarray,
    raw_counts: Optional[np.ndarray],
    normal_ref_counts: Optional[np.ndarray],
    windows: AdaptiveWindowSet,
    cfg: CNASeekConfig,
    verified_normals: Optional[np.ndarray] = None,
) -> ClusteringOutput:
    """
    M1b Uncertainty-Weighted, K=1-Capable Cell Clustering:
    1. Separates normal diploid cells cleanly using both coarse RDR and allelic balance.
    2. Extracts Wiener-shrunk + SVD-denoised adaptive-window RDR & signed-BAF features on tumor cells.
    3. Applies a K=1 homogeneity gate so monoclonal populations are not over-partitioned.
    4. Selects tumor clone count K_tumor via penalized variance-explained (BIC) + Silhouette + MergeGap,
       protecting rare subclones (>= min_clone_cells) while absorbing single-cell noise outliers.
    """
    n_cells = rdr.shape[1]
    pure_wgd_cells = np.zeros(n_cells, dtype=bool)
    if verified_normals is not None:
        normal_cells = verified_normals.copy()
    else:
        normal_cells = detect_normal_cells(
            raw_counts, normal_ref_counts, rdr, bin_A, bin_B, cfg, use_allelic_check=True,
        )
        if raw_counts is not None:
            pure_wgd_cells[normal_cells] = _split_flat_library_sizes(
                raw_counts[:, normal_cells].sum(axis=0), cfg.min_clone_cells,
            )
            normal_cells &= ~pure_wgd_cells

    n_norm = int(np.sum(normal_cells))
    has_normal_group = n_norm > 0 if verified_normals is not None else n_norm >= max(2, cfg.min_clone_cells // 2)
    has_pure_wgd_group = pure_wgd_cells.any()
    # An inferred normal group can absorb isolated low-confidence outliers.
    if (verified_normals is None and has_normal_group and not has_pure_wgd_group
            and 0 < n_cells - n_norm < cfg.min_clone_cells):
        normal_cells[:] = True
    tumor_mask = ~(normal_cells | pure_wgd_cells) if has_normal_group else ~pure_wgd_cells
    n_tumor = int(np.sum(tumor_mask))

    # Case 1: All cells are normal diploid (or normal + pure WGD only)!
    if n_tumor == 0:
        if has_pure_wgd_group:
            c_ids = np.where(pure_wgd_cells, "clone1", "normal").astype(object)
            ordered = (["normal"] if has_normal_group else []) + ["clone1"]
            c2i = {c: idx for idx, c in enumerate(ordered)}
            return ClusteringOutput(
                clone_ids=c_ids,
                clone_int=np.array([c2i[c] for c in c_ids], dtype=int),
                unique_clones=ordered,
                normal_cells=normal_cells,
                normal_clones={c: (c == "normal") for c in ordered},
                selected_k=len(ordered),
                cell_confidence=np.ones(n_cells, dtype=float),
            )
        c_ids = np.array(["normal"] * n_cells, dtype=object)
        return ClusteringOutput(
            clone_ids=c_ids,
            clone_int=np.zeros(n_cells, dtype=int),
            unique_clones=["normal"],
            normal_cells=normal_cells,
            normal_clones={"normal": True},
            selected_k=1,
            cell_confidence=np.ones(n_cells, dtype=float),
        )

    # Case 2: Too few aneuploid tumor cells to split further
    if n_tumor < 2 * max(2, cfg.min_clone_cells):
        ordered = []
        c_ids = np.empty(n_cells, dtype=object)
        if has_normal_group:
            c_ids[normal_cells] = "normal"
            ordered.append("normal")
        t_idx = 1
        if has_pure_wgd_group:
            c_ids[pure_wgd_cells] = f"clone{t_idx}"
            ordered.append(f"clone{t_idx}")
            t_idx += 1
        c_ids[tumor_mask] = f"clone{t_idx}"
        ordered.append(f"clone{t_idx}")
        c2i = {c: idx for idx, c in enumerate(ordered)}
        return ClusteringOutput(
            clone_ids=c_ids,
            clone_int=np.array([c2i[c] for c in c_ids], dtype=int),
            unique_clones=ordered,
            normal_cells=normal_cells,
            normal_clones={c: (c == "normal") for c in ordered},
            selected_k=len(ordered),
            cell_confidence=np.full(n_cells, 0.95, dtype=float),
        )

    # Extract Wiener-shrunk denoised features on tumor cells
    X_tum, excess_ratio = _build_m1_cell_features(
        rdr[:, tumor_mask], bin_A[:, tumor_mask], bin_B[:, tumor_mask], windows
    )

    total_ss = float(np.sum((X_tum - X_tum.mean(axis=0, keepdims=True)) ** 2))

    # K=1 homogeneity gate: if Wiener-shrunk features have near-zero excess biological variance, K_tumor = 1!
    if cfg.allow_k1 and (total_ss < 1e-6 or excess_ratio < 0.08):
        ordered = []
        c_ids = np.empty(n_cells, dtype=object)
        if has_normal_group:
            c_ids[normal_cells] = "normal"
            ordered.append("normal")
        t_idx = 1
        if has_pure_wgd_group:
            c_ids[pure_wgd_cells] = f"clone{t_idx}"
            ordered.append(f"clone{t_idx}")
            t_idx += 1
        c_ids[tumor_mask] = f"clone{t_idx}"
        ordered.append(f"clone{t_idx}")
        c2i = {c: idx for idx, c in enumerate(ordered)}
        return ClusteringOutput(
            clone_ids=c_ids,
            clone_int=np.array([c2i[c] for c in c_ids], dtype=int),
            unique_clones=ordered,
            normal_cells=normal_cells,
            normal_clones={c: (c == "normal") for c in ordered},
            selected_k=len(ordered),
            cell_confidence=np.full(n_cells, 0.95, dtype=float),
        )

    Z = linkage(X_tum, method="ward")
    heights = Z[:, 2]
    reserved_k = (1 if has_normal_group else 0) + (1 if has_pure_wgd_group else 0)
    max_kt = min(cfg.k_max - reserved_k, n_tumor // max(2, cfg.min_clone_cells))
    max_kt = max(2, min(max_kt, n_tumor - 1))
    cand_ks = list(range(2, max_kt + 1))

    eff_dim = max(2.0, min(12.0, float(X_tum.shape[1])))
    best_k = 1
    best_lbl = np.ones(n_tumor, dtype=int)

    sil_list, bic_list, gap_list = [], [], []
    lbl_dict = {}
    valid_ks = []

    for K in cand_ks:
        lbl_raw = fcluster(Z, t=K, criterion="maxclust")
        lbl = _merge_tiny_clusters(X_tum, lbl_raw, min_cells=cfg.min_clone_cells)
        k_eff = len(np.unique(lbl))
        if k_eff < 2 or k_eff in lbl_dict:
            continue
        valid_ks.append(k_eff)
        lbl_dict[k_eff] = lbl

        # Within-cluster sum of squares
        wss = 0.0
        for g in np.unique(lbl):
            sub = X_tum[lbl == g]
            wss += float(np.sum((sub - sub.mean(axis=0, keepdims=True)) ** 2))
        wss = max(wss, 1e-8)

        # Gaussian BIC improvement relative to K=1:
        # -n * d_eff * log(wss / total_ss) - k_eff * d_eff * log(n)
        bic_gain = n_tumor * eff_dim * np.log(total_ss / wss) - (k_eff - 1) * eff_dim * 1.35 * np.log(n_tumor)
        sil = float(silhouette_score(X_tum, lbl))
        h_km1 = float(heights[n_tumor - min(K, n_tumor - 1)])
        h_k = float(heights[n_tumor - min(K, n_tumor - 1) - 1]) if (n_tumor - K - 1) >= 0 else 0.0
        gap = max(0.0, h_km1 - h_k)

        bic_list.append(bic_gain)
        sil_list.append(sil)
        gap_list.append(gap)

    if valid_ks:
        bic_arr = np.array(bic_list)
        sil_arr = np.array(sil_list)
        gap_arr = np.array(gap_list)

        # K=1 check against best split: require positive BIC gain AND reasonable silhouette
        if cfg.allow_k1 and (np.max(bic_arr) <= 0.0 or np.max(sil_arr) < 0.11):
            best_lbl = np.ones(n_tumor, dtype=int)
        else:
            score = (
                0.50 * _minmax_norm(bic_arr)
                + 0.30 * _minmax_norm(sil_arr)
                + 0.20 * _minmax_norm(gap_arr)
            )
            # Filter out candidates with negative BIC gain if positive ones exist
            if np.any(bic_arr > 0):
                score = np.where(bic_arr > 0, score, -1.0)
            best_k = valid_ks[int(np.argmax(score))]
            best_lbl = lbl_dict[best_k]

    # Assemble final cell labels
    clone_ids = np.empty(n_cells, dtype=object)
    ordered_clones: List[str] = []
    normal_clones: Dict[str, bool] = {}

    if has_normal_group:
        clone_ids[normal_cells] = "normal"
        ordered_clones.append("normal")
        normal_clones["normal"] = True

    next_clone_num = 1
    if has_pure_wgd_group:
        cname = f"clone{next_clone_num}"
        clone_ids[pure_wgd_cells] = cname
        ordered_clones.append(cname)
        normal_clones[cname] = False
        next_clone_num += 1

    tum_indices = np.where(tumor_mask)[0]
    for idx_g, g in enumerate(np.unique(best_lbl), start=next_clone_num):
        cname = f"clone{idx_g}"
        clone_ids[tum_indices[best_lbl == g]] = cname
        ordered_clones.append(cname)
        normal_clones[cname] = False

    c2i = {c: idx for idx, c in enumerate(ordered_clones)}
    clone_int = np.array([c2i[c] for c in clone_ids], dtype=int)

    # Compute per-cell distance-based membership confidence
    conf = np.ones(n_cells, dtype=float)
    if len( np.unique(best_lbl) ) >= 2:
        centroids = np.array([X_tum[best_lbl == g].mean(axis=0) for g in np.unique(best_lbl)])
        dists = np.sum((X_tum[:, None, :] - centroids[None, :, :]) ** 2, axis=2)  # (n_tumor, K_t)
        d_sorted = np.sort(dists, axis=1)
        margin = (d_sorted[:, 1] - d_sorted[:, 0]) / (d_sorted[:, 1] + 1e-6)
        conf[tum_indices] = np.clip(0.5 + 0.5 * margin, 0.5, 1.0)

    return ClusteringOutput(
        clone_ids=clone_ids,
        clone_int=clone_int,
        unique_clones=ordered_clones,
        normal_cells=normal_cells,
        normal_clones=normal_clones,
        selected_k=len(ordered_clones),
        cell_confidence=conf,
    )
