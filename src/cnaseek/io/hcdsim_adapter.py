"""Count-level HCDSIM simulation with optional, lazy HCDSIM loading."""

from collections import deque
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import os
from pathlib import Path
import random
import sys
from threading import RLock
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, norm

from ..binning import generate_reference_bins, parse_regions
from ..pipeline import CNASeekInput, CNASeekPipeline


_HCDSIM_LOCK = RLock()


def resolve_hcdsim(hcdsim_src: Optional[str] = None):
    """Load HCDSIM's tree and utility modules from a source tree or an installation."""
    candidates = []
    for source in (hcdsim_src, os.environ.get("HCDSIM_SRC")):
        if source:
            path = Path(source).expanduser().resolve()
            if path not in candidates:
                candidates.append(path)
    errors = []
    with _HCDSIM_LOCK:
        for path in [*candidates, None]:
            label = str(path) if path is not None else "installed hcdsim"
            search = [str(path), str(path / "src")] if path is not None else None
            spec = PathFinder.find_spec("hcdsim", search)
            if spec is None:
                errors.append(f"{label}: hcdsim package not found")
                continue

            previous = {
                name: module for name, module in sys.modules.copy().items()
                if name == "hcdsim" or name.startswith("hcdsim.")
            }
            loaded_spec = getattr(previous.get("hcdsim"), "__spec__", None)
            try:
                if loaded_spec is None or loaded_spec.origin != spec.origin:
                    for name in previous:
                        sys.modules.pop(name, None)
                    package = module_from_spec(spec)
                    sys.modules["hcdsim"] = package
                    if spec.loader is not None:
                        spec.loader.exec_module(package)
                tree = import_module("hcdsim.beta_splitting_model_tree")
                utils = import_module("hcdsim.utils")
                return tree, utils
            except (ImportError, OSError) as error:
                errors.append(f"{label}: {error}")
            except BaseException:
                _restore_hcdsim_modules(previous)
                raise
            _restore_hcdsim_modules(previous)

    raise ImportError(
        "Unable to load HCDSIM. Install hcdsim and its dependencies, or pass "
        "--hcdsim-src / set HCDSIM_SRC to an HCDSIM checkout or src directory. "
        f"Resolution attempts: {'; '.join(errors)}"
    )


def _restore_hcdsim_modules(previous):
    for name in sys.modules.copy():
        if name == "hcdsim" or name.startswith("hcdsim."):
            sys.modules.pop(name, None)
    sys.modules.update(previous)


def _sample_correlated_beta(
    n_bins: int,
    alpha: float,
    beta_param: float,
    corr_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast AR(1) Gaussian copula -> Beta(alpha, beta) spatial coverage bias matching HCDSIM."""
    rho = float(np.exp(-1.0 / max(corr_len, 1e-3)))
    z = np.empty(n_bins, dtype=float)
    eps = rng.standard_normal(n_bins)
    z[0] = eps[0]
    scale = np.sqrt(max(0.0, 1.0 - rho ** 2))
    for i in range(1, n_bins):
        z[i] = rho * z[i - 1] + scale * eps[i]
    u = np.clip(norm.cdf(z), 1e-6, 1.0 - 1e-6)
    b = beta_dist.ppf(u, alpha, beta_param)
    return b / np.maximum(np.mean(b), 1e-6)


def _mixture_poisson(weights: List[float], lambdas: List[int], rng: np.random.Generator) -> int:
    comp = int(rng.choice(len(lambdas), p=weights))
    return max(1, int(rng.poisson(lambdas[comp])))


def simulate_hcdsim_dataset(
    outdir: Optional[str] = None,
    chromosomes: Optional[List[str]] = None,
    bin_size: int = 100_000,
    clone_no: int = 6,
    cell_no: int = 180,
    tree_mode: int = 2,
    cell_coverage: float = 0.02,
    wgd: bool = True,
    max_ploidy: int = 4,
    max_cna_value: int = 8,
    chrom_cna_no: int = 2,
    chrom_arm_rate: float = 0.75,
    loh_cna_no: int = 8,
    cna_prob: float = 0.015,
    del_prob: float = 0.25,
    unique_ratio: float = 0.5,
    phase_switch_prob: float = 0.015,
    snp_ratio: float = 0.001,
    heho_ratio: float = 0.67,
    read_len: int = 150,
    lorenz_x: float = 0.5,
    lorenz_y: float = 0.32,
    seed: int = 6,
    hcdsim_src: Optional[str] = None,
) -> Tuple[CNASeekInput, Dict[str, object]]:
    """
    Generate a complete HCDSIM benchmark dataset using HCDSIM's official Beta-Splitting Tree
    and 11-event evolutionary hcCNA rules + count-level Lorenz-Beta spatial sequencing physics!
    Optionally writes full HCDSIM/HCBench ground-truth files to `outdir`.
    """
    bsm, hutils = resolve_hcdsim(hcdsim_src)

    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    ref_bins = generate_reference_bins(bin_size=bin_size, genome="hg38", chromosomes=chromosomes)
    n_bins = len(ref_bins)
    all_chroms = ref_bins["chrom"].unique().tolist()
    chrom_cna_no = min(chrom_cna_no, len(all_chroms))

    # 1. Build clonal lineage tree with HCDSIM's official beta-splitting model
    root = bsm.generate_tree_beta(
        cell_num=cell_no,
        num_clones=clone_no - 1,
        alpha=10.0,
        beta=10.0,
        treedepth=4,
        treedepthsigma=0.5,
        max_children=4,
        balance_factor=0.8,
        mode=tree_mode,
        seed=seed,
        jitter=0.05,
    )

    weights = [0.3, 0.4, 0.2, 0.1]
    lambdas = [5, 20, 100, 300] if bin_size <= 200_000 else [2, 4, 8, 15]
    cna_copy_param = 0.5

    # Simulate heterozygous SNP density per bin (with realistic centromere/telomere SNP deserts!)
    mean_het_snps_per_bin = bin_size * snp_ratio * heho_ratio  # ~67 SNPs per 100 kb
    in_centro = ref_bins["in_centromere"].to_numpy()
    snp_mult = rng.gamma(shape=3.0, scale=1.0 / 3.0, size=n_bins)
    snp_mult[in_centro] = 0.0  # Centromere gaps have 0 heterozygous SNPs
    # Inject ~2% natural SNP-desert stretches to test false-LOH robustness
    for _ in range(max(1, len(all_chroms) // 2)):
        d_start = int(rng.integers(0, max(1, n_bins - 6)))
        snp_mult[d_start : min(n_bins, d_start + 4)] = 0.0
    het_snps_bin = rng.poisson(mean_het_snps_per_bin * snp_mult)
    het_eligible = het_snps_bin > 0

    chroms_arr = ref_bins["chrom"].to_numpy()
    arms_arr = ref_bins["arm"].to_numpy()
    starts_arr = ref_bins["start"].to_numpy(int)
    ends_arr = ref_bins["end"].to_numpy(int)

    # Retry loop matching HCDSIM.gprofile() to guarantee >= 2 mirrored subclonal CNA regions
    for _attempt in range(5):
        root.maternal_cnas = [1] * n_bins
        root.paternal_cnas = [1] * n_bins
        root.changes = []
        root.cna_status = [None] * n_bins

        queue = deque(root.children)
        wgd_placed = False

        while queue:
            clone = queue.popleft()
            parent = clone.parent
            clone.maternal_cnas = parent.maternal_cnas.copy()
            clone.paternal_cnas = parent.paternal_cnas.copy()
            clone.cna_status = parent.cna_status.copy()
            clone.changes = []

            if clone.depth == 1 and wgd and not wgd_placed:
                cna_copies = max(2, int(max_ploidy // 2))
                clone.maternal_cnas = [cna_copies] * n_bins
                clone.paternal_cnas = [cna_copies] * n_bins
                clone.cna_status = ["wgd"] * n_bins
                for ch in all_chroms:
                    ch_m = chroms_arr == ch
                    s_p, e_p = int(starts_arr[ch_m].min()), int(ends_arr[ch_m].max())
                    for hap_str in ("maternal", "paternal"):
                        clone.changes.append(
                            ["normal", clone.name, hap_str, "WGD", f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"1->{cna_copies}"]
                        )
                wgd_placed = True
                queue.extend(clone.children)
                continue

            parent_is_wgd = any(
                (st[0] if isinstance(st, tuple) else st) in ("wgd", "post-wgd")
                for st in parent.cna_status
                if st is not None
            )

            if parent_is_wgd:
                # Post-WGD focal/medium gains AND post-WGD single-allele losses (e.g. 2|2 -> 3|2 or 2|1 or 2|0)
                i = 0
                ev_id = 1000
                while i < n_bins:
                    if clone.cna_status[i] == "wgd" and rng.random() < (cna_prob * 0.25):
                        span_len = _mixture_poisson(weights, lambdas, rng)
                        span = []
                        for k in range(i, min(n_bins, i + span_len)):
                            if chroms_arr[k] != chroms_arr[i] or clone.cna_status[k] != "wgd":
                                break
                            span.append(k)
                        if span:
                            pm, pp = parent.maternal_cnas[i], parent.paternal_cnas[i]
                            if rng.random() < 0.35:
                                # Post-WGD allele loss (e.g. 2|2 -> 2|1 or 2|0)
                                loss_amt = 1 if rng.random() < 0.75 else pm
                                if rng.random() < 0.5:
                                    nm, np_ = max(0, pm - loss_amt), pp
                                else:
                                    nm, np_ = pm, max(0, pp - loss_amt)
                            else:
                                gain_amt = min(int(rng.geometric(cna_copy_param)), 3)
                                if rng.random() < 0.5:
                                    nm, np_ = min(max_cna_value, pm + gain_amt), pp
                                else:
                                    nm, np_ = pm, min(max_cna_value, pp + gain_amt)
                            for idx in span:
                                clone.maternal_cnas[idx] = nm
                                clone.paternal_cnas[idx] = np_
                                clone.cna_status[idx] = ("post-wgd", len(span), ev_id)
                            s_p, e_p = int(starts_arr[span[0]]), int(ends_arr[span[-1]])
                            ch = str(chroms_arr[span[0]])
                            if nm != pm:
                                tp = "DEL" if nm == 0 and np_ == 0 else ("CNG_LOH" if nm == 0 else "DUP")
                                clone.changes.append([parent.name, clone.name, "maternal", tp, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"{pm}->{nm}"])
                            if np_ != pp:
                                tp = "DEL" if nm == 0 and np_ == 0 else ("CNG_LOH" if np_ == 0 else "DUP")
                                clone.changes.append([parent.name, clone.name, "paternal", tp, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"{pp}->{np_}"])
                            ev_id += 1
                            i += len(span)
                            continue
                    i += 1
                queue.extend(clone.children)
                continue

            ev_id = 1
            # Depth 1: place arm-level & whole-chromosome CNAs
            if clone.depth == 1 and chrom_cna_no > 0:
                chosen_ch = rng.choice(all_chroms, size=chrom_cna_no, replace=False)
                for ch in chosen_ch:
                    if rng.random() < chrom_arm_rate:
                        arm_pick = "p" if rng.random() < 0.5 else "q"
                        idxs = np.where((chroms_arr == ch) & (arms_arr == arm_pick))[0]
                        tag = "chrom-arm-cna"
                    else:
                        idxs = np.where(chroms_arr == ch)[0]
                        tag = "whole-chrom-cna"
                    if len(idxs) > 0:
                        for idx in idxs:
                            clone.cna_status[idx] = (tag, len(idxs), ev_id)
                        ev_id += 1

            # Place LOH events (CNL_LOH, CNN_LOH, CNG_LOH)
            n_cnl = loh_cna_no // 3
            loh_types = ["cnl"] * n_cnl + ["cnn"] * (loh_cna_no - n_cnl)
            rng.shuffle(loh_types)
            free_pool = [idx for idx in range(n_bins) if clone.cna_status[idx] is None and het_eligible[idx]]
            for lt in loh_types:
                if not free_pool:
                    break
                for _try in range(25):
                    st_i = int(rng.choice(free_pool))
                    sp_len = _mixture_poisson(weights, lambdas, rng)
                    span = []
                    ok = True
                    for k in range(st_i, min(n_bins, st_i + sp_len)):
                        if chroms_arr[k] != chroms_arr[st_i]:
                            break
                        if clone.cna_status[k] is not None:
                            ok = False
                            break
                        span.append(k)
                    if ok and len(span) >= 2 and np.any(het_eligible[span]):
                        for k in span:
                            clone.cna_status[k] = (lt, len(span), ev_id)
                        ev_id += 1
                        break

            # Place regular focal/medium/broad DEL and DUP events
            i = 0
            while i < n_bins:
                if clone.cna_status[i] is None and rng.random() < cna_prob:
                    sp_len = _mixture_poisson(weights, lambdas, rng)
                    span = []
                    ok = True
                    for k in range(i, min(n_bins, i + sp_len)):
                        if chroms_arr[k] != chroms_arr[i]:
                            break
                        if clone.cna_status[k] is not None:
                            ok = False
                            break
                        span.append(k)
                    if ok and len(span) >= 2:
                        for k in span:
                            clone.cna_status[k] = ("cna", len(span), ev_id)
                        ev_id += 1
                        i += len(span)
                        continue
                i += 1

            # Materialize new events on this clone
            seen_ev = set()
            i = 0
            while i < n_bins:
                st = clone.cna_status[i]
                if st is None or st == parent.cna_status[i] or not isinstance(st, tuple):
                    i += 1
                    continue
                ctype, num_w, eid = st
                if eid in seen_ev:
                    i += 1
                    continue
                seen_ev.add(eid)
                span = [
                    k for k in range(i, min(n_bins, i + num_w))
                    if isinstance(clone.cna_status[k], tuple) and clone.cna_status[k][2] == eid
                ]
                ch = str(chroms_arr[span[0]])
                s_p, e_p = int(starts_arr[span[0]]), int(ends_arr[span[-1]])
                pm, pp = parent.maternal_cnas[span[0]], parent.paternal_cnas[span[0]]

                if ctype == "cnl":
                    m_c, p_c = (pm, 0) if rng.random() < 0.5 else (0, pp)
                    tp_m = tp_p = "CNL_LOH"
                elif ctype == "cnn":
                    copies = int(np.clip(rng.geometric(cna_copy_param), 2, min(5, max_cna_value)))
                    m_c, p_c = (copies, 0) if rng.random() < 0.5 else (0, copies)
                    tp_m = tp_p = "CNN_LOH" if copies == 2 else "CNG_LOH"
                else:
                    m_c = 0 if rng.random() < del_prob else int(min(rng.geometric(cna_copy_param), max_cna_value))
                    if rng.random() < del_prob:
                        p_c = 0
                    elif m_c == 1:
                        p_c = int(min(rng.geometric(cna_copy_param), 2, max(1, max_cna_value - m_c)))
                    else:
                        p_c = int(min(rng.geometric(cna_copy_param), max(1, max_cna_value - m_c)))
                    if m_c == 1 and p_c == 1:
                        if rng.random() < 0.5:
                            m_c = 2
                        else:
                            p_c = 2
                    if ctype == "chrom-arm-cna":
                        tp_m = "ARM_DEL" if m_c == 0 else "ARM_DUP"
                        tp_p = "ARM_DEL" if p_c == 0 else "ARM_DUP"
                    elif ctype == "whole-chrom-cna":
                        tp_m = "WCL" if m_c == 0 else "WCD"
                        tp_p = "WCL" if p_c == 0 else "WCD"
                    elif (m_c == 0) ^ (p_c == 0):
                        tot_c = m_c + p_c
                        tp_m = tp_p = "CNL_LOH" if tot_c == 1 else ("CNN_LOH" if tot_c == 2 else "CNG_LOH")
                    else:
                        tp_m = "DEL" if m_c == 0 else "DUP"
                        tp_p = "DEL" if p_c == 0 else "DUP"

                for k in span:
                    clone.maternal_cnas[k] = m_c
                    clone.paternal_cnas[k] = p_c
                if m_c != pm:
                    clone.changes.append([parent.name, clone.name, "maternal", tp_m, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"{pm}->{m_c}"])
                if p_c != pp:
                    clone.changes.append([parent.name, clone.name, "paternal", tp_p, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"{pp}->{p_c}"])
                i += len(span)

            queue.extend(clone.children)

        # Guarantee at least 2 explicit mirrored-subclonal-CNA regions across sibling/divergent tumor clones
        all_nodes = bsm.collect_all_nodes(root)
        tumor_nodes = [nd for nd in all_nodes if nd.name != "normal" and not all(x >= 2 for x in nd.maternal_cnas)]
        if len(tumor_nodes) >= 2:
            c1_nd, c2_nd = tumor_nodes[0], tumor_nodes[1]
            # Find two clean diploid stretches to place guaranteed focal & medium mirrored CNAs
            shared_free = [
                idx for idx in range(n_bins)
                if c1_nd.maternal_cnas[idx] == 1 and c1_nd.paternal_cnas[idx] == 1
                and c2_nd.maternal_cnas[idx] == 1 and c2_nd.paternal_cnas[idx] == 1
                and het_eligible[idx]
            ]
            if len(shared_free) > 60:
                for m_len, m_state in [(15, (2, 1)), (45, (3, 1))]:
                    for _t in range(20):
                        s0 = int(rng.choice(shared_free))
                        e0 = min(n_bins, s0 + m_len)
                        if chroms_arr[e0 - 1] == chroms_arr[s0] and all(k in set(shared_free) for k in range(s0, e0)):
                            for nd, (ma, pa) in [(c1_nd, m_state), (c2_nd, (m_state[1], m_state[0]))]:
                                # Propagate to nd and its descendants
                                sub_q = deque([nd])
                                while sub_q:
                                    cur_nd = sub_q.popleft()
                                    for k in range(s0, e0):
                                        cur_nd.maternal_cnas[k] = ma
                                        cur_nd.paternal_cnas[k] = pa
                                    sub_q.extend(cur_nd.children)
                            shared_free = [k for k in shared_free if k < s0 or k >= e0]
                            break
        break

    # 2. Generate cell-level profiles (with unique_ratio private CNAs matching HCDSIM)
    all_clones = bsm.collect_all_nodes(root)
    cell_names: List[str] = []
    gt_cell_m: Dict[str, np.ndarray] = {}
    gt_cell_p: Dict[str, np.ndarray] = {}
    gt_cell_clone: Dict[str, str] = {}
    cell_changes_rows = []

    for clone in all_clones:
        n_c = int(clone.cell_no)
        n_mut = int(n_c * unique_ratio) if clone.name != "normal" else 0
        for idx_c in range(1, n_c + 1):
            cid = f"{clone.name}_cell{idx_c}"
            cell_names.append(cid)
            gt_cell_clone[cid] = clone.name
            mc = np.array(clone.maternal_cnas, dtype=int)
            pc = np.array(clone.paternal_cnas, dtype=int)

            if idx_c > (n_c - n_mut):
                # Inject 1-2 private CNAs on unmodified bins of this cell
                avail = np.where((mc == 1) & (pc == 1) & het_eligible)[0]
                if len(avail) > 25:
                    n_priv = int(rng.integers(1, 3))
                    for _ in range(n_priv):
                        s0 = int(rng.choice(avail))
                        plen = int(rng.choice([8, 15, 30]))
                        e0 = min(n_bins, s0 + plen)
                        if chroms_arr[e0 - 1] == chroms_arr[s0] and np.all((mc[s0:e0] == 1) & (pc[s0:e0] == 1)):
                            choice = int(rng.integers(0, 3))
                            if choice == 0:
                                nm, np_ = (1, 0) if rng.random() < 0.5 else (0, 1)
                                tp = "CNL_LOH"
                            elif choice == 1:
                                nm, np_ = (2, 0) if rng.random() < 0.5 else (0, 2)
                                tp = "CNN_LOH"
                            else:
                                nm, np_ = (2, 1) if rng.random() < 0.5 else (1, 2)
                                tp = "DUP"
                            mc[s0:e0] = nm
                            pc[s0:e0] = np_
                            ch = str(chroms_arr[s0])
                            s_p, e_p = int(starts_arr[s0]), int(ends_arr[e0 - 1])
                            if nm != 1:
                                cell_changes_rows.append([clone.name, cid, "maternal", tp, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"1->{nm}"])
                            if np_ != 1:
                                cell_changes_rows.append([clone.name, cid, "paternal", tp, f"{ch}:{s_p}-{e_p}", str(e_p - s_p + 1), f"1->{np_}"])
            gt_cell_m[cid] = mc
            gt_cell_p[cid] = pc

    n_cells = len(cell_names)
    gt_hap1_mat = np.column_stack([gt_cell_m[c] for c in cell_names])  # (n_bins, n_cells)
    gt_hap2_mat = np.column_stack([gt_cell_p[c] for c in cell_names])

    # 3. Simulate sequencing counts using HCDSIM's Lorenz-Beta spatial bias + 50 kb phased SNP blocks
    alpha_l, beta_l = hutils.lorenz_to_beta(lorenz_x, lorenz_y)
    # Shared genomic mappability/GC profile across genome + per-clone/cell correlated amplification bias
    gc_bias = np.clip(rng.normal(1.0, 0.08, size=n_bins), 0.5, 1.5)
    normal_ref_counts = rng.poisson(
        np.maximum(1.0, (30.0 * bin_size / read_len) * gc_bias)
    ).astype(float)

    raw_counts = np.zeros((n_bins, n_cells), dtype=int)
    # 2 haplotype blocks (50 kb each) per 100 kb bin (or max(1, bin_size // 50_000))
    blocks_per_bin = max(1, bin_size // 50_000)
    n_blocks = n_bins * blocks_per_bin
    block_to_bin = np.repeat(np.arange(n_bins, dtype=int), blocks_per_bin)

    # Simulate true maternal (A) and paternal (B) SNP read counts per 50 kb block
    true_block_A = np.zeros((n_blocks, n_cells), dtype=int)
    true_block_B = np.zeros((n_blocks, n_cells), dtype=int)

    # Expected reads per single copy in a bin of length L at coverage `cell_coverage`:
    # A diploid (2-copy) cell at coverage c gets c * L / read_len total reads -> (c / 2) * L / read_len per copy!
    bin_lengths = ref_bins["length"].to_numpy(float)
    reads_per_copy_base = 0.5 * cell_coverage * (bin_lengths / float(read_len)) * gc_bias

    # Fraction of reads overlapping at least one heterozygous SNP in the bin:
    # Each read of length `read_len` covers a het SNP with prob ~ 1 - exp(-read_len * het_density)
    het_density = het_snps_bin / np.maximum(bin_lengths, 1.0)
    prob_snp_overlap = 1.0 - np.exp(-float(read_len) * het_density)

    # Generate clone-level spatial bias + cell-level fluctuation
    clone_spatial_bias = {
        cl.name: _sample_correlated_beta(n_bins, alpha_l, beta_l, corr_len=10.0, rng=rng)
        for cl in all_clones
    }

    seq_err = 0.008
    for c_idx, cid in enumerate(cell_names):
        cname = gt_cell_clone[cid]
        cell_fluct = _sample_correlated_beta(n_bins, alpha_l * 2.5, beta_l * 2.5, corr_len=5.0, rng=rng)
        eff_bias = 0.65 * clone_spatial_bias[cname] + 0.35 * cell_fluct
        eff_bias /= np.mean(eff_bias)

        lam_m = gt_hap1_mat[:, c_idx] * reads_per_copy_base * eff_bias
        lam_p = gt_hap2_mat[:, c_idx] * reads_per_copy_base * eff_bias
        tot_lam = np.maximum(0.0, lam_m + lam_p)
        raw_counts[:, c_idx] = rng.poisson(tot_lam)

        # Block-level maternal & paternal SNP allele counts
        snp_m = (lam_m * prob_snp_overlap) / blocks_per_bin
        snp_p = (lam_p * prob_snp_overlap) / blocks_per_bin
        snp_m_blk = np.repeat(snp_m, blocks_per_bin)
        snp_p_blk = np.repeat(snp_p, blocks_per_bin)

        # Incorporate sequencing/mapping allele error rate `seq_err`
        obs_A = rng.poisson(np.maximum(0.0, (1.0 - seq_err) * snp_m_blk + seq_err * snp_p_blk))
        obs_B = rng.poisson(np.maximum(0.0, (1.0 - seq_err) * snp_p_blk + seq_err * snp_m_blk))
        true_block_A[:, c_idx] = obs_A
        true_block_B[:, c_idx] = obs_B

    # Apply realistic reference-panel phase switch errors along each chromosome!
    block_chroms = chroms_arr[block_to_bin]
    ref_phase_signs = np.ones(n_blocks, dtype=int)
    if phase_switch_prob > 0:
        i = 0
        while i < n_blocks:
            ch = block_chroms[i]
            j = i
            while j < n_blocks and block_chroms[j] == ch:
                j += 1
            cur_s = 1
            for k in range(i + 1, j):
                if rng.random() < phase_switch_prob:
                    cur_s = -cur_s
                ref_phase_signs[k] = cur_s
            i = j

    sw_mask = ref_phase_signs < 0
    obs_block_A = np.where(sw_mask[:, None], true_block_B, true_block_A)
    obs_block_B = np.where(sw_mask[:, None], true_block_A, true_block_B)

    rdr = CNASeekPipeline.compute_rdr_from_counts(raw_counts, normal_ref_counts)

    cna_input = CNASeekInput(
        regions=ref_bins["region"].tolist(),
        cell_names=cell_names,
        rdr=rdr,
        block_A=obs_block_A,
        block_B=obs_block_B,
        block_to_bin=block_to_bin,
        raw_counts=raw_counts,
        normal_ref_counts=normal_ref_counts,
    )

    # Assemble ground-truth dictionary (and write HCDSIM/HCBench files if outdir is supplied)
    regs = ref_bins["region"].to_numpy()
    gt_comb = np.char.add(np.char.add(gt_hap1_mat.astype(str), "|"), gt_hap2_mat.astype(str))
    gt_comb_df = pd.DataFrame(gt_comb, columns=cell_names)
    gt_comb_df.insert(0, "region", regs)

    gt_h1_df = pd.DataFrame(gt_hap1_mat, columns=cell_names)
    gt_h1_df.insert(0, "region", regs)
    gt_h2_df = pd.DataFrame(gt_hap2_mat, columns=cell_names)
    gt_h2_df.insert(0, "region", regs)

    gt_min = np.minimum(gt_hap1_mat, gt_hap2_mat)
    gt_maj = np.maximum(gt_hap1_mat, gt_hap2_mat)
    gt_mm_df = pd.DataFrame(
        np.char.add(np.char.add(gt_min.astype(str), "|"), gt_maj.astype(str)),
        columns=cell_names,
    )
    gt_mm_df.insert(0, "region", regs)

    # Clone-level GT table & Mirrored-subclonal-CNA GT table matching HCDSIM._find_mirrored_clones
    clone_profile_df = ref_bins[["chrom", "start", "end"]].rename(
        columns={"chrom": "Chromosome", "start": "Start", "end": "End"}
    )
    clone_changes_all = []
    for cl in all_clones:
        clone_profile_df[cl.name] = [f"{m}|{p}" for m, p in zip(cl.maternal_cnas, cl.paternal_cnas)]
        clone_changes_all.extend(cl.changes)

    clone_changes_df = pd.DataFrame(
        clone_changes_all,
        columns=["Parent", "Child", "Haplotype", "Type", "Segment", "Length", "Change"],
    )
    cell_changes_df = pd.DataFrame(
        cell_changes_rows,
        columns=["Parent", "Child", "Haplotype", "Type", "Segment", "Length", "Change"],
    )

    # Extract GT mirrored subclonal CNAs across clones
    clone_cols = [cl.name for cl in all_clones]
    mir_rows = []
    for r_i in range(n_bins):
        for ci in range(len(clone_cols)):
            for cj in range(ci + 1, len(clone_cols)):
                c1n, c2n = clone_cols[ci], clone_cols[cj]
                if c1n > c2n:
                    c1n, c2n = c2n, c1n
                v1 = clone_profile_df.iloc[r_i][c1n]
                v2 = clone_profile_df.iloc[r_i][c2n]
                a1, b1 = map(int, v1.split("|"))
                a2, b2 = map(int, v2.split("|"))
                if a1 == b2 and b1 == a2 and a1 != b1:
                    mir_rows.append(
                        {
                            "Chromosome": str(chroms_arr[r_i]),
                            "Start": int(starts_arr[r_i]),
                            "End": int(ends_arr[r_i]),
                            "Clone1": c1n,
                            "Clone2": c2n,
                            "Clone1_CNA": v1,
                            "Clone2_CNA": v2,
                        }
                    )
    mir_gt_df = pd.DataFrame(mir_rows)
    if not mir_gt_df.empty:
        mir_gt_df = mir_gt_df.sort_values(["Chromosome", "Clone1", "Clone2", "Start"]).reset_index(drop=True)
        merged_m = []
        cur_m = None
        for _, rw in mir_gt_df.iterrows():
            if cur_m is None:
                cur_m = rw.to_dict()
            elif (
                cur_m["Chromosome"] == rw["Chromosome"]
                and cur_m["Clone1"] == rw["Clone1"]
                and cur_m["Clone2"] == rw["Clone2"]
                and cur_m["Clone1_CNA"] == rw["Clone1_CNA"]
                and cur_m["End"] + 1 == rw["Start"]
            ):
                cur_m["End"] = rw["End"]
            else:
                merged_m.append(cur_m)
                cur_m = rw.to_dict()
        if cur_m is not None:
            merged_m.append(cur_m)
        mir_gt_df = pd.DataFrame(merged_m)

    gt_clusters_df = pd.DataFrame(
        {"cell_id": cell_names, "clone_id": [gt_cell_clone[c] for c in cell_names]}
    )
    newick_str = bsm.tree_to_newick(root)

    gt_info = {
        "haplotype_combined": gt_comb_df,
        "haplotype_1": gt_h1_df,
        "haplotype_2": gt_h2_df,
        "minor": pd.DataFrame(gt_min, columns=cell_names).assign(region=regs)[["region"] + cell_names],
        "major": pd.DataFrame(gt_maj, columns=cell_names).assign(region=regs)[["region"] + cell_names],
        "minor_major": gt_mm_df,
        "clusters": gt_clusters_df,
        "clone_profile": clone_profile_df,
        "clone_changes": clone_changes_df,
        "cell_changes": cell_changes_df,
        "mirrored_subclonal_cnas": mir_gt_df,
        "tree_newick": newick_str,
        "ref_phase_signs": ref_phase_signs,
    }

    if outdir is not None:
        out_p = Path(outdir)
        gt_dir = out_p / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        gt_comb_df.to_csv(gt_dir / "haplotype_combined.csv", index=False)
        gt_h1_df.to_csv(gt_dir / "haplotype_1.csv", index=False)
        gt_h2_df.to_csv(gt_dir / "haplotype_2.csv", index=False)
        gt_info["minor"].to_csv(gt_dir / "minor.csv", index=False)
        gt_info["major"].to_csv(gt_dir / "major.csv", index=False)
        gt_mm_df.to_csv(gt_dir / "minor_major.csv", index=False)
        gt_clusters_df.to_csv(gt_dir / "clusters.csv", index=False)
        clone_profile_df.to_csv(gt_dir / "clone_cna_profile.csv", index=False)
        clone_changes_df.to_csv(gt_dir / "clone_changes.csv", index=False)
        cell_changes_df.to_csv(gt_dir / "cell_changes.csv", index=False)
        mir_gt_df.to_csv(gt_dir / "mirrored_subclonal_cnas.csv", index=False)
        (gt_dir / "tree.newick").write_text(newick_str, encoding="utf-8")

    return cna_input, gt_info
