"""Configuration and ablation presets for CNASeek-v2."""

from dataclasses import dataclass, replace
from typing import Tuple

from ._parallel import validate_n_jobs


PRESET_NAMES = ("V0", "+M1", "+M1+M2", "+M1+M2+M3", "Full_v2")


@dataclass
class CNASeekConfig:
    """Unified configuration with independent switches for V0 -> Full_v2 ablation."""

    # General & resolution settings
    genome: str = "hg38"
    bin_size: int = 100_000
    random_seed: int = 42
    max_cn: int = 10

    # --- Module M1: Adaptive binning, local/global phasing & cluster-first ---
    use_adaptive_bins: bool = True
    min_window_snp_reads: int = 40       # Minimum pooled SNP reads per adaptive window
    min_window_total_reads: int = 200    # Minimum pooled depth reads per adaptive window
    max_window_bins: int = 30            # Cap adaptive merge span (e.g. 3 Mb at 100 kb)

    use_het_local_phasing: bool = True   # True: multi-cell/clone aware + ref anchor; False: V0 pooled EM + random flip
    v0_em_restarts: int = 10             # EM restarts for V0 bin-level minor allele frequency
    v0_bootstrap_iters: int = 15         # Parametric bootstrap iterations for V0 imbalance threshold
    v0_tau_min: float = 0.02             # Floor on V0 detectable allelic imbalance
    phase_switch_prob: float = 0.015     # Expected reference-panel switch prob between adjacent 50kb/100kb units
    cluster_first: bool = True           # True: initial clustering BEFORE global chromosome phasing
    use_weighted_global_phasing: bool = True

    # --- Clustering parameters (Step 6 / M1b) ---
    allow_k1: bool = True                # Allow K=1 (monoclonal / pure normal) instead of forcing K >= 2
    k_max: int = 15
    min_clone_cells: int = 3
    normal_delta_thresh: float = 0.18    # Mean relative RDR deviation threshold for normal cell detection
    normal_baf_dev_thresh: float = 0.08  # Max genome-wide allelic imbalance for normal cell detection
    normal_clone_frac: float = 0.80      # Fraction of normal cells to label a clone normal
    metric_weights: Tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2)

    # --- Module M2: Pruned multi-channel clone segmentation & cell-private scan ---
    use_pelt_segmentation: bool = True   # True: candidate-set RDR+BAF DP; False: V0 intra-inter DP
    seg_penalty_scale: float = 3.2       # BIC-like breakpoint penalty multiplier for clone PELT
    baf_channel_weight: float = 2.2      # Weight of allelic channel relative to RDR channel in segmentation
    v0_seg_kmax: int = 10                # Max segments per chromosome for V0 O(m^2 K_max) DP
    v0_seg_lambda: float = 1.0
    v0_seg_eta: float = 0.25
    v0_seg_gamma: float = 0.15

    scan_cell_private: bool = True       # Scan single-cell residuals against parent clone for private CNAs
    private_bic_penalty: float = 11.5    # Strict log-likelihood / z^2 threshold for cell-private excursions
    private_min_bins: int = 2            # Minimum consecutive bins for a cell-private focal call

    # --- Module M3: Multi-candidate ploidy / baseline beta joint inference ---
    use_joint_ploidy: bool = True        # True: multi-candidate beta joint RDR+BAF scoring; False: V0 leftmost peak
    v0_peak_mode: str = "leftmost"       # "leftmost" or "highest" for V0 baseline estimation
    min_ploidy: float = 1.3
    max_ploidy: float = 6.5
    ploidy_state_penalty: float = 2.0    # MDL cost per distinct haplotype state
    ploidy_occam_scale: float = 0.85    # Lattice-density cost per effective 50 Mb domain
    ploidy_parsimony_prior: float = 1e-4  # Lower ploidy wins numerical evidence ties
    use_library_size_prior: bool = False   # Keep False by default for strict RDR+BAF fairness

    use_tree_ploidy_coupling: bool = True
    auto_resolve_flat_wgd: bool = True   # Use library sizes for flat clones with calibrated normals
    ploidy_lock_margin: float = 12.0     # Penalized score units over competing modes
    tree_edit_penalty: float = 0.25     # Log-likelihood units per allele copy per contiguous edit
    tree_wgd_penalty: float = 1.5       # Log-likelihood units per WGD event

    # --- Module M4: Evidence-aware 11-class hcCNA event filtering ---
    filter_events: bool = True           # Apply statistical SNP/phase/ploidy filters to produce filtered_tag
    event_breadth_thresh: float = 0.80   # 80% arm / chromosome / genome breadth matching HCBench
    min_loh_snp_reads_clone: int = 12    # Min pooled allele reads in clone segment to confirm LOH in filtered mode
    min_mirror_bf: float = 6.0           # Min log-Bayes-factor of opposite BAF across clone pair for Mirrored CNA
    small_event_bp: int = 3_000_000      # < 3 Mb -> focal
    mid_event_bp: int = 10_000_000       # 3-10 Mb -> medium, > 10 Mb -> broad

    # --- M2 focal homozygous deletions, refined after ploidy inference ---
    detect_clonal_homdel: bool = True
    homdel_rdr_thresh: float = 0.15
    homdel_min_bins: int = 2
    homdel_normal_min_rdr: float = 0.40
    homdel_min_expected_1copy_reads: float = 25.0
    homdel_min_nb_llr: float = 8.0

    # Maximum worker processes for supported stages.
    n_jobs: int = 1

    # M2 clone-local breakpoints and M3 fixed-ploidy state smoothing.
    use_per_clone_segmentation: bool = True
    segment_viterbi_penalty: float = 1.5  # Log-likelihood cost per state switch

    def __post_init__(self) -> None:
        validate_n_jobs(self.n_jobs)


def get_preset_config(preset: str = "Full_v2", **overrides) -> CNASeekConfig:
    """Return a CNASeekConfig corresponding to a named ablation stage."""
    if preset == "V0":
        cfg = CNASeekConfig(
            use_adaptive_bins=False,
            use_het_local_phasing=False,
            cluster_first=False,
            use_weighted_global_phasing=False,
            allow_k1=False,
            use_pelt_segmentation=False,
            use_per_clone_segmentation=False,
            segment_viterbi_penalty=0.0,
            scan_cell_private=False,
            detect_clonal_homdel=False,
            use_joint_ploidy=False,
            use_tree_ploidy_coupling=False,
            auto_resolve_flat_wgd=False,
            filter_events=False,
        )
    elif preset == "+M1":
        cfg = CNASeekConfig(
            use_adaptive_bins=True,
            use_het_local_phasing=True,
            cluster_first=True,
            use_weighted_global_phasing=True,
            allow_k1=True,
            use_pelt_segmentation=False,
            use_per_clone_segmentation=False,
            segment_viterbi_penalty=0.0,
            scan_cell_private=False,
            detect_clonal_homdel=False,
            use_joint_ploidy=False,
            use_tree_ploidy_coupling=False,
            auto_resolve_flat_wgd=False,
            filter_events=False,
        )
    elif preset == "+M1+M2":
        cfg = CNASeekConfig(
            use_adaptive_bins=True,
            use_het_local_phasing=True,
            cluster_first=True,
            use_weighted_global_phasing=True,
            allow_k1=True,
            use_pelt_segmentation=True,
            segment_viterbi_penalty=0.0,
            scan_cell_private=True,
            detect_clonal_homdel=True,
            use_joint_ploidy=False,
            use_tree_ploidy_coupling=False,
            auto_resolve_flat_wgd=False,
            filter_events=False,
        )
    elif preset == "+M1+M2+M3":
        cfg = CNASeekConfig(
            use_adaptive_bins=True,
            use_het_local_phasing=True,
            cluster_first=True,
            use_weighted_global_phasing=True,
            allow_k1=True,
            use_pelt_segmentation=True,
            scan_cell_private=True,
            detect_clonal_homdel=True,
            use_joint_ploidy=True,
            filter_events=False,
        )
    elif preset == "Full_v2":
        cfg = CNASeekConfig(
            use_adaptive_bins=True,
            use_het_local_phasing=True,
            cluster_first=True,
            use_weighted_global_phasing=True,
            allow_k1=True,
            use_pelt_segmentation=True,
            scan_cell_private=True,
            detect_clonal_homdel=True,
            use_joint_ploidy=True,
            filter_events=True,
        )
    else:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {PRESET_NAMES}.")

    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg
