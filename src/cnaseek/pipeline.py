"""Main CNASeek-v2 pipeline orchestrating V0 baseline and modular M1-M4 upgrades."""

from dataclasses import dataclass
import time
import tracemalloc
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .binning import AdaptiveWindowSet, build_adaptive_windows, parse_regions
from .classifier import ClassificationOutput, classify_hccna_events
from .clustering import ClusteringOutput, cluster_cells_m1, cluster_cells_v0
from .cn_caller import (
    CopyNumberOutput,
    _build_state_table,
    call_copy_numbers_m3,
    call_copy_numbers_v0,
    compute_callable_bin_mask,
    refine_clonal_homdels,
    scan_cells_private_cnas,
)
from .config import CNASeekConfig, get_preset_config
from .phasing import (
    PhasingOutput,
    global_phasing_m1,
    global_phasing_v0,
    local_phasing_m1,
    local_phasing_v0,
)
from .segmentation import Segment, segment_clones_m2, segment_genome_m2, segment_genome_v0


@dataclass
class CNASeekInput:
    """Standardized in-memory representation of count/matrix inputs for CNASeek-v2."""

    regions: List[str]                     # ['chr1:1-100000', ...] length n_bins
    cell_names: List[str]                  # ['normal_cell1', 'clone1_cell1', ...] length n_cells
    rdr: np.ndarray                        # (n_bins, n_cells) normalized RDR
    block_A: np.ndarray                    # (n_blocks, n_cells) input phased allele-1 counts
    block_B: np.ndarray                    # (n_blocks, n_cells) input phased allele-2 counts
    block_to_bin: np.ndarray               # (n_blocks,) mapping each haplotype block -> bin index
    raw_counts: Optional[np.ndarray] = None       # (n_bins, n_cells) raw per-bin read counts
    normal_ref_counts: Optional[np.ndarray] = None  # (n_bins,) matched/pseudo normal reference counts
    block_regions: Optional[List[str]] = None     # (n_blocks,) 1-based inclusive block labels
    known_normal_cells: Optional[List[str]] = None
    reference_mode: Optional[str] = None
    block_phase_sets: Optional[List[Optional[str]]] = None  # Per-block VCF phase set IDs when supplied


@dataclass
class CNASeekResult:
    """Complete output of a CNASeek-v2 pipeline run."""

    config: CNASeekConfig
    bin_df: pd.DataFrame
    cell_names: List[str]
    windows: AdaptiveWindowSet
    phasing: PhasingOutput
    clustering: ClusteringOutput
    segments: List[Segment]
    cn: CopyNumberOutput
    classification: ClassificationOutput
    elapsed_sec: float
    peak_memory_mb: float  # Peak traced allocations in the parent process, in MiB.
    known_normal_cells: Optional[List[str]] = None
    reference_mode: Optional[str] = None

    def to_haplotype_combined_df(self, use_filtered_events: Optional[bool] = None) -> pd.DataFrame:
        """Return region x cell DataFrame with 'hap1|hap2' strings matching HCBench."""
        h1 = self.cn.cell_hap1.copy()
        h2 = self.cn.cell_hap2.copy()

        # If M4 event filtering is active, revert unsupported low-SNP false LOH calls on SNP deserts
        apply_filt = self.config.filter_events if use_filtered_events is None else use_filtered_events
        if apply_filt and not self.classification.clone_segments_df.empty:
            bad = self.classification.clone_segments_df[
                self.classification.clone_segments_df["filtered_type"] == "UNRESOLVED_LOW_SNP"
            ]
            if not bad.empty:
                starts = self.bin_df["start"].to_numpy()
                ends = self.bin_df["end"].to_numpy()
                chroms = self.bin_df["chrom"].to_numpy()
                for _, row in bad.iterrows():
                    cl_mask = self.clustering.clone_ids == row["clone"]
                    b_mask = (
                        (chroms == row["Chrom"])
                        & (starts >= int(row["Start"]))
                        & (ends <= int(row["End"]))
                    )
                    # Revert zero-evidence LOH (e.g. 2|0 on SNP desert) to balanced total CN (1|1)
                    index = np.ix_(b_mask, cl_mask)
                    tot = h1[index] + h2[index]
                    half_a = tot // 2
                    h1[index] = np.where(tot >= 2, half_a, h1[index])
                    h2[index] = np.where(tot >= 2, tot - half_a, h2[index])

        comb = np.char.add(np.char.add(h1.astype(str), "|"), h2.astype(str))
        df = pd.DataFrame(comb, columns=self.cell_names)
        df.insert(0, "region", self.bin_df["region"].to_numpy())
        return df

    def to_split_dfs(self) -> Dict[str, pd.DataFrame]:
        """Return standardized HCBench matrices: haplotype_combined, haplotype_1, haplotype_2, minor, major, minor_major."""
        comb_df = self.to_haplotype_combined_df()
        vals = comb_df.iloc[:, 1:].to_numpy(dtype=str)
        parts = np.char.partition(vals, "|")
        h1 = parts[:, :, 0].astype(int)
        h2 = parts[:, :, 2].astype(int)
        minor = np.minimum(h1, h2)
        major = np.maximum(h1, h2)
        mm_str = np.char.add(np.char.add(minor.astype(str), "|"), major.astype(str))

        regs = self.bin_df["region"].to_numpy()

        def _wrap(arr):
            d = pd.DataFrame(arr, columns=self.cell_names)
            d.insert(0, "region", regs)
            return d

        return {
            "haplotype_combined": comb_df,
            "haplotype_1": _wrap(h1),
            "haplotype_2": _wrap(h2),
            "minor": _wrap(minor),
            "major": _wrap(major),
            "minor_major": _wrap(mm_str),
        }

    def to_clusters_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "cell_id": self.cell_names,
                "clone_id": self.clustering.clone_ids,
                "confidence": np.round(self.clustering.cell_confidence, 4),
                "is_normal_cell": self.clustering.normal_cells,
            }
        )

    def to_cell_qc_df(self, data: CNASeekInput) -> pd.DataFrame:
        """Report per-cell depth, allele coverage, and MAD of within-chromosome RDR differences.

        Total depth is missing for inputs without raw counts. Lag-1 MAD is missing
        when no chromosome contains at least two bins.
        """
        if list(data.cell_names) != list(self.cell_names):
            raise ValueError("QC input cells must match the result cell order")
        chroms = self.bin_df["chrom"].to_numpy()
        diffs = np.diff(data.rdr, axis=0)[chroms[1:] == chroms[:-1]]
        mad = np.median(np.abs(diffs - np.median(diffs, axis=0)), axis=0) if len(diffs) else np.nan
        qc = self.to_clusters_df()
        qc.insert(2, "total_reads", data.raw_counts.sum(axis=0) if data.raw_counts is not None else np.nan)
        qc.insert(3, "total_snp_reads", data.block_A.sum(axis=0) + data.block_B.sum(axis=0))
        qc.insert(4, "rdr_mad_lag1", mad)
        return qc[[
            "cell_id", "clone_id", "total_reads", "total_snp_reads", "rdr_mad_lag1",
            "is_normal_cell", "confidence",
        ]]


class CNASeekPipeline:
    """Modular CNASeek-v2 inference engine supporting full ablation from V0 to Full_v2."""

    def __init__(self, config: Optional[CNASeekConfig] = None, preset: str = "Full_v2"):
        self.config = config if config is not None else get_preset_config(preset)

    @staticmethod
    def compute_rdr_from_counts(raw_counts: np.ndarray, normal_ref_counts: np.ndarray) -> np.ndarray:
        """Normalize each cell's RDR over bins with positive diploid reference counts."""
        nb = np.asarray(normal_ref_counts, dtype=float)
        supported = nb > 0
        if not np.any(supported):
            raise ValueError("normal_ref_counts must have at least one positive bin")
        rc = np.asarray(raw_counts)
        ref_supported = nb[supported]
        counts_supported = rc[supported]
        rdr_sup = counts_supported / ref_supported[:, None]
        scale = ref_supported.sum() / np.maximum(counts_supported.sum(axis=0, dtype=float), 1.0)
        rdr_sup *= scale
        cell_mean = rdr_sup.mean(axis=0)
        positive_mean = cell_mean > 0
        np.divide(rdr_sup, cell_mean, out=rdr_sup, where=positive_mean)
        rdr_sup[:, ~positive_mean] = 0.0
        rdr = np.zeros_like(rc, dtype=float)
        rdr[supported] = rdr_sup
        return rdr

    def run(self, data: CNASeekInput) -> CNASeekResult:
        started_trace = not tracemalloc.is_tracing()
        if started_trace:
            tracemalloc.start()
        try:
            return self._run(data)
        finally:
            if started_trace:
                tracemalloc.stop()

    def _run(self, data: CNASeekInput) -> CNASeekResult:
        t0 = time.perf_counter()

        cfg = self.config
        bin_df = parse_regions(data.regions, genome=cfg.genome)
        n_bins = len(bin_df)

        # Compute pooled read and SNP counts per bin for adaptive windowing
        bin_snp_tot = np.zeros(n_bins, dtype=float)
        np.add.at(bin_snp_tot, data.block_to_bin, (data.block_A + data.block_B).sum(axis=1))
        if data.raw_counts is not None:
            bin_depth_tot = data.raw_counts.sum(axis=1).astype(float)
        else:
            bin_depth_tot = data.rdr.sum(axis=1) * 20.0

        windows = build_adaptive_windows(
            bin_df=bin_df,
            pooled_total_reads=bin_depth_tot,
            pooled_snp_reads=bin_snp_tot,
            use_adaptive=cfg.use_adaptive_bins,
            min_snp_reads=cfg.min_window_snp_reads,
            min_total_reads=cfg.min_window_total_reads,
            max_window_bins=cfg.max_window_bins,
        )

        verified_normals = None
        if data.known_normal_cells is not None:
            unknown = set(data.known_normal_cells) - set(data.cell_names)
            if unknown:
                raise ValueError(f"Unknown verified normal cells: {sorted(unknown)}")
            verified_normals = np.isin(data.cell_names, data.known_normal_cells)

        # --- Phasing + Clustering stage (V0 sequential vs M1 cluster-first closed loop) ---
        if not cfg.cluster_first:
            # Original V0 pipeline order: Local Phasing -> Global Phasing -> Ward Clustering
            if cfg.use_het_local_phasing:
                _, _, bA, bB = local_phasing_m1(
                    data.block_A, data.block_B, data.block_to_bin, bin_df, cfg,
                    block_regions=data.block_regions, block_phase_sets=data.block_phase_sets,
                )
                denom = bA + bB
                baf_loc = np.where(denom > 0, bB / np.maximum(denom, 1.0), 0.5)
            else:
                bA, bB, baf_loc = local_phasing_v0(
                    data.block_A, data.block_B, data.block_to_bin, n_bins, cfg
                )

            phasing_out = global_phasing_v0(data.rdr, bA, bB, baf_loc, bin_df)
            clustering_out = cluster_cells_v0(
                phi1=phasing_out.phi1,
                phi2=phasing_out.phi2,
                raw_counts=data.raw_counts,
                normal_ref_counts=data.normal_ref_counts,
                rdr=data.rdr,
                bin_A=phasing_out.bin_A,
                bin_B=phasing_out.bin_B,
                cfg=cfg,
                verified_normals=verified_normals,
            )
        else:
            # M1 Closed-Loop Order:
            # 1) Multi-cell heterogeneity-aware local block orientation (no pooled-balance random flip!)
            ori_bA, ori_bB, loc_bin_A, loc_bin_B = local_phasing_m1(
                data.block_A, data.block_B, data.block_to_bin, bin_df, cfg,
                block_regions=data.block_regions, block_phase_sets=data.block_phase_sets,
            )
            # 2) Initial K=1-capable Wiener-shrunk clustering on adaptive windows
            init_clusters = cluster_cells_m1(
                rdr=data.rdr,
                bin_A=loc_bin_A,
                bin_B=loc_bin_B,
                raw_counts=data.raw_counts,
                normal_ref_counts=data.normal_ref_counts,
                windows=windows,
                cfg=cfg,
                verified_normals=verified_normals,
            )
            # 3) Clone-pooled precision-weighted global chromosome phasing
            if cfg.use_weighted_global_phasing:
                phasing_out = global_phasing_m1(
                    rdr=data.rdr,
                    block_A=ori_bA,
                    block_B=ori_bB,
                    block_to_bin=data.block_to_bin,
                    bin_df=bin_df,
                    clone_labels=init_clusters.clone_int,
                    cfg=cfg,
                    windows=windows,
                )
            else:
                denom = loc_bin_A + loc_bin_B
                baf_loc = np.where(denom > 0, loc_bin_B / np.maximum(denom, 1.0), 0.5)
                phasing_out = global_phasing_v0(data.rdr, loc_bin_A, loc_bin_B, baf_loc, bin_df)

            # 4) Refine clustering once with globally phased bin counts
            clustering_out = cluster_cells_m1(
                rdr=data.rdr,
                bin_A=phasing_out.bin_A,
                bin_B=phasing_out.bin_B,
                raw_counts=data.raw_counts,
                normal_ref_counts=data.normal_ref_counts,
                windows=windows,
                cfg=cfg,
                verified_normals=verified_normals,
            )

        # --- Segmentation stage (V0 O(m^2 K_max) DP vs M2 candidate-set multichannel DP) ---
        norm_clone_mask = np.array(
            [clustering_out.normal_clones.get(c, False) for c in clustering_out.unique_clones],
            dtype=bool,
        )
        callable_mask = None
        if cfg.use_pelt_segmentation or cfg.use_joint_ploidy or cfg.detect_clonal_homdel:
            callable_mask = compute_callable_bin_mask(
                data.rdr, data.raw_counts, data.normal_ref_counts, clustering_out.clone_int,
                clustering_out.unique_clones, clustering_out.normal_clones, cfg,
            )
        clone_segments = None
        if cfg.use_pelt_segmentation:
            segment_m2 = segment_clones_m2 if cfg.use_per_clone_segmentation else segment_genome_m2
            m2_segments = segment_m2(
                rdr=data.rdr,
                bin_A=phasing_out.bin_A,
                bin_B=phasing_out.bin_B,
                clone_int=clustering_out.clone_int,
                n_clones=clustering_out.selected_k,
                normal_clones_mask=norm_clone_mask,
                bin_df=bin_df,
                cfg=cfg,
                callable_mask=callable_mask,
            )
            if cfg.use_per_clone_segmentation:
                clone_segments, segments = m2_segments
            else:
                segments = m2_segments
        else:
            segments = segment_genome_v0(
                phi1=phasing_out.phi1,
                phi2=phasing_out.phi2,
                clone_int=clustering_out.clone_int,
                n_clones=clustering_out.selected_k,
                bin_df=bin_df,
                cfg=cfg,
            )

        # --- Copy number calling stage (V0 leftmost peak vs M3 joint ploidy + M2b private scan) ---
        if cfg.use_joint_ploidy:
            cn_out = call_copy_numbers_m3(
                rdr=data.rdr,
                bin_A=phasing_out.bin_A,
                bin_B=phasing_out.bin_B,
                raw_counts=data.raw_counts,
                segments=segments,
                clone_ids=clustering_out.clone_ids,
                clone_int=clustering_out.clone_int,
                unique_clones=clustering_out.unique_clones,
                normal_cells=clustering_out.normal_cells,
                normal_clones=clustering_out.normal_clones,
                bin_df=bin_df,
                cfg=cfg,
                normal_ref_counts=data.normal_ref_counts,
                callable_mask=callable_mask,
                verified_normals=verified_normals,
                clone_segments=clone_segments,
            )
        else:
            cn_out = call_copy_numbers_v0(
                phi1=phasing_out.phi1,
                phi2=phasing_out.phi2,
                segments=segments,
                clone_ids=clustering_out.clone_ids,
                clone_int=clustering_out.clone_int,
                unique_clones=clustering_out.unique_clones,
                normal_cells=clustering_out.normal_cells,
                normal_clones=clustering_out.normal_clones,
                cfg=cfg,
                callable_mask=callable_mask,
            )
            if verified_normals is not None and verified_normals.any():
                cn_out.cell_hap1[:, verified_normals] = 1
                cn_out.cell_hap2[:, verified_normals] = 1
                cn_out.clone_hap1[:, norm_clone_mask] = 1
                cn_out.clone_hap2[:, norm_clone_mask] = 1
            if cfg.detect_clonal_homdel and callable_mask is not None:
                chroms = bin_df["chrom"].to_numpy()
                for g, cname in enumerate(clustering_out.unique_clones):
                    if clustering_out.normal_clones.get(cname, False):
                        continue
                    members = clustering_out.clone_int == g
                    c_raw = data.raw_counts[:, members].sum(axis=1) if data.raw_counts is not None else None
                    deleted = refine_clonal_homdels(
                        data.rdr[:, members].mean(axis=1),
                        phasing_out.bin_A[:, members].sum(axis=1),
                        phasing_out.bin_B[:, members].sum(axis=1),
                        c_raw,
                        cn_out.clone_ploidy[cname],
                        chroms,
                        callable_mask,
                        cfg,
                    )
                    cn_out.clone_hap1[deleted, g] = 0
                    cn_out.clone_hap2[deleted, g] = 0
                    cn_out.cell_hap1[np.ix_(deleted, members)] = 0
                    cn_out.cell_hap2[np.ix_(deleted, members)] = 0

            # If +M1+M2 is active (scan_cell_private=True while use_joint_ploidy=False),
            # run M2b private scan on top of V0 clone ploidies so M2 vs M3 ablation is cleanly isolated!
            if cfg.scan_cell_private:
                hap1, hap2 = scan_cells_private_cnas(
                    data.rdr, phasing_out.bin_A, phasing_out.bin_B, cn_out.clone_hap1, cn_out.clone_hap2,
                    clustering_out.clone_int, clustering_out.unique_clones, clustering_out.normal_clones,
                    cn_out.clone_ploidy, bin_df, _build_state_table(cfg.max_cn), cfg, cn_out.callable_mask,
                )
                # Preserve the V0 per-cell rounding for members of normal clones.
                normal_members = norm_clone_mask[clustering_out.clone_int]
                hap1[:, normal_members] = cn_out.cell_hap1[:, normal_members]
                hap2[:, normal_members] = cn_out.cell_hap2[:, normal_members]
                cn_out.cell_hap1, cn_out.cell_hap2 = hap1, hap2

        # --- 11-class hcCNA event classification stage (Raw + M4 Evidence-Filtered) ---
        cls_out = classify_hccna_events(
            cell_hap1=cn_out.cell_hap1,
            cell_hap2=cn_out.cell_hap2,
            clone_hap1=cn_out.clone_hap1,
            clone_hap2=cn_out.clone_hap2,
            cell_names=data.cell_names,
            unique_clones=clustering_out.unique_clones,
            clone_int=clustering_out.clone_int,
            clone_ploidy_ambiguous=cn_out.clone_ploidy_ambiguous,
            bin_A=phasing_out.bin_A,
            bin_B=phasing_out.bin_B,
            rdr=data.rdr,
            phase_conf=phasing_out.phase_conf,
            bin_df=bin_df,
            cfg=cfg,
            callable_mask=cn_out.callable_mask,
        )

        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()

        return CNASeekResult(
            config=cfg,
            bin_df=bin_df,
            cell_names=data.cell_names,
            windows=windows,
            phasing=phasing_out,
            clustering=clustering_out,
            segments=segments,
            cn=cn_out,
            classification=cls_out,
            elapsed_sec=elapsed,
            known_normal_cells=data.known_normal_cells,
            reference_mode=data.reference_mode,
            peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        )
