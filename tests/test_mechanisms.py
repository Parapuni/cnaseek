"""16-case mechanistic test suite (M01-M16) verifying CNASeek-v2 vs V0 mathematical behavior."""

from typing import Dict, List, Tuple
import numpy as np
import pytest

from cnaseek.binning import generate_reference_bins
from cnaseek.config import get_preset_config
from cnaseek.io.hcbench_export import align_chromosome_haplotypes_to_gt
from cnaseek.pipeline import CNASeekInput, CNASeekPipeline


def _synth_from_gt(
    gt_hap1: np.ndarray,
    gt_hap2: np.ndarray,
    regions: List[str],
    cell_names: List[str],
    reads_per_copy: float = 25.0,
    snp_frac: float = 0.25,
    blocks_per_bin: int = 2,
    switch_bins: List[int] = None,
    zero_snp_slice: slice = None,
    seed: int = 123,
) -> CNASeekInput:
    """Build realistic Poisson read + 50kb block allele count input from exact GT (n_bins, n_cells)."""
    rng = np.random.default_rng(seed)
    n_bins, n_cells = gt_hap1.shape
    normal_ref = np.full(n_bins, reads_per_copy * 20.0, dtype=float)

    lam_1 = gt_hap1 * reads_per_copy
    lam_2 = gt_hap2 * reads_per_copy
    raw_counts = rng.poisson(np.maximum(0.1, lam_1 + lam_2))

    block_to_bin = np.repeat(np.arange(n_bins, dtype=int), blocks_per_bin)
    b_lam1 = np.repeat((lam_1 * snp_frac) / blocks_per_bin, blocks_per_bin, axis=0)
    b_lam2 = np.repeat((lam_2 * snp_frac) / blocks_per_bin, blocks_per_bin, axis=0)

    eps = 0.005
    bA = rng.poisson(np.maximum(0.0, (1.0 - eps) * b_lam1 + eps * b_lam2))
    bB = rng.poisson(np.maximum(0.0, (1.0 - eps) * b_lam2 + eps * b_lam1))

    if zero_snp_slice is not None:
        mask_blk = np.isin(block_to_bin, np.arange(n_bins)[zero_snp_slice])
        bA[mask_blk] = 0
        bB[mask_blk] = 0

    if switch_bins:
        # Flip second block or specified bins to mimic reference-panel switch errors
        for sb in switch_bins:
            blk_idxs = np.where(block_to_bin == sb)[0]
            for bi in blk_idxs:
                bA[bi], bB[bi] = bB[bi].copy(), bA[bi].copy()

    rdr = CNASeekPipeline.compute_rdr_from_counts(raw_counts, normal_ref)
    return CNASeekInput(
        regions=regions,
        cell_names=cell_names,
        rdr=rdr,
        block_A=bA,
        block_B=bB,
        block_to_bin=block_to_bin,
        raw_counts=raw_counts,
        normal_ref_counts=normal_ref,
    )


@pytest.fixture(scope="module")
def chr21_22_bins():
    df = generate_reference_bins(bin_size=100_000, genome="hg38", chromosomes=["chr21", "chr22"])
    return df


def test_m01_pure_normal_monoclonal_k1(chr21_22_bins):
    """M01: Pure diploid normal population (1|1) -> Full_v2 calls K=1 normal, V0 over-splits K>=2."""
    n_bins = len(chr21_22_bins)
    n_cells = 30
    gt1 = np.ones((n_bins, n_cells), dtype=int)
    gt2 = np.ones((n_bins, n_cells), dtype=int)
    cells = [f"normal_cell{i+1}" for i in range(n_cells)]
    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells)

    res_v0 = CNASeekPipeline(preset="V0").run(inp)
    res_v2 = CNASeekPipeline(preset="Full_v2").run(inp)

    assert res_v0.clustering.selected_k >= 2  # V0 structural limitation: cannot select K=1
    assert res_v2.clustering.selected_k == 1
    assert np.mean((res_v2.cn.cell_hap1 == 1) & (res_v2.cn.cell_hap2 == 1)) > 0.99


def test_m02_m03_m04_three_loh_subtypes(chr21_22_bins):
    """M02-M04: CNL_LOH (1|0), flat-RDR CNN_LOH (2|0), and CNG_LOH (3|0) in one tumor clone."""
    n_bins = len(chr21_22_bins)
    n_cells = 30
    gt1 = np.ones((n_bins, n_cells), dtype=int)
    gt2 = np.ones((n_bins, n_cells), dtype=int)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(20)]

    # Place CNL_LOH [50:80], CNN_LOH [150:190] (total CN == 2!), CNG_LOH [260:300] in tumor cells
    gt1[50:80, 10:], gt2[50:80, 10:] = 1, 0
    gt1[150:190, 10:], gt2[150:190, 10:] = 2, 0
    gt1[260:300, 10:], gt2[260:300, 10:] = 3, 0

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells)
    res = CNASeekPipeline(preset="Full_v2").run(inp)

    # Check exact unordered allele recovery on all three LOH regions
    tot_tum = res.cn.cell_hap1[:, 10:] + res.cn.cell_hap2[:, 10:]
    min_tum = np.minimum(res.cn.cell_hap1[:, 10:], res.cn.cell_hap2[:, 10:])
    assert np.mean((tot_tum[52:78] == 1) & (min_tum[52:78] == 0)) > 0.95
    assert np.mean((tot_tum[152:188] == 2) & (min_tum[152:188] == 0)) > 0.95
    assert np.mean((tot_tum[262:298] == 3) & (min_tum[262:298] == 0)) > 0.95

    tags = set(res.classification.clone_segments_df["filtered_type"].tolist())
    assert {"CNL_LOH", "CNN_LOH", "CNG_LOH"}.issubset(tags)


def test_m05_balanced_tetraploid_ambiguity_and_resolution(chr21_22_bins):
    """M05: Pure balanced (2|2) everywhere is flagged PLOIDY_AMBIGUOUS under normalized RDR, and resolved when library prior enabled."""
    n_bins = len(chr21_22_bins)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(20)]
    gt1 = np.ones((n_bins, 30), dtype=int)
    gt2 = np.ones((n_bins, 30), dtype=int)
    gt1[:, 10:] = 2
    gt2[:, 10:] = 2
    # Add one tiny region or keep 100% balanced? Keep 99% balanced + small 2|2 difference? No, pure 100% 2|2!
    # Note: pure 100% 2|2 has identical normalized RDR=1 & BAF=0.5 as normal cells unless library size is inspected;
    # test a tumor clone with balanced 2|2 on chr21 and 4|4 on chr22 (100% balanced a==b, doubled vs 1|1 & 2|2)!
    chr22_mask = (chr21_22_bins["chrom"] == "chr22").to_numpy()
    gt1[chr22_mask, 10:] = 4
    gt2[chr22_mask, 10:] = 4

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells)
    res_strict = CNASeekPipeline(preset="Full_v2").run(inp)
    tum_clones = [c for c, is_n in res_strict.clustering.normal_clones.items() if not is_n]
    assert len(tum_clones) == 1
    assert res_strict.cn.clone_ploidy_ambiguous[tum_clones[0]] is True

    # With library size prior against internal normal cells, resolves to tetraploid/hexaploid scale!
    cfg_lib = get_preset_config("Full_v2", use_library_size_prior=True)
    res_lib = CNASeekPipeline(config=cfg_lib).run(inp)
    tum_c = [c for c, is_n in res_lib.clustering.normal_clones.items() if not is_n][0]
    assert res_lib.cn.clone_ploidy[tum_c] > 4.2


def test_m06_non_wgd_triploid_filtered(chr21_22_bins):
    """M06: Genome-wide (2|1) triploid triggers raw_type='WGD' (>80% DUP), but M4 filtered_type blocks false WGD!"""
    n_bins = len(chr21_22_bins)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(20)]
    gt1 = np.ones((n_bins, 30), dtype=int)
    gt2 = np.ones((n_bins, 30), dtype=int)
    # 90% of genome is 2|1 (triploid without WGD), 10% is 1|1 so RDR normalization has two steps
    gt1[80:, 10:] = 2
    gt2[80:, 10:] = 1

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells)
    res = CNASeekPipeline(preset="Full_v2").run(inp)
    seg_df = res.classification.clone_segments_df
    assert "WGD" in set(seg_df["raw_type"])
    assert "WGD" not in set(seg_df["filtered_type"])
    assert any("NON_WGD_BROAD_GAIN" in f for f in seg_df["qc_flag"])


def test_m07_wgd_with_post_wgd_alterations(chr21_22_bins):
    """M07: WGD (2|2) + post-WGD gain (3|2) + post-WGD loss (2|1 & 2|0) -> M3 recovers tetraploid scale while V0 fails."""
    n_bins = len(chr21_22_bins)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(25)]
    gt1 = np.ones((n_bins, 35), dtype=int)
    gt2 = np.ones((n_bins, 35), dtype=int)
    gt1[:, 10:] = 2
    gt2[:, 10:] = 2
    gt1[40:120, 10:] = 3
    gt2[40:120, 10:] = 2
    gt1[200:280, 10:] = 2
    gt2[200:280, 10:] = 1
    gt1[350:410, 10:] = 2
    gt2[350:410, 10:] = 0

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells, reads_per_copy=30.0)
    res_v0 = CNASeekPipeline(preset="V0").run(inp)
    res_v2 = CNASeekPipeline(preset="Full_v2").run(inp)

    err_v0 = np.mean(np.abs((res_v0.cn.cell_hap1[:, 10:] + res_v0.cn.cell_hap2[:, 10:]) - (gt1[:, 10:] + gt2[:, 10:])))
    err_v2 = np.mean(np.abs((res_v2.cn.cell_hap1[:, 10:] + res_v2.cn.cell_hap2[:, 10:]) - (gt1[:, 10:] + gt2[:, 10:])))
    assert err_v2 < 0.15
    assert err_v2 < err_v0
    assert "WGD" in set(res_v2.classification.clone_segments_df["filtered_type"])


def test_m08_m09_50_50_mirrored_subclones_cancellation_fix(chr21_22_bins):
    """M08-M09: Exact 50:50 Mirrored Subclones (2|1 vs 1|2) where pooled BAF == 0.5 -> Full_v2 recovers mirror cleanly!"""
    n_bins = len(chr21_22_bins)
    # 25 cells Clone A + 25 cells Clone B (exact 50:50 mirror -> pooled BAF = 0.5!)
    cells = [f"clone1_cell{i+1}" for i in range(25)] + [f"clone2_cell{i+1}" for i in range(25)]
    gt1 = np.ones((n_bins, 50), dtype=int)
    gt2 = np.ones((n_bins, 50), dtype=int)
    gt1[100:220, :25], gt2[100:220, :25] = 2, 1
    gt1[100:220, 25:], gt2[100:220, 25:] = 1, 2

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells, blocks_per_bin=4, reads_per_copy=25.0)
    res_v0 = CNASeekPipeline(preset="V0").run(inp)
    res_v2 = CNASeekPipeline(preset="Full_v2").run(inp)

    assert res_v2.clustering.selected_k == 2
    mir_v2 = res_v2.classification.mirrored_clones_df
    assert not mir_v2.empty
    assert mir_v2["passed_filter"].any()

    # Check phased hcCNA accuracy after global chromosome alignment
    gt_h1_df = res_v2.to_split_dfs()["haplotype_1"].copy()
    gt_h2_df = res_v2.to_split_dfs()["haplotype_2"].copy()
    gt_h1_df.iloc[:, 1:] = gt1
    gt_h2_df.iloc[:, 1:] = gt2

    aligned_v2 = align_chromosome_haplotypes_to_gt(res_v2.to_split_dfs(), gt_h1_df, gt_h2_df)
    aligned_v0 = align_chromosome_haplotypes_to_gt(res_v0.to_split_dfs(), gt_h1_df, gt_h2_df)
    acc_v2 = np.mean(aligned_v2["haplotype_1"].iloc[105:215, 1:].to_numpy() == gt1[105:215])
    acc_v0 = np.mean(aligned_v0["haplotype_1"].iloc[105:215, 1:].to_numpy() == gt1[105:215])
    assert acc_v2 > 0.95
    assert acc_v2 > acc_v0


def test_m10_rare_subclone_mirror_recovery(chr21_22_bins):
    """M10: Rare 5% subclone (5 cells vs 95 cells) carrying mirrored CNA (3|1 vs 1|3)."""
    n_bins = len(chr21_22_bins)
    cells = [f"clone1_cell{i+1}" for i in range(95)] + [f"clone2_cell{i+1}" for i in range(5)]
    gt1 = np.ones((n_bins, 100), dtype=int)
    gt2 = np.ones((n_bins, 100), dtype=int)
    gt1[80:200, :95], gt2[80:200, :95] = 3, 1
    gt1[80:200, 95:], gt2[80:200, 95:] = 1, 3

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells, reads_per_copy=30.0)
    res_v2 = CNASeekPipeline(preset="Full_v2").run(inp)
    assert res_v2.clustering.selected_k == 2
    assert res_v2.classification.mirrored_clones_df["passed_filter"].any()


def test_m11_phase_switch_negative_control_no_false_mirror(chr21_22_bins):
    """M11: Single tumor clone (2|1) with reference-panel phase switches -> 0 false Mirrored-subclonal-CNAs!"""
    n_bins = len(chr21_22_bins)
    cells = [f"clone1_cell{i+1}" for i in range(40)]
    gt1 = np.ones((n_bins, 40), dtype=int)
    gt2 = np.ones((n_bins, 40), dtype=int)
    gt1[60:240, :] = 2
    gt2[60:240, :] = 1

    # Flip reference phase on bins 140..240!
    inp = _synth_from_gt(
        gt1, gt2, chr21_22_bins["region"].tolist(), cells,
        switch_bins=list(range(140, 240)), reads_per_copy=25.0
    )
    res_v2 = CNASeekPipeline(preset="Full_v2").run(inp)
    assert res_v2.clustering.selected_k == 1
    assert len(res_v2.classification.mirrored_clones_df) == 0
    # Verify phase switch was corrected so entire [60:240] stays on one consistent haplotype!
    maj_on_h1 = np.mean(res_v2.cn.clone_hap1[65:235, 0] > res_v2.cn.clone_hap2[65:235, 0])
    assert maj_on_h1 > 0.95 or maj_on_h1 < 0.05


def test_m12_m13_focal_and_cell_private_cna(chr21_22_bins):
    """M12-M13: 400 kb (4-bin) focal DUP + single-cell private 1.5 Mb DEL recovered without fragmenting clones."""
    n_bins = len(chr21_22_bins)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(20)]
    gt1 = np.ones((n_bins, 30), dtype=int)
    gt2 = np.ones((n_bins, 30), dtype=int)
    # Clonal 400 kb focal DUP (3|1) at bins [100:104] + clonal broad DEL (1|0) at [250:380]
    gt1[100:104, 10:], gt2[100:104, 10:] = 3, 1
    gt1[250:380, 10:], gt2[250:380, 10:] = 1, 0
    # Cell-private 1.5 Mb homozygous DEL (0|0) ONLY in cell index 15 (clone1_cell6) at [500:515]
    gt1[500:515, 15], gt2[500:515, 15] = 0, 0

    inp = _synth_from_gt(gt1, gt2, chr21_22_bins["region"].tolist(), cells, reads_per_copy=30.0)
    res = CNASeekPipeline(preset="Full_v2").run(inp)

    # Clones remain clean (normal + clone1 = 2 clones, NOT fragmented by cell 15!)
    assert res.clustering.selected_k == 2
    # Focal 400 kb DUP recovered in tumor clone
    assert np.mean((res.cn.cell_hap1[100:104, 10:] + res.cn.cell_hap2[100:104, 10:]) == 4) > 0.90
    # Private DEL recovered in cell 15 while cell 16 stays 1|1!
    assert np.mean((res.cn.cell_hap1[501:514, 15] + res.cn.cell_hap2[501:514, 15]) == 0) > 0.85
    assert np.mean((res.cn.cell_hap1[501:514, 16] + res.cn.cell_hap2[501:514, 16]) == 2) > 0.95


def test_m14_m15_m16_arm_whole_chrom_snp_desert_high_amp(chr21_22_bins):
    """M14-M16: Whole-chromosome WCL/WCD, SNP-desert zero false LOH, and high-level 6|1 focal amplification."""
    n_bins = len(chr21_22_bins)
    cells = [f"normal_cell{i+1}" for i in range(10)] + [f"clone1_cell{i+1}" for i in range(20)]
    gt1 = np.ones((n_bins, 30), dtype=int)
    gt2 = np.ones((n_bins, 30), dtype=int)

    chr21_m = (chr21_22_bins["chrom"] == "chr21").to_numpy()
    chr22_m = (chr21_22_bins["chrom"] == "chr22").to_numpy()
    # Whole-chr21 duplication (2|1 -> WCD)
    gt1[chr21_m, 10:] = 2
    gt2[chr21_m, 10:] = 1
    # High-level 6|1 focal oncogene amplification on chr22 (10 bins = 1 Mb)
    c22_idx = np.where(chr22_m)[0]
    gt1[c22_idx[50:60], 10:] = 6
    gt2[c22_idx[50:60], 10:] = 1

    # Zero-SNP desert on diploid chr22 bins [150:180]
    desert_slice = slice(int(c22_idx[150]), int(c22_idx[180]))
    inp = _synth_from_gt(
        gt1, gt2, chr21_22_bins["region"].tolist(), cells,
        zero_snp_slice=desert_slice, reads_per_copy=30.0
    )
    res = CNASeekPipeline(preset="Full_v2").run(inp)

    # Verify WCD on chr21
    assert "WCD" in set(res.classification.clone_segments_df["filtered_type"])
    # Verify high-level amplification (total CN == 7) recovered accurately
    tot_amp = res.cn.cell_hap1[c22_idx[51:59], 10:] + res.cn.cell_hap2[c22_idx[51:59], 10:]
    assert np.mean(tot_amp == 7) > 0.85
    # Verify zero-SNP desert stays 1|1 (zero false LOH!)
    d_h1 = res.cn.cell_hap1[desert_slice, 10:]
    d_h2 = res.cn.cell_hap2[desert_slice, 10:]
    assert np.mean((d_h1 == 1) & (d_h2 == 1)) > 0.95
