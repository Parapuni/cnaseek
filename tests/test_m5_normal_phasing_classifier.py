"""Regression coverage for M5 clustering, phasing, event calls, and alignment QC."""

import numpy as np
import pytest

from cnaseek.binning import build_adaptive_windows, generate_reference_bins, parse_regions
from cnaseek.classifier import classify_hccna_events
from cnaseek.cli import main
from cnaseek.clustering import ClusteringOutput, cluster_cells_m1, detect_normal_cells
from cnaseek.cn_caller import CopyNumberOutput
from cnaseek.config import get_preset_config
from cnaseek.evaluator import _annotate_gt_11class_bins
from cnaseek.io.matrix_io import load_matrix_dir
from cnaseek.phasing import global_phasing_m1, local_phasing_m1
from cnaseek.pipeline import CNASeekPipeline, CNASeekResult


@pytest.mark.parametrize("bimodal", [True, False])
def test_ward_flat_clone_recovers_normals_from_library_modes(bimodal):
    starts = np.arange(300) * 100_000
    bins = parse_regions([f"chr1:{start + 1}-{start + 100_000}" for start in starts])
    # Low counts, a noisy 1 Mb pattern, and a slower coverage wave shared by the flat cells.
    wave = np.tile([4, 1, 7, 2, 6, 3, 1, 0, 6, 0], 30)
    wave += np.where(starts // 5_000_000 % 2 == 0, 1, -1) * (np.arange(300) % 10 < 3)
    raw = np.repeat(wave[:, None], 24, axis=1)
    if bimodal:
        raw[:, 8:16] *= 2
    raw[150:, 16:] *= 3
    ref = np.full(300, 20)
    rdr = CNASeekPipeline.compute_rdr_from_counts(raw, ref)
    a = np.full_like(raw, 2)
    b = a.copy()
    a[150:, 16:] = 6
    coverage = raw.sum(axis=1)
    snps = (a + b).sum(axis=1)
    windows = build_adaptive_windows(bins, coverage, snps, use_adaptive=False)

    cfg = get_preset_config("Full_v2", k_max=2)
    # Five Mb smoothing passes the flat profiles, while the allelic check still rejects CNN-LOH.
    assert detect_normal_cells(raw, ref, rdr, a, b, cfg)[:16].all()
    loh_a, loh_b = 2 * a, np.zeros_like(b)
    assert not detect_normal_cells(raw, ref, rdr, loh_a, loh_b, cfg).any()

    # Tighten the individual flatness gate to exercise recovery after Ward.
    cfg.normal_delta_thresh = 0.02
    assert not detect_normal_cells(raw, ref, rdr, a, b, cfg).any()
    result = cluster_cells_m1(rdr, a, b, raw, ref, windows, cfg)
    assert result.selected_k == (3 if bimodal else 2)
    np.testing.assert_array_equal(result.normal_cells, bimodal & (np.arange(24) < 8))
    assert len(set(result.clone_ids[8:16])) == 1
    assert result.clone_ids[8] != result.clone_ids[16]
    assert result.normal_clones.get("normal", False) == bimodal

    verified = np.zeros(24, dtype=bool)
    protected = cluster_cells_m1(rdr, a, b, raw, ref, windows, cfg, verified_normals=verified)
    np.testing.assert_array_equal(protected.normal_cells, verified)
    assert protected.selected_k == 2


@pytest.mark.parametrize("switched", [True, False])
def test_global_phasing_uses_physical_distance_across_diploid_gap(switched):
    # Twelve balanced bins separate the first two islands. The last two informative
    # bins are adjacent in the array, but physically separated by many megabases.
    offsets = np.r_[np.arange(17) * 100_000, 11_600_000]
    bins = parse_regions([f"chr1:{start + 1}-{start + 100_000}" for start in offsets])
    a = np.full((len(bins), 4), 10)
    b = a.copy()
    a[[0, 1, 14, 15, 16, 17]] = 50
    if switched:
        a[14:], b[14:] = b[14:].copy(), a[14:].copy()
    else:
        # The distant CNA really gained the opposite haplotype. Preserve its reference phase.
        a[17], b[17] = b[17].copy(), a[17].copy()
    rdr = np.ones_like(a, dtype=float)
    rdr[[0, 1, 14, 15, 16, 17]] = 1.5
    cfg = get_preset_config("Full_v2", phase_switch_prob=0.015)
    windows = build_adaptive_windows(bins, rdr.sum(axis=1), (a + b).sum(axis=1), use_adaptive=False)
    phased = global_phasing_m1(rdr, a, b, np.arange(len(bins)), bins, np.zeros(4), cfg, windows)
    assert (phased.bin_A[[0, 1, 14, 15, 16]] > phased.bin_B[[0, 1, 14, 15, 16]]).all()
    assert phased.bin_signs[17] == (-1 if switched else 1)


def test_local_phasing_bridges_physical_gap_and_respects_uncorrelated_phase_set():
    offsets = np.arange(13) * 100_000
    bins = parse_regions([f"chr1:{start + 1}-{start + 100_000}" for start in offsets])
    a = np.zeros((13, 2))
    b = a.copy()
    a[0, 0] = 100
    b[11, 0] = 100
    a[12, 1] = 100  # Informative for a different cell and independent of the prior PS.
    phase_sets = ["ps1"] * 12 + ["ps2"]
    cfg = get_preset_config("Full_v2", phase_switch_prob=0.015)
    oriented_a, oriented_b, _, _ = local_phasing_m1(
        a, b, np.arange(len(bins)), bins, cfg, block_phase_sets=phase_sets,
    )
    assert oriented_a[11, 0] == 100
    assert oriented_a[12, 1] == 100
    assert not oriented_b.any()


def test_arm_gain_breadth_and_acrocentric_whole_chromosome_gain():
    bins = generate_reference_bins(1_000_000, chromosomes=["chr1", "chr2", "chr21"])
    ch, starts, ends = (bins[col].to_numpy() for col in ("chrom", "start", "end"))
    p_gain = (ch == "chr1") & (starts > 1_000_000) & (ends <= 121_700_000)
    q_gain = (ch == "chr1") & (starts >= 125_100_000) & (ends <= 215_000_000)
    acro_gain = (ch == "chr21") & (starts >= 13_000_000)
    callable_bins = (ch != "chr21") | acro_gain
    a = np.where(p_gain | q_gain | acro_gain, 2, 1)[:, None]
    b = np.ones_like(a)
    # A focal event breaks the state run inside the p-arm gain.
    a[20] = 3
    p_loss = (ch == "chr2") & (ends <= 91_800_000)
    focal_del = p_loss & (starts == 20_000_001)
    b[p_loss] = 0
    a[focal_del] = 0
    cfg = get_preset_config("Full_v2", bin_size=1_000_000)
    classified = classify_hccna_events(
        a, b, a, b, ["cell1"], ["clone1"], np.zeros(1, dtype=int), {},
        20 * a, 20 * b, (a + b) / 2, np.ones(len(bins)), bins, cfg, callable_bins,
    )
    segments = classified.clone_segments_df
    chr1 = segments[segments["Chrom"] == "chr1"]
    assert chr1.loc[chr1["End"] <= 121_700_000, "raw_type"].tolist() == ["ARM-DUP"] * 3
    assert chr1.loc[chr1["Start"] >= 125_100_000, "raw_type"].tolist() == ["DUP"]
    assert segments.loc[segments["Chrom"] == "chr2", "raw_type"].tolist() == ["ARM-DEL", "DEL", "ARM-DEL"]
    assert segments.loc[segments["Chrom"] == "chr21", "filtered_type"].tolist() == ["WCD"]
    assert classified.cell_bins_annotated_df["type"].tolist() == segments["raw_type"].tolist()
    evaluated, _, _ = _annotate_gt_11class_bins(a, b, bins, callable_mask=callable_bins)
    assert (evaluated[p_gain] == "ARM-DUP").all()
    assert (evaluated[acro_gain] == "WCD").all()


def test_low_snp_export_preserves_single_copy_haplotype():
    bins = parse_regions(["chr1:1-100000", "chr1:100001-200000", "chr1:200001-300000"])
    h1, h2 = np.array([[1], [0], [2]]), np.array([[0], [1], [0]])
    names, clones = ["cell1"], ["clone1"]
    cfg = get_preset_config("Full_v2")
    labels = np.zeros(1, dtype=int)
    cn = CopyNumberOutput(h1, h2, h1, h2, {}, {}, {})
    counts = np.zeros_like(h1)
    classified = classify_hccna_events(
        h1, h2, h1, h2, names, clones, labels, {}, counts, counts,
        np.ones_like(h1), np.ones(len(bins)), bins, cfg,
    )
    assert classified.clone_segments_df["filtered_type"].tolist() == ["UNRESOLVED_LOW_SNP"] * 3
    clusters = ClusteringOutput(np.array(clones), labels, clones, np.zeros(1, dtype=bool), {}, 1, np.ones(1))
    result = CNASeekResult(cfg, bins, names, None, None, clusters, [], cn, classified, 0, 0)
    assert result.to_haplotype_combined_df()["cell1"].tolist() == ["1|0", "0|1", "1|1"]


@pytest.mark.parametrize("mode", ["bam-dir", "bam-manifest", "barcoded-bam", "whitelisted"])
def test_min_cell_reads_keeps_alignment_columns_and_qc_in_sync(mode, tmp_path, capsys):
    folder = tmp_path / "cells"
    folder.mkdir()
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr21\tLN:46709983\n"
    depths = {"a_failed": 1, "b_normal": 4, "c_tumor": 6}
    by_cell = {
        cell: [f"{cell}_{i}\t0\tchr21\t2\t60\t1M\t*\t0\t0\t{'AG'[i % 2]}\tI"
               for i in range(depth)]
        for cell, depth in depths.items()
    }
    for cell, reads in by_cell.items():
        (folder / f"{cell}.sam").write_text(header + "\n".join(reads) + "\n", encoding="utf-8")
    manifest = tmp_path / "cells.tsv"
    # Manifest order differs from directory and barcode discovery order.
    manifest.write_text("cell_id\tpath\n" + "".join(
        f"{cell}\tcells/{cell}.sam\n" for cell in reversed(depths)
    ), encoding="utf-8")
    barcoded = tmp_path / "barcoded.sam"
    barcoded.write_text(header + "".join(
        f"{read}\tCB:Z:{cell}\n" for cell, reads in by_cell.items() for read in reads
    ), encoding="utf-8")
    whitelist = tmp_path / "whitelist.txt"
    whitelist.write_text("\n".join(reversed(depths)) + "\n", encoding="utf-8")
    normals = tmp_path / "normals.txt"
    normals.write_text("a_failed\nb_normal\n", encoding="utf-8")
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tdonor\n"
        "chr21\t2\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n", encoding="utf-8",
    )
    sources = {
        "bam-dir": ["--bam-dir", folder],
        "bam-manifest": ["--bam-manifest", manifest],
        "barcoded-bam": ["--barcoded-bam", barcoded],
        "whitelisted": ["--barcoded-bam", barcoded, "--cell-barcodes", whitelist],
    }
    matrix_dir = tmp_path / "matrices"
    args = [
        "call", *sources[mode], "--phased-vcf", vcf, "--normal-cells", normals,
        "--bin-size", "5000000", "--block-size", "1000000",
        "--save-matrices", matrix_dir, "--outdir", tmp_path / "calls",
    ]
    assert main([str(arg) for arg in args] + ["--min-cell-reads", "3"]) == 0, capsys.readouterr().err
    data = load_matrix_dir(matrix_dir)
    expected = ["b_normal", "c_tumor"]
    if mode in {"bam-manifest", "whitelisted"}:
        expected.reverse()
    assert data.cell_names == expected
    assert data.known_normal_cells == ["b_normal"]

    result = CNASeekPipeline(get_preset_config("Full_v2", bin_size=5_000_000)).run(data)
    qc = result.to_cell_qc_df(data)
    assert list(qc.columns) == [
        "cell_id", "clone_id", "total_reads", "total_snp_reads", "rdr_mad_lag1",
        "is_normal_cell", "confidence",
    ]
    assert qc["cell_id"].tolist() == expected
    assert qc["is_normal_cell"].tolist() == [cell == "b_normal" for cell in expected]
    assert qc["total_reads"].tolist() == qc["total_snp_reads"].tolist() == [depths[cell] for cell in expected]
    assert qc["rdr_mad_lag1"].tolist() == [0.0, 0.0]
    assert qc["confidence"].between(0, 1).all()
    assert list(result.to_clusters_df().columns) == ["cell_id", "clone_id", "confidence", "is_normal_cell"]

    assert main([str(arg) for arg in args] + ["--min-cell-reads", "7"]) == 1
    assert "No cells retained after applying min_cell_reads" in capsys.readouterr().err
    assert main([str(arg) for arg in args] + ["--min-cell-reads", "5"]) == 1
    assert "No designated normal cells retained after applying min_cell_reads" in capsys.readouterr().err


def test_private_scan_preserves_well_phased_heterogeneous_chromosome():
    """A cell matching its multi-segment parent clone must not be overwritten as a whole-chrom private CNA."""
    from cnaseek.cn_caller import _build_state_table, _scan_cell_private_cnas

    n = 120
    clone_a = np.full(n, 2, dtype=int)
    clone_b = np.full(n, 2, dtype=int)
    clone_a[15:40], clone_b[15:40] = 3, 2
    clone_a[55:80], clone_b[55:80] = 2, 1
    clone_a[90:110], clone_b[90:110] = 2, 0
    ploidy = float((clone_a + clone_b).mean())
    cell_rdr = (clone_a + clone_b) / ploidy
    cell_A = (clone_a * 20).astype(float)
    cell_B = (clone_b * 20).astype(float)

    cfg = get_preset_config("Full_v2")
    out_a, out_b = _scan_cell_private_cnas(
        cell_rdr, cell_A, cell_B, clone_a, clone_b, ploidy, [(0, n)],
        _build_state_table(cfg.max_cn), cfg,
    )
    np.testing.assert_array_equal(out_a, clone_a)
    np.testing.assert_array_equal(out_b, clone_b)
