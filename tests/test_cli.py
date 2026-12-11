import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from cnaseek import CNASeekPipeline
from cnaseek.binning import HG38_CENTROMERES
from cnaseek.io.hcbench_export import export_result_for_hcbench
from cnaseek.io.matrix_io import load_matrix_dir

_OUTPUTS = {
    "haplotype_combined.csv", "haplotype_1.csv", "haplotype_2.csv", "minor.csv", "major.csv",
    "minor_major.csv", "clusters.csv", "clone_segments_11class.csv",
    "mirrored_subclonal_cnas_pred.csv", "run_metadata.json",
}


def _cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "cnaseek.cli", *map(str, args)],
        env=env, text=True, encoding="utf-8", capture_output=True, timeout=90,
    )


@pytest.fixture
def neutral_matrices(tmp_path):
    matrix_dir = tmp_path / "matrices"
    matrix_dir.mkdir()
    for name, value in (("rdr", 1), ("allele_A", 30), ("allele_B", 30)):
        with (matrix_dir / f"{name}.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["region", *[f"cell{i}" for i in range(6)]])
            for i in range(12):
                writer.writerow([f"chr21:{i * 100000 + 1}-{(i + 1) * 100000}", *([value] * 6)])
    return matrix_dir


def test_info():
    result = _cli("info")
    assert result.returncode == 0, result.stderr
    for component in ("2.0.0a1", "Python", "numpy", "scipy", "pandas", "scikit-learn",
                      "matplotlib", "pysam", "hcdsim", "hcbench"):
        assert component in result.stdout


def test_demo_without_optional_dependencies(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "class BlockOptionals:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'hcdsim', 'hcbench', 'matplotlib', 'pysam'}:\n"
        "            raise AssertionError(f'Unexpected optional import: {fullname}')\n"
        "sys.meta_path.insert(0, BlockOptionals())\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), env.get("PYTHONPATH"))))
    outdir = tmp_path / "demo"
    result = _cli("demo", "--outdir", outdir, env=env)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["Preset"] == "Full_v2"
    assert summary["True_K"] == 3
    assert 0 <= summary["Mirrored_F1"] <= 1
    assert {path.name for path in outdir.iterdir()} == _OUTPUTS


def test_call_writes_all_files_and_respects_overwrite(neutral_matrices, tmp_path):
    outdir = tmp_path / "call"
    args = ("call", "--matrix-dir", neutral_matrices, "--outdir", outdir, "--genome", "hg19")
    result = _cli(*args)
    assert result.returncode == 0, result.stderr
    assert {path.name for path in outdir.iterdir()} == _OUTPUTS
    metadata = json.loads((outdir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["config"]["genome"] == "hg19"
    assert metadata["n_bins"] == 12
    segments = pd.read_csv(outdir / "clone_segments_11class.csv")
    assert segments.empty
    assert list(segments.columns) == [
        "clone", "Chrom", "Start", "End", "Segment", "n_bins", "value", "size", "base_type",
        "raw_type", "filtered_type", "snp_reads", "phase_conf", "confidence", "qc_flag",
    ]
    mirrored = pd.read_csv(outdir / "mirrored_subclonal_cnas_pred.csv")
    assert mirrored.empty
    assert list(mirrored.columns) == [
        "Chromosome", "Start", "End", "region", "Segment", "size", "Clone1", "Clone2",
        "Clone1_CNA", "Clone2_CNA", "n_bins", "clone1_snp_reads", "clone2_snp_reads",
        "log_bf", "phase_conf", "confidence", "qc_flag", "passed_filter",
    ]

    marker = outdir / "clusters.csv"
    marker.write_text("existing data", encoding="utf-8")
    other = outdir / "notes.txt"
    other.write_text("keep this", encoding="utf-8")
    result = _cli(*args)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert marker.read_text(encoding="utf-8") == "existing data"

    result = _cli(*args, "--overwrite", "--bin-size", 50_000)
    assert result.returncode == 0, result.stderr
    assert len(pd.read_csv(marker)) == 6
    metadata = json.loads((outdir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["config"]["bin_size"] == 50_000
    assert other.read_text(encoding="utf-8") == "keep this"


def test_cli_argument_and_input_errors(tmp_path):
    outdir = tmp_path / "call"
    result = _cli("call", "--outdir", outdir)
    assert result.returncode == 2
    assert "usage:" in result.stderr
    result = _cli("call", "--matrix-dir", tmp_path, "--outdir", outdir)
    assert result.returncode == 1
    assert "Missing rdr" in result.stderr
    assert "Traceback" not in result.stderr
    result = _cli("call", "--barcoded-bam", "cells.bam", "--outdir", outdir)
    assert result.returncode == 2
    assert "require --phased-vcf" in result.stderr
    assert not outdir.exists()


@pytest.fixture
def sparse_alignments(tmp_path):
    bam_dir = tmp_path / "per-cell"
    bam_dir.mkdir()
    cells = [f"cell{i}-1" for i in range(6)]
    # Use SQ order for reading and expect canonical genomic order in the matrices.
    chroms = ("chr22", "chr21")
    lengths = {chrom: HG38_CENTROMERES[chrom][2] for chrom in chroms}
    header = "@HD\tVN:1.6\tSO:coordinate\n" + "".join(
        f"@SQ\tSN:{chrom[3:]}\tLN:{lengths[chrom]}\n" for chrom in chroms
    )
    loci = [(chrom, 1 + i * 5_000_000) for chrom in chroms for i in range(4)]

    def records(cell_ids, barcoded=False):
        return "".join(
            f"r{i}\t0\t{chrom[3:]}\t{pos}\t60\t1M\t*\t0\t0\t{base}\tI"
            + (f"\tCB:Z:{cell}" if barcoded else "") + "\n"
            for chrom, pos in loci for cell in cell_ids for i, base in enumerate("AGAG")
        )

    for cell in cells:
        (bam_dir / f"{cell}.sam").write_text(header + records([cell]), encoding="utf-8")
    barcoded = tmp_path / "barcoded.sam"
    barcoded.write_text(header + records(cells, barcoded=True), encoding="utf-8")
    normal = tmp_path / "normal.sam"
    normal.write_text(header + records(cells[:1]), encoding="utf-8")
    manifest = tmp_path / "cells.tsv"
    manifest.write_text("cell_id\tpath\n" + "".join(f"{cell}\tper-cell/{cell}.sam\n" for cell in cells),
                        encoding="utf-8")
    normal_cells = tmp_path / "normal.txt"
    normal_cells.write_text(f"{cells[0]}\n", encoding="utf-8")
    whitelist = tmp_path / "barcodes.txt"
    whitelist.write_text("\n".join(reversed(cells)) + "\n", encoding="utf-8")
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        + "".join(f"##contig=<ID={chrom},length={size}>\n" for chrom, size in lengths.items())
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tdonor\n"
        + "".join(f"{chrom}\t{pos}\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n" for chrom, pos in loci),
        encoding="utf-8",
    )
    return dict(bam_dir=bam_dir, barcoded=barcoded, normal=normal, manifest=manifest,
                normal_cells=normal_cells, whitelist=whitelist, vcf=vcf, cells=cells)


@pytest.mark.parametrize("input_mode,reference_mode", [
    ("bam-dir", "matched_normal"), ("bam-manifest", "normal_cells"), ("barcoded-bam", "cohort_relative"),
])
def test_call_from_alignments(sparse_alignments, tmp_path, input_mode, reference_mode):
    paths = sparse_alignments
    inputs = {"bam-dir": paths["bam_dir"], "bam-manifest": paths["manifest"], "barcoded-bam": paths["barcoded"]}
    reference = {
        "matched_normal": ("--normal-bam", paths["normal"]),
        "normal_cells": ("--normal-cells", paths["normal_cells"]),
        "cohort_relative": ("--cohort-relative", "--cell-barcodes", paths["whitelist"]),
    }
    outdir = tmp_path / "calls"
    matrix_dir = tmp_path / "matrices"
    args = ("call", f"--{input_mode}", inputs[input_mode], "--phased-vcf", paths["vcf"],
            "--vcf-sample", "donor", "--genome", "hg38", "--chroms", "22,chr21",
            "--bin-size", 5_000_000, "--block-size", 1_000_000,
            *reference[reference_mode], "--save-matrices", matrix_dir, "--outdir", outdir)
    result = _cli(*args)
    assert result.returncode == 0, result.stderr
    assert {path.name for path in outdir.iterdir()} == _OUTPUTS
    meta = json.loads((outdir / "run_metadata.json").read_text(encoding="utf-8"))
    assert (meta["reference_mode"], meta["n_bins"], meta["n_cells"]) == (reference_mode, 21, 6)
    saved = load_matrix_dir(matrix_dir)
    expected = paths["cells"] if input_mode != "barcoded-bam" else paths["cells"][::-1]
    assert saved.cell_names == expected
    assert saved.regions[0] == "chr21:1-5000000"
    assert saved.regions[-1] == "chr22:50000001-50818468"
    assert saved.block_regions[0] == "chr21:1-1000000"
    assert (saved.raw_counts.sum(axis=0) == 32).all()
    assert (saved.block_A.sum(axis=0) == 16).all()
    assert (saved.block_B.sum(axis=0) == 16).all()

    if input_mode == "barcoded-bam":
        stale = matrix_dir / "rdr.csv"
        stale.write_text("stale", encoding="utf-8")
        collision = _cli(*args)
        assert collision.returncode == 1 and "already exists" in collision.stderr
        assert stale.read_text(encoding="utf-8") == "stale"
        overwritten = _cli(*args, "--overwrite")
        assert overwritten.returncode == 0, overwritten.stderr
        assert not stale.exists()


@pytest.mark.parametrize("args,message", [
    (("--matrix-dir", "missing", "--phased-vcf", "absent"), "incompatible with --matrix-dir"),
    (("--matrix-dir", "missing", "--cohort-relative"), "incompatible with --matrix-dir"),
    (("--matrix-dir", "missing", "--min-mapq", "20"), "incompatible with --matrix-dir"),
    (("--matrix-dir", "missing", "--save-matrices", "unused"), "incompatible with --matrix-dir"),
    (("--bam-dir", "missing", "--barcode-tag", "CB"), "require --barcoded-bam"),
    (("--matrix-dir", "missing", "--min-cell-reads", "10000"), "incompatible with --matrix-dir"),
    (("--bam-dir", "missing", "--phased-vcf", "absent"), "require one of --normal-bam"),
    (("--bam-dir", "missing", "--phased-vcf", "absent", "--cohort-relative", "--normal-bam", "absent"),
     "not allowed with argument"),
    (("--barcoded-bam", "missing", "--phased-vcf", "absent", "--cohort-relative", "--block-size", "30000"),
     "must be divisible"),
])
def test_alignment_preflight_rejects_incompatible_arguments(tmp_path, args, message):
    output = tmp_path / "calls"
    result = _cli("call", *args, "--outdir", output)
    assert result.returncode == 2
    assert message in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_failed_export_preserves_output_directory(neutral_matrices, tmp_path, monkeypatch, existing):
    outdir = tmp_path / "call"
    result = CNASeekPipeline().run(load_matrix_dir(neutral_matrices))
    if existing:
        export_result_for_hcbench(result, outdir)
    before = {path.name: path.read_bytes() for path in outdir.glob("*")}
    original_write = pd.DataFrame.to_csv

    def fail_last_csv(frame, path, *args, **kwargs):
        if Path(path).name == "mirrored_subclonal_cnas_pred.csv":
            raise OSError("simulated disk failure")
        return original_write(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_last_csv)
    with pytest.raises(OSError, match="simulated disk failure"):
        export_result_for_hcbench(result, outdir, overwrite=existing)
    assert outdir.exists() == existing
    assert {path.name: path.read_bytes() for path in outdir.glob("*")} == before
    assert not list(tmp_path.glob(".call.*"))
