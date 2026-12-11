"""Synthetic upstream regressions using the standard-library SAM and VCF readers."""

from dataclasses import replace
import gzip
from pathlib import Path
import sys

import numpy as np
import pytest

from cnaseek import CNASeekPipeline
from cnaseek.binning import HG38_CENTROMERES, generate_reference_bins
from cnaseek.io.bam_io import (
    SamtoolsBackend,
    extract_from_bam_dir,
    extract_from_bam_manifest,
    extract_from_barcoded_bam,
    load_phased_snps_vcf,
)
from cnaseek.io.matrix_io import load_matrix_dir, save_matrix_dir


def _write_text(path, text):
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _sam(path, contigs, reads):
    header = ["@HD\tVN:1.6\tSO:coordinate", *[f"@SQ\tSN:{c}\tLN:{n}" for c, n in contigs]]
    return _write_text(path, "\n".join([*header, *reads]) + "\n")


def _read(pos, seq="A", *, qname="read", flag=0, chrom="1", mapq=60, cigar=None, qual=None, tags=()):
    cigar = cigar or f"{len(seq)}M"
    qual = "I" * len(seq) if qual is None else qual
    return "\t".join(map(str, (qname, flag, chrom, pos, mapq, cigar, "*", 0, 0, seq, qual, *tags)))


def _vcf(path, rows, *, metadata=(), samples=("sample",)):
    header = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT"
    records = ["\t".join(map(str, (chrom, pos, ".", ref, alt, ".", filt, ".", fmt, *calls)))
               for chrom, pos, ref, alt, filt, fmt, calls in rows]
    return _write_text(path, "\n".join(["##fileformat=VCFv4.2", *metadata,
                                        "\t".join([header, *samples]), *records]) + "\n")


def _snp(pos, *, chrom="chr1", gt="0|1"):
    return chrom, pos, "A", "G", "PASS", "GT", [gt]


def _options(length=21):
    return {"contig_lengths": {"chr1": length}, "bin_size": 10, "block_size": 5}


def test_ps_runs_desert_tiles_and_terminal_bin_roundtrip(tmp_path):
    length = HG38_CENTROMERES["chr21"][2]
    bins = generate_reference_bins(length - 1, chromosomes=["chr21"])
    assert bins["region"].tolist() == [f"chr21:1-{length - 1}", f"chr21:{length}-{length}"]

    bam_dir = tmp_path / "cells"
    bam_dir.mkdir()
    _sam(bam_dir / "cell.sam.gz", [("1", 21), ("chrX", 100)], [
        _read(1, "AAA"), _read(10, "AG"), _read(21, "G"), _read(1, chrom="chrX"),
    ])
    vcf = _vcf(tmp_path / "phased.vcf.gz", [
        ("chr1", 3, "A", "G", "PASS", "PS:DP:GT", ["A:8:0/1", "A:8:0|1"]),
        ("chr1", 2, "A", "G", ".", "PS:GT", ["B:0/1", "B:1|0"]),
        ("chr1", 1, "A", "G", "PASS", "GT:PS", ["0/1:A", "0|1:A"]),
        ("chr1", 4, "A", "G", "LowQual", "GT:PS", ["0|1:C", "0|1:C"]),
        ("chr1", 6, "A", "G,C", "PASS", "GT", ["0|1", "0|1"]),
        ("chr1", 17, "A", "G", "PASS", "DP", ["8", "8"]),
        ("chr1", 19, "A", "G", "PASS", "GT", ["0/1", "0/1"]),
        ("chr1", 11, "A", "G", "PASS", "GT:PS", ["0/1:.", "0|1:."]),
        ("chr1", 21, "A", "G", "PASS", "GT", ["0/1", "0|1"]),
    ], metadata=['##contig=<ID=chr1,description="a,b",length=21>'], samples=("unused", "donor"))
    with pytest.raises(ValueError, match="Multisample VCF"):
        load_phased_snps_vcf(vcf, contig_lengths={"chr1": 21})
    with pytest.raises(ValueError, match="Unknown VCF sample"):
        load_phased_snps_vcf(vcf, "other", {"chr1": 21})
    snps = load_phased_snps_vcf(vcf, 1, {"1": 21})["chr1"]
    assert [snp.pos for snp in snps] == [1, 2, 3, 11, 21]
    assert snps[-1].phase_set == snps[-2].phase_set == "__default__"

    data = extract_from_bam_dir(bam_dir, vcf, vcf_sample="donor", chroms=["1"],
                                cohort_relative=True, **_options())
    assert data.regions == ["chr1:1-10", "chr1:11-20", "chr1:21-21"]
    assert data.block_regions == ["chr1:1-1", "chr1:2-2", "chr1:3-3", "chr1:6-10",
                                  "chr1:11-15", "chr1:16-20", "chr1:21-21"]
    assert data.block_phase_sets == ["A", "B", "A", None, "__default__", None, "__default__"]
    np.testing.assert_array_equal(data.block_to_bin, [0, 0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(data.raw_counts[:, 0], [2, 0, 1])
    np.testing.assert_array_equal(data.block_A[:, 0], [1, 0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(data.block_B[:, 0], [0, 1, 0, 0, 1, 0, 1])

    # Include decimals requiring full floating-point round-trip precision.
    data.rdr[0, 0] = np.nextafter(1., 2.)
    data.normal_ref_counts[0] = np.nextafter(2., 3.)
    out = tmp_path / "matrices"
    assert set(save_matrix_dir(data, out)) == {"rdr", "allele_A", "allele_B", "raw_counts", "normal_ref"}
    assert (out / "normal_ref.tsv").read_text(encoding="utf-8").splitlines()[0] == "region\treads"
    loaded = load_matrix_dir(out)
    assert loaded.regions == data.regions
    assert loaded.block_regions == data.block_regions
    assert loaded.block_phase_sets == data.block_phase_sets
    assert loaded.cell_names == data.cell_names
    for attr in ("rdr", "block_A", "block_B", "block_to_bin", "raw_counts", "normal_ref_counts"):
        np.testing.assert_array_equal(getattr(loaded, attr), getattr(data, attr))


def test_paired_observations_and_strict_coordinate_order(tmp_path):
    path = tmp_path / "cells.sam"
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(3)])
    cb = ("CB:Z:sample-1",)
    reads = [
        _read(1, "AAA", qname="winner", flag=65, qual="555", tags=cb),
        _read(1, "AAA", qname="conflict", flag=65, tags=cb),
        _read(1, "AAA", qname="*", flag=65, tags=cb),
        _read(1, "AAA", qname="groups", flag=65, tags=(*cb, "RG:Z:first")),
        _read(1, "AAA", qname="agree", flag=65, tags=cb),
        _read(1, "AAA", qname="cells", flag=65, tags=cb),
        _read(2, "AG", qname="winner", flag=129, tags=cb),
        _read(2, "AG", qname="conflict", flag=129, tags=cb),
        _read(2, "AG", qname="*", flag=129, tags=cb),
        _read(2, "AG", qname="groups", flag=129, tags=(*cb, "RG:Z:second")),
        _read(2, "AA", qname="agree", flag=129, tags=cb),
        _read(2, "AG", qname="cells", flag=129, tags=("CB:Z:sample-2",)),
        _read(4, tags=cb),
        _read(5, tags=("CB:Z:excluded",)),
    ]
    _sam(path, [("1", 21)], reads)
    data = extract_from_barcoded_bam(path, vcf, cell_barcodes=["sample-2", "sample-1"],
                                    cohort_relative=True, **_options())
    assert data.cell_names == ["sample-2", "sample-1"]
    np.testing.assert_array_equal(data.raw_counts[0], [1, 12])
    np.testing.assert_array_equal(data.block_A[0], [0, 4])
    np.testing.assert_array_equal(data.block_B[0], [1, 3])
    discovered = extract_from_barcoded_bam(path, vcf, min_cell_reads=2, cohort_relative=True, **_options())
    assert discovered.cell_names == ["sample-1"]
    with pytest.raises(ValueError, match="No cells retained"):
        extract_from_barcoded_bam(path, vcf, min_cell_reads=99, cohort_relative=True, **_options())
    with pytest.raises(ValueError, match="No usable allele observations"):
        extract_from_barcoded_bam(path, vcf, cell_barcodes=["excluded"], cohort_relative=True, **_options())

    # An ineligible alignment still invalidates the physical sort order.
    _sam(path, [("1", 21)], [*reads, _read(1, flag=1024)])
    with pytest.raises(ValueError, match="out-of-order alignment"):
        extract_from_barcoded_bam(path, vcf, min_cell_reads=2, cohort_relative=True, **_options())


def test_cigar_and_alignment_filters(tmp_path):
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("cell_id\tpath\ncell\tcell.sam\n", encoding="utf-8")
    _sam(tmp_path / "cell.sam", [("1", 10)], [
        _read(2, "TACG=GAT", flag=16, cigar="1H1S2M1I1=1X1D1N1P1M1S1H"),
        _read(2, qual="!"), _read(2, qual="*"), _read(2, "*", qual="*"),
        _read(2, mapq=255), _read(2, mapq=19),
        *[_read(2, flag=flag) for flag in (4, 256, 512, 1024, 2048)],
    ])
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(pos) for pos in range(2, 9)])
    data = extract_from_bam_manifest(manifest, vcf, cohort_relative=True, **_options(10))
    assert data.cell_names == ["cell"]
    np.testing.assert_array_equal(data.raw_counts, [[4]])
    np.testing.assert_array_equal(data.block_A[:, 0], [1, 1])
    np.testing.assert_array_equal(data.block_B[:, 0], [1, 0])
    unfiltered = extract_from_bam_manifest(manifest, vcf, min_baseq=0, cohort_relative=True, **_options(10))
    np.testing.assert_array_equal(unfiltered.block_A[:, 0], [3, 1])
    manifest.write_text("cell\tcell.sam\ncell\tcell.sam\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate cell IDs"):
        extract_from_bam_manifest(manifest, vcf, cohort_relative=True, **_options(10))


@pytest.mark.parametrize("rows,metadata,match", [
    ([_snp(1), _snp(2, chrom="1")], [], "alias collision"),
    ([_snp(1)], ["##contig=<ID=1,length=10>"], "alias collision"),
    ([_snp(1)], ["##contig=<ID=chr1,length=11>"], "VCF contig length mismatch"),
    ([_snp(0)], [], "out of bounds"),
    ([_snp(11)], [], "out of bounds"),
    ([_snp(1), _snp(1, gt="1|0")], [], "duplicate phased SNP"),
    ([_snp(1, gt="0/1")], [], "no usable phased SNPs"),
])
def test_vcf_validation(tmp_path, rows, metadata, match):
    vcf = _vcf(tmp_path / "phased.vcf", rows, metadata=metadata)
    with pytest.raises(ValueError, match=match):
        load_phased_snps_vcf(vcf, contig_lengths={"chr1": 10})


def test_alignment_header_validation(tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    path = cells / "cell.sam"
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(1)])
    _sam(path, [("1", 21), ("chr1", 21)], [_read(1)])
    with pytest.raises(ValueError, match="alias collision"):
        extract_from_bam_dir(cells, vcf, cohort_relative=True, **_options())
    _sam(path, [("1", 20)], [_read(1)])
    with pytest.raises(ValueError, match="@SQ length mismatch"):
        extract_from_bam_dir(cells, vcf, cohort_relative=True, **_options())
    _sam(path, [("1", 21)], [_read(1)])
    with pytest.raises(ValueError, match="Requested autosome chr2"):
        extract_from_bam_dir(cells, vcf, chroms=["chr2"], cohort_relative=True, **_options())
    normal = _sam(tmp_path / "normal.sam", [("chr1", 20)], [_read(1, chrom="chr1")])
    with pytest.raises(ValueError, match="normal.sam: @SQ length mismatch"):
        extract_from_bam_dir(cells, vcf, normal_bam=normal, **_options())
    for options in ({}, {"cohort_relative": True, "normal_bam": normal}):
        with pytest.raises(ValueError, match="exactly one"):
            extract_from_bam_dir(cells, vcf, **options, **_options())
    _sam(cells / "cell.sam.gz", [("1", 21)], [_read(1)])
    with pytest.raises(ValueError, match="duplicate cell IDs"):
        extract_from_bam_dir(cells, vcf, cohort_relative=True, **_options())
    (cells / "cell.sam.gz").rename(cells / "different.sam.gz")
    with pytest.raises(ValueError, match="mixed formats"):
        extract_from_bam_dir(cells, vcf, cohort_relative=True, **_options())


def test_samtools_stream_must_exit_successfully(tmp_path):
    script = tmp_path / "samtools.py"
    script.write_text(
        "import sys\n"
        "if '-H' in sys.argv:\n"
        "    print('@SQ\\tSN:1\\tLN:21')\n"
        f"else:\n    print({_read(1)!r})\n    sys.exit(7)\n",
        encoding="utf-8",
    )
    backend = SamtoolsBackend()
    backend.command = [sys.executable, str(script)]
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(1)])
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("cell\tcell.bam\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="samtools view failed.*exit 7"):
        extract_from_bam_manifest(manifest, vcf, backend=backend, cohort_relative=True, **_options())


def test_reference_modes_preserve_gain_contrast(tmp_path):
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(1), _snp(11)])
    cells = ["diploid", *[f"tumor{i}" for i in range(9)]]
    path = _sam(tmp_path / "cells.sam", [("1", 20)], [
        _read(pos, "AG"[i % 2], tags=(f"CB:Z:{cell}",))
        for pos in (1, 11) for cell in cells for i in range(100 if pos == 1 or cell == "diploid" else 200)
    ])
    normal = _sam(tmp_path / "normal.sam", [("chr1", 20)], [
        _read(pos, chrom="chr1") for pos in (1, 11) for _ in range(100)
    ])
    designated = tmp_path / "normal_cells.txt"
    designated.write_text("diploid\n", encoding="utf-8")
    for reference, contrast in [({"normal_bam": normal}, [2 / 3, 4 / 3]),
                                ({"normal_cells": designated}, [2 / 3, 4 / 3]),
                                ({"cohort_relative": True}, [0.963, 1.037])]:
        data = extract_from_barcoded_bam(path, vcf, cell_barcodes=cells, **reference, **_options(20))
        np.testing.assert_array_equal(data.raw_counts[:, 1], [100, 200])
        np.testing.assert_allclose(data.rdr[:, 1], contrast, atol=0.001)


def test_rdr_normalizes_only_positive_reference_bins():
    compute = CNASeekPipeline.compute_rdr_from_counts
    np.testing.assert_array_equal(compute([[10], [100]], [0, 100]), [[0], [1]])
    np.testing.assert_array_equal(compute([[10, 0], [0, 100]], [100, 100]), [[2, 0], [0, 2]])
    np.testing.assert_array_equal(compute([[10], [0]], [0, 100]), [[0], [0]])
    with pytest.raises(ValueError, match="normal_ref_counts must have at least one positive bin"):
        compute([[10]], [0])


def test_matrix_save_overwrite_and_rename_rollback(tmp_path, monkeypatch):
    path = _sam(tmp_path / "cells.sam", [("1", 21)], [_read(1, tags=("CB:Z:cell",))])
    vcf = _vcf(tmp_path / "phased.vcf", [_snp(1)])
    data = extract_from_barcoded_bam(path, vcf, min_cell_reads=1, cohort_relative=True, **_options())
    out = tmp_path / "matrices"
    with pytest.raises(ValueError, match="block_regions are required"):
        save_matrix_dir(replace(data, block_regions=None), out)
    with pytest.raises(ValueError, match="block_regions length"):
        save_matrix_dir(replace(data, block_regions=data.block_regions[1:]), out)
    save_matrix_dir(data, out)
    for name in ("rdr", "allele_A", "allele_B", "raw_counts", "normal_ref"):
        (out / f"{name}.csv").write_text("stale", encoding="utf-8")
    (out / "notes.txt").write_text("preserve", encoding="utf-8")
    reduced = replace(data, raw_counts=None, normal_ref_counts=None, reference_mode=None)
    with pytest.raises(FileExistsError):
        save_matrix_dir(reduced, out)
    before = {entry.name: entry.read_bytes() for entry in out.iterdir()}
    original_rename = Path.rename

    def fail_publish(path, target):
        if path.name.startswith(".matrices.stage-"):
            raise OSError("simulated rename failure")
        return original_rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_publish)
        with pytest.raises(OSError, match="simulated rename failure"):
            save_matrix_dir(reduced, out, overwrite=True)
    assert {entry.name: entry.read_bytes() for entry in out.iterdir()} == before
    assert not list(tmp_path.glob(".matrices.*"))

    save_matrix_dir(reduced, out, overwrite=True)
    assert {entry.name for entry in out.iterdir()} == {"rdr.tsv", "allele_A.tsv", "allele_B.tsv", "notes.txt"}
    loaded = load_matrix_dir(out)
    assert loaded.raw_counts is None and loaded.normal_ref_counts is None
    assert (out / "notes.txt").read_text(encoding="utf-8") == "preserve"
    fallback = replace(reduced, block_A=data.rdr, block_B=data.rdr, block_to_bin=np.arange(len(data.regions)),
                       block_regions=None)
    save_matrix_dir(fallback, out, overwrite=True)
    assert load_matrix_dir(out).block_regions == data.regions
