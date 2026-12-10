import csv

import numpy as np
import pytest

from cnaseek.io.matrix_io import load_matrix_dir


def _write(indir, filename, rows):
    path = indir / filename
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter="\t" if path.suffix == ".tsv" else ",").writerows(rows)


@pytest.fixture
def matrix_dir(tmp_path):
    _write(tmp_path, "rdr.tsv", [
        ["region", "cell2", "cell1"],
        ["chr21:100001-200000", 0.8, 0.9],
        ["chr21:1-100000", 1.2, 1.1],
    ])
    _write(tmp_path, "allele_A.csv", [
        ["region", "cell1", "cell2"],
        ["chr21:100001-150000", 3, 13],
        ["chr21:1-50000", 1, 11],
        ["chr21:150001-200000", 4, 14],
        ["chr21:50001-100000", 2, 12],
    ])
    _write(tmp_path, "allele_B.tsv", [
        ["region", "cell2", "cell1"],
        ["chr21:150001-200000", 34, 24],
        ["chr21:50001-100000", 32, 22],
        ["chr21:100001-150000", 33, 23],
        ["chr21:1-50000", 31, 21],
    ])
    return tmp_path


def test_load_two_blocks_per_bin_and_align_optional_matrices(matrix_dir):
    _write(matrix_dir, "raw_counts.csv", [
        ["region", "cell1", "cell2"],
        ["chr21:100001-200000", 90, 80],
        ["chr21:1-100000", 110, 120],
    ])
    _write(matrix_dir, "normal_ref.tsv", [
        ["region", "reads_a", "reads_b"],
        ["chr21:100001-200000", 120, 80],
        ["chr22:1-100000", 99, 99],
        ["chr21:1-100000", 180, 120],
    ])
    loaded = load_matrix_dir(str(matrix_dir))
    assert loaded.regions == ["chr21:1-100000", "chr21:100001-200000"]
    assert loaded.cell_names == ["cell2", "cell1"]
    np.testing.assert_array_equal(loaded.rdr, [[1.2, 1.1], [0.8, 0.9]])
    np.testing.assert_array_equal(loaded.block_to_bin, [0, 0, 1, 1])
    np.testing.assert_array_equal(loaded.block_A, [[11, 1], [12, 2], [13, 3], [14, 4]])
    np.testing.assert_array_equal(loaded.block_B, [[31, 21], [32, 22], [33, 23], [34, 24]])
    np.testing.assert_array_equal(loaded.raw_counts, [[120, 110], [80, 90]])
    np.testing.assert_array_equal(loaded.normal_ref_counts, [300, 200])


@pytest.mark.parametrize(
    ("filename", "old", "new", "message"),
    [
        ("rdr.tsv", "chr21:100001-200000", "chr21:1-100000", "duplicate region"),
        ("rdr.tsv", "chr21:100001-200000", "chr21:90001-200000", "Overlapping RDR"),
        ("rdr.tsv", "chr21:1-100000", "chr21:0-100000", "1-based inclusive"),
        ("rdr.tsv", "\tcell2\tcell1", "\tcell2\tcell2", "duplicate cell"),
        ("allele_A.csv", ",cell1,cell2", ",cell1,cell3", "allele_A cells: mismatched"),
        ("allele_B.tsv", "chr21:1-50000", "chr22:1-50000", "allele_B block regions: mismatched"),
        ("rdr.tsv", "\t0.8\t", "\tNaN\t", "finite nonnegative"),
        ("rdr.tsv", "\t0.8\t", "\tinf\t", "finite nonnegative"),
        ("rdr.tsv", "\t0.8\t", "\t-0.8\t", "finite nonnegative"),
        ("rdr.tsv", "\t0.8\t", "\t\t", "finite nonnegative"),
        ("rdr.tsv", "\t0.8\t0.9", "\t0.8\t0.9\t2", "more fields"),
    ],
)
def test_malformed_matrices(matrix_dir, filename, old, new, message):
    path = matrix_dir / filename
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_matrix_dir(matrix_dir)


@pytest.mark.parametrize("region", ["chr22:1-50000", "chr21:99001-110000", "chr21:210001-260000"])
def test_reject_unmapped_or_straddling_blocks(matrix_dir, region):
    for filename in ("allele_A.csv", "allele_B.tsv"):
        path = matrix_dir / filename
        path.write_text(
            path.read_text(encoding="utf-8").replace("chr21:1-50000", region),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="unmapped or straddles"):
        load_matrix_dir(matrix_dir)


def test_missing_and_empty_required_tables(matrix_dir):
    target = matrix_dir / "allele_A.csv"
    target.unlink()
    with pytest.raises(FileNotFoundError, match="Missing allele_A"):
        load_matrix_dir(matrix_dir)
    target.write_text("region,cell2,cell1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty table"):
        load_matrix_dir(matrix_dir)


@pytest.mark.parametrize(
    ("filename", "rows", "message"),
    [
        ("raw_counts.csv", [["region", "cell1", "cell3"], ["chr21:1-100000", 1, 2]], "raw_counts cells"),
        ("raw_counts.csv", [["region", "cell1", "cell2"], ["chr21:1-100000", 1, 2]], "raw_counts regions"),
        ("normal_ref.csv", [["region", "reads"], ["chr21:1-100000", 1]], "normal_ref does not cover"),
    ],
)
def test_optional_matrix_axes_are_validated(matrix_dir, filename, rows, message):
    _write(matrix_dir, filename, rows)
    with pytest.raises(ValueError, match=message):
        load_matrix_dir(matrix_dir)
