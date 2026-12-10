"""Load aligned bin-level and sub-bin allele count matrices."""

from bisect import bisect_right
import csv
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..binning import chrom_sort_key
from ..pipeline import CNASeekInput

_REGION = re.compile(r"(chr[^\s:]+):([0-9]+)-([0-9]+)")


def _read_matrix(indir: Path, name: str, *, required: bool = True) -> pd.DataFrame | None:
    paths = [indir / f"{name}{suffix}" for suffix in (".tsv", ".csv")]
    found = [path for path in paths if path.exists()]
    if len(found) > 1:
        raise ValueError(f"Found both {name}.tsv and {name}.csv in {indir}")
    if not found:
        if required:
            raise FileNotFoundError(f"Missing {name}.tsv or {name}.csv in {indir}")
        return None

    path = found[0]
    delimiter = "\t" if path.suffix == ".tsv" else ","
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, delimiter=delimiter, strict=True), [])
    except csv.Error as error:
        raise ValueError(f"{path.name}: malformed header ({error})") from error
    if len(header) < 2:
        raise ValueError(f"{path.name}: empty table or missing value columns")
    cells = header[1:]
    if any(not cell.strip() for cell in cells):
        raise ValueError(f"{path.name}: empty cell ID")
    if len(set(cells)) != len(cells):
        raise ValueError(f"{path.name}: duplicate cell IDs")
    if "region" in cells and name != "normal_ref":
        raise ValueError(f"{path.name}: 'region' is reserved for the region column")

    try:
        # Read with positional names so pandas cannot mangle the original cell IDs.
        table = pd.read_csv(
            path, sep=delimiter, header=0, names=list(range(len(header))),
            dtype={0: str}, keep_default_na=False, skip_blank_lines=False,
        )
        if not isinstance(table.index, pd.RangeIndex):
            raise ValueError("data rows have more fields than the header")
        if table.empty:
            raise ValueError("empty table")
        regions = []
        for region in table[0]:
            match = _REGION.fullmatch(region) if isinstance(region, str) else None
            if match is None:
                raise ValueError(f"invalid region {region!r}, expected chr:start-end")
            chrom, start, end = match.group(1), int(match.group(2)), int(match.group(3))
            if start < 1 or end < start:
                raise ValueError(f"invalid 1-based inclusive region {region!r}")
            regions.append((chrom, start, end))
        if len(set(regions)) != len(regions):
            raise ValueError("duplicate region IDs")
        try:
            values = table.iloc[:, 1:].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("values must be finite nonnegative numbers") from error
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("values must be finite nonnegative numbers")
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error

    return pd.DataFrame(values, index=pd.MultiIndex.from_tuples(regions), columns=cells)


def _require_same_ids(expected, actual, label: str) -> None:
    expected, actual = set(expected), set(actual)
    if expected != actual:
        missing = sorted(expected - actual)[:3]
        extra = sorted(actual - expected)[:3]
        raise ValueError(f"{label}: mismatched IDs (missing: {missing}, extra: {extra})")


def _genomic_key(region: tuple[str, int, int]) -> tuple:
    chrom, start, end = region
    return chrom_sort_key(chrom), chrom, start, end


def _map_blocks(bins: list[tuple], blocks: list[tuple]) -> np.ndarray:
    by_chrom = {}
    for index, (chrom, start, end) in enumerate(bins):
        starts, ends, indices = by_chrom.setdefault(chrom, ([], [], []))
        if ends and start <= ends[-1]:
            raise ValueError(f"Overlapping RDR bins on {chrom} at {start}; containment must be unique")
        starts.append(start)
        ends.append(end)
        indices.append(index)

    mapping = np.empty(len(blocks), dtype=int)
    for index, (chrom, start, end) in enumerate(blocks):
        starts, ends, indices = by_chrom.get(chrom, ([], [], []))
        parent = bisect_right(starts, start) - 1
        if parent < 0 or end > ends[parent]:
            raise ValueError(
                f"Allele block {chrom}:{start}-{end} is unmapped or straddles RDR bins"
            )
        mapping[index] = indices[parent]
    return mapping


def load_matrix_dir(indir: Path | str, genome: str = "hg38") -> CNASeekInput:
    """Load matrices in genomic order, keeping the RDR header's cell order."""
    if genome.lower() not in {"hg19", "hg38"}:
        raise ValueError(f"Unknown genome {genome!r}. Choose hg19 or hg38.")
    indir = Path(indir)
    rdr = _read_matrix(indir, "rdr")
    allele_a = _read_matrix(indir, "allele_A")
    allele_b = _read_matrix(indir, "allele_B")
    raw = _read_matrix(indir, "raw_counts", required=False)
    ref = _read_matrix(indir, "normal_ref", required=False)

    cells = rdr.columns.tolist()
    bins = sorted(rdr.index, key=_genomic_key)
    blocks = sorted(allele_a.index, key=_genomic_key)
    _require_same_ids(allele_a.index, allele_b.index, "allele_B block regions")
    for name, table in (("allele_A", allele_a), ("allele_B", allele_b), ("raw_counts", raw)):
        if table is not None:
            _require_same_ids(cells, table.columns, f"{name} cells")
    if raw is not None:
        _require_same_ids(bins, raw.index, "raw_counts regions")
    normal_ref = None
    if ref is not None:
        missing = sorted(set(bins) - set(ref.index))
        if missing:
            raise ValueError(f"normal_ref does not cover RDR regions: {missing[:3]}")
        with np.errstate(over="ignore"):
            normal_ref = ref.loc[bins].to_numpy(dtype=float).sum(axis=1)
        if not np.isfinite(normal_ref).all():
            raise ValueError("normal_ref summed counts must be finite")

    return CNASeekInput(
        regions=[f"{chrom}:{start}-{end}" for chrom, start, end in bins],
        cell_names=cells,
        rdr=rdr.loc[bins, cells].to_numpy(dtype=float, copy=True),
        block_A=allele_a.loc[blocks, cells].to_numpy(dtype=float, copy=True),
        block_B=allele_b.loc[blocks, cells].to_numpy(dtype=float, copy=True),
        block_to_bin=_map_blocks(bins, blocks),
        raw_counts=raw.loc[bins, cells].to_numpy(dtype=float, copy=True) if raw is not None else None,
        normal_ref_counts=normal_ref,
    )
