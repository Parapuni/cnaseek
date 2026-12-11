"""Load and save aligned bin-level and sub-bin allele count matrices."""

from bisect import bisect_right
import csv
import json
from pathlib import Path
import re
from typing import Dict

import numpy as np
import pandas as pd

from ..binning import chrom_sort_key
from ..pipeline import CNASeekInput
from .hcbench_export import _stage_output_dir

_REGION = re.compile(r"(chr[^\s:]+):([0-9]+)-([0-9]+)")
_MATRIX_NAMES = ("rdr", "allele_A", "allele_B", "raw_counts", "normal_ref")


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

    metadata_path = indir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must contain an object")
    known_normals = metadata.get("known_normal_cells")
    if known_normals is not None and (
        not isinstance(known_normals, list)
        or any(not isinstance(cell, str) or cell not in cells for cell in known_normals)
    ):
        raise ValueError("metadata.json known_normal_cells must list IDs from the RDR matrix")
    reference_mode = metadata.get("reference_mode")
    if reference_mode is not None and not isinstance(reference_mode, str):
        raise ValueError("metadata.json reference_mode must be a string")
    block_regions = [f"{chrom}:{start}-{end}" for chrom, start, end in blocks]
    phase_sets = metadata.get("block_phase_sets")
    if phase_sets is not None and (
        not isinstance(phase_sets, dict)
        or phase_sets.keys() - set(block_regions)
        or any(not isinstance(value, str) for value in phase_sets.values())
    ):
        raise ValueError("metadata.json block_phase_sets must map allele block regions to phase set IDs")

    return CNASeekInput(
        regions=[f"{chrom}:{start}-{end}" for chrom, start, end in bins],
        cell_names=cells,
        rdr=rdr.loc[bins, cells].to_numpy(dtype=float, copy=True),
        block_A=allele_a.loc[blocks, cells].to_numpy(dtype=float, copy=True),
        block_B=allele_b.loc[blocks, cells].to_numpy(dtype=float, copy=True),
        block_to_bin=_map_blocks(bins, blocks),
        raw_counts=raw.loc[bins, cells].to_numpy(dtype=float, copy=True) if raw is not None else None,
        normal_ref_counts=normal_ref,
        block_regions=block_regions,
        known_normal_cells=known_normals,
        reference_mode=reference_mode,
        block_phase_sets=[phase_sets.get(region) for region in block_regions] if phase_sets is not None else None,
    )


def save_matrix_dir(
    data: CNASeekInput, outdir: Path | str, overwrite: bool = False,
) -> Dict[str, str]:
    """Write matrix TSVs together, removing stale matrix variants on overwrite."""
    blocks = data.block_regions
    if blocks is None:
        if len(data.block_to_bin) != len(data.regions) or not np.array_equal(
            data.block_to_bin, np.arange(len(data.regions))
        ):
            raise ValueError("block_regions are required for sub-bin allele matrices")
        blocks = data.regions
    if len(blocks) != data.block_A.shape[0]:
        raise ValueError("block_regions length must match the number of allele blocks")

    tables = {
        "rdr": (data.rdr, data.regions, data.cell_names),
        "allele_A": (data.block_A, blocks, data.cell_names),
        "allele_B": (data.block_B, blocks, data.cell_names),
    }
    if data.raw_counts is not None:
        tables["raw_counts"] = (data.raw_counts, data.regions, data.cell_names)
    if data.normal_ref_counts is not None:
        tables["normal_ref"] = (data.normal_ref_counts, data.regions, ["reads"])

    destination = Path(outdir)
    filenames = {f"{name}{suffix}" for name in _MATRIX_NAMES for suffix in (".tsv", ".csv")}
    filenames.add("metadata.json")
    metadata = {key: value for key, value in (
        ("known_normal_cells", data.known_normal_cells), ("reference_mode", data.reference_mode)
    ) if value is not None}
    if data.block_phase_sets is not None:
        if len(data.block_phase_sets) != len(blocks):
            raise ValueError("block_phase_sets length must match the number of allele blocks")
        metadata["block_phase_sets"] = {
            region: phase_set for region, phase_set in zip(blocks, data.block_phase_sets)
            if phase_set is not None
        }
    with _stage_output_dir(destination, filenames, overwrite) as staged:
        if metadata:
            (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name, (values, regions, columns) in tables.items():
            table = pd.DataFrame(values, index=regions, columns=columns)
            table.to_csv(staged / f"{name}.tsv", sep="\t", index_label="region")
    return {name: str(destination / f"{name}.tsv") for name in tables}
