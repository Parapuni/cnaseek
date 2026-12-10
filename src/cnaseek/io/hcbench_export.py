"""CNASeek result export and chromosome-level HCBench haplotype alignment."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from os.path import normcase
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Dict

import numpy as np
import pandas as pd

from .. import __version__
from ..pipeline import CNASeekResult

_MATRIX_KEYS = ("haplotype_combined", "haplotype_1", "haplotype_2", "minor", "major", "minor_major")
_FILENAMES = {
    **{key: f"{key}.csv" for key in _MATRIX_KEYS},
    "clusters": "clusters.csv",
    "clone_segments": "clone_segments_11class.csv",
    "mirrored_pred": "mirrored_subclonal_cnas_pred.csv",
    "run_metadata": "run_metadata.json",
}
_CLONE_SEGMENT_COLUMNS = (
    "clone", "Chrom", "Start", "End", "Segment", "n_bins", "value", "size", "base_type",
    "raw_type", "filtered_type", "snp_reads", "phase_conf", "confidence", "qc_flag",
)
_MIRRORED_COLUMNS = (
    "Chromosome", "Start", "End", "region", "Segment", "size", "Clone1", "Clone2",
    "Clone1_CNA", "Clone2_CNA", "n_bins", "clone1_snp_reads", "clone2_snp_reads",
    "log_bf", "phase_conf", "confidence", "qc_flag", "passed_filter",
)


def align_chromosome_haplotypes_to_gt(
    pred_dfs: Dict[str, pd.DataFrame],
    gt_hap1_df: pd.DataFrame,
    gt_hap2_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Exact implementation of HCBench Method S5 chromosome-level global haplotype alignment:
    Because parental labels (maternal vs paternal) have a single global Z2 symmetry per chromosome
    when no parental trio is sequenced, for each chromosome we pick the single shared global
    orientation (keep vs swap hap1 <-> hap2 across ALL cells simultaneously!) that minimizes L1 error.
    Crucially, swapping is applied identically across ALL cells on that chromosome, so mirrored
    subclones and local bin-to-bin switch errors are NEVER artificially fixed!
    """
    h1_df = pred_dfs["haplotype_1"].copy()
    h2_df = pred_dfs["haplotype_2"].copy()
    cells = [c for c in h1_df.columns if c != "region"]
    chroms = h1_df["region"].str.split(":", n=1).str[0].to_numpy()

    g1 = gt_hap1_df[cells].to_numpy(dtype=float, copy=True)
    g2 = gt_hap2_df[cells].to_numpy(dtype=float, copy=True)
    p1 = h1_df[cells].to_numpy(dtype=int, copy=True)
    p2 = h2_df[cells].to_numpy(dtype=int, copy=True)

    for ch in np.unique(chroms):
        m = chroms == ch
        err_keep = np.sum(np.abs(p1[m] - g1[m]) + np.abs(p2[m] - g2[m]))
        err_swap = np.sum(np.abs(p2[m] - g1[m]) + np.abs(p1[m] - g2[m]))
        if err_swap < err_keep:
            tmp = p1[m].copy()
            p1[m] = p2[m]
            p2[m] = tmp

    regs = h1_df["region"].to_numpy()
    comb = np.char.add(np.char.add(p1.astype(str), "|"), p2.astype(str))

    def _mk(arr):
        d = pd.DataFrame(arr, columns=cells)
        d.insert(0, "region", regs)
        return d

    out = dict(pred_dfs)
    out["haplotype_1"] = _mk(p1)
    out["haplotype_2"] = _mk(p2)
    out["haplotype_combined"] = _mk(comb)
    return out


@contextmanager
def _stage_output_dir(destination: Path, filenames: set[str], overwrite: bool):
    """Publish a set of files together, preserving other destination entries."""
    if destination.name in {"", ".."}:
        raise ValueError("Use a named output directory")
    out = destination.parent.resolve() / destination.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise NotADirectoryError(f"Output path must be a directory: {destination}")

    # Serialize publishers targeting the same output directory.
    lock = out.with_name(f".{out.name}.cnaseek-export")
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"An export is already in progress or needs recovery: {lock}") from error
    previous = lock / "previous"
    try:
        for name in sorted(filenames):
            target = out / name
            if target.exists() or target.is_symlink():
                if not overwrite or target.is_dir():
                    raise FileExistsError(f"Output already exists: {target}")

        with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.stage-") as stage_dir:
            staged = Path(stage_dir)
            yield staged
            if out.exists():
                # Keep other entries intact and omit every previous export file.
                ignored = {normcase(name) for name in filenames}
                shutil.copytree(
                    out, staged, dirs_exist_ok=True, symlinks=True,
                    ignore=lambda path, names: (
                        [name for name in names if normcase(name) in ignored] if Path(path) == out else ()
                    ),
                )
                out.rename(previous)
            try:
                staged.rename(out)
            except BaseException:
                if previous.exists():
                    previous.rename(out)
                raise
        if previous.exists():
            shutil.rmtree(previous)
    finally:
        # Keep the original directory available for recovery if rollback itself failed.
        if not previous.exists():
            lock.rmdir()


def export_result_for_hcbench(
    res: CNASeekResult,
    outdir: Path | str,
    gt_hap1: pd.DataFrame | None = None,
    gt_hap2: pd.DataFrame | None = None,
    overwrite: bool = False,
    *,
    reference_mode: str | None = None,
) -> Dict[str, str]:
    """Stage the complete export and publish it with a directory rename."""
    if (gt_hap1 is None) != (gt_hap2 is None):
        raise ValueError("Ground truth requires both haplotype matrices")

    destination = Path(outdir)
    with _stage_output_dir(destination, set(_FILENAMES.values()), overwrite) as staged:
        dfs = res.to_split_dfs()
        if gt_hap1 is not None and gt_hap2 is not None:
            dfs = align_chromosome_haplotypes_to_gt(dfs, gt_hap1, gt_hap2)
        for key in _MATRIX_KEYS:
            dfs[key].to_csv(staged / _FILENAMES[key], index=False)
        res.to_clusters_df()[["cell_id", "clone_id"]].to_csv(
            staged / _FILENAMES["clusters"], index=False
        )
        for key, frame, columns in (
            ("clone_segments", res.classification.clone_segments_df, _CLONE_SEGMENT_COLUMNS),
            ("mirrored_pred", res.classification.mirrored_clones_df, _MIRRORED_COLUMNS),
        ):
            if frame.empty:
                frame = pd.DataFrame(columns=columns)
            frame.to_csv(staged / _FILENAMES[key], index=False)
        metadata = {
            "version": __version__,
            "config": asdict(res.config),
            "n_bins": len(res.bin_df),
            "n_cells": len(res.cell_names),
            "elapsed_sec": res.elapsed_sec,
            "peak_memory_mb": res.peak_memory_mb,
        }
        if reference_mode is not None:
            metadata["reference_mode"] = reference_mode
        (staged / _FILENAMES["run_metadata"]).write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    return {key: str(destination / name) for key, name in _FILENAMES.items()}
