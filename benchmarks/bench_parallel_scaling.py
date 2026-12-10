"""Measure CNASeek process scaling on synthetic, matrix, or per-cell alignment inputs."""

import argparse
import csv
from pathlib import Path
import time
import tracemalloc
from unittest.mock import patch

import numpy as np

from cnaseek import CNASeekInput, CNASeekPipeline, get_preset_config
from cnaseek import cn_caller, pipeline
from cnaseek._parallel import available_cpus
from cnaseek.binning import generate_reference_bins
from cnaseek.cli import _positive_int
from cnaseek.io.bam_io import extract_from_bam_manifest
from cnaseek.io.matrix_io import load_matrix_dir


def synthetic_input(chroms, n_cells, bin_size, genome):
    rng = np.random.default_rng(6)
    bins = generate_reference_bins(bin_size, genome, chroms)
    clone = np.arange(n_cells) % 3
    hap1 = np.ones((len(bins), n_cells), dtype=np.int8)
    hap2 = np.ones_like(hap1)
    for indices in bins.groupby("chrom", sort=False).indices.values():
        n = len(indices)
        blocks = indices[n // 5: n // 2]
        hap1[np.ix_(blocks, clone == 1)] = 2
        hap2[np.ix_(blocks, clone == 2)] = 2
        for cell in np.flatnonzero(clone != 0):
            start = rng.integers(n // 2, n)
            hap1[indices[start:start + 8], cell] = 0

    raw = rng.poisson(45 * (hap1 + hap2))
    reference = np.full(len(bins), 90.0)
    return CNASeekInput(
        regions=bins["region"].tolist(), cell_names=[f"cell_{i}" for i in range(n_cells)],
        rdr=CNASeekPipeline.compute_rdr_from_counts(raw, reference),
        block_A=rng.poisson(16 * hap1 + 0.08 * hap2), block_B=rng.poisson(16 * hap2 + 0.08 * hap1),
        block_to_bin=np.arange(len(bins)), raw_counts=raw, normal_ref_counts=reference,
    )


def measure(cfg, load_input, input_stage):
    measurements = {}
    total_peak = 0

    def timed(stage, function):
        def run(*args, **kwargs):
            nonlocal total_peak
            total_peak = max(total_peak, tracemalloc.get_traced_memory()[1])
            tracemalloc.reset_peak()
            start = time.perf_counter()
            value = function(*args, **kwargs)
            measurements[stage] = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
            return value
        return run

    tracemalloc.start()
    try:
        start = time.perf_counter()
        data = timed(input_stage, load_input)() if input_stage else load_input()
        with (
            patch.object(pipeline, "segment_genome_m2", timed("M2 segmentation", pipeline.segment_genome_m2)),
            patch.object(cn_caller, "scan_cells_private_cnas",
                         timed("M2b private scan", cn_caller.scan_cells_private_cnas)),
        ):
            result = CNASeekPipeline(config=cfg).run(data)
        peak = max(total_peak, tracemalloc.get_traced_memory()[1])
        measurements["end-to-end"] = time.perf_counter() - start, peak
    finally:
        tracemalloc.stop()

    return [
        dict(n_jobs=cfg.n_jobs, available_cpus=available_cpus(), n_cells=len(data.cell_names), n_bins=len(data.regions),
             n_chroms=result.bin_df["chrom"].nunique(), stage=stage, wall_sec=round(seconds, 6),
             peak_parent_traced_mb=round(peak_bytes / 1024**2, 3))
        for stage, (seconds, peak_bytes) in measurements.items()
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--matrix-dir", type=Path, help="Use saved CNASeek matrices, including HCDSIM inputs")
    inputs.add_argument("--bam-manifest", type=Path, help="Also benchmark HCDSIM per-cell alignment extraction")
    parser.add_argument("--phased-vcf", type=Path)
    parser.add_argument("--normal-cells", type=Path, help="Diploid reference IDs for per-cell alignments")
    parser.add_argument("--ref-fasta", type=Path)
    parser.add_argument("--chroms", help="Comma-separated autosomes for synthetic or alignment input")
    parser.add_argument("--n-cells", type=_positive_int, default=120, help="Synthetic cell count (default 120)")
    parser.add_argument("--threads-list", default="1,2,4,8")
    parser.add_argument("--genome", choices=("hg19", "hg38"), default="hg38")
    parser.add_argument("--bin-size", type=_positive_int, default=100_000)
    parser.add_argument("--block-size", type=_positive_int, default=50_000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        threads = [_positive_int(value) for value in args.threads_list.split(",")]
    except (ValueError, argparse.ArgumentTypeError):
        parser.error("--threads-list requires comma-separated positive integers")
    if args.bam_manifest and (args.phased_vcf is None or args.normal_cells is None):
        parser.error("--bam-manifest requires --phased-vcf and --normal-cells")
    if args.matrix_dir and args.chroms:
        parser.error("provide already subsetted matrices to benchmark a chromosome subset")

    rows = []
    if args.bam_manifest:
        input_stage = "BAM extraction"
    elif args.matrix_dir:
        input_stage = "matrix load"
    else:
        input_stage = None
        chroms = [chrom.strip() for chrom in (args.chroms or "chr21,chr22,chr20").split(",")]
        data = synthetic_input(chroms, args.n_cells, args.bin_size, args.genome)

    for n_jobs in threads:
        def load_input():
            if args.bam_manifest:
                return extract_from_bam_manifest(
                    args.bam_manifest, args.phased_vcf, normal_cells=args.normal_cells, ref_fasta=args.ref_fasta,
                    chroms=args.chroms, genome=args.genome, bin_size=args.bin_size, block_size=args.block_size,
                    n_jobs=n_jobs,
                )
            if args.matrix_dir:
                return load_matrix_dir(args.matrix_dir, genome=args.genome)
            return data

        cfg = get_preset_config("Full_v2", n_jobs=n_jobs, bin_size=args.bin_size, genome=args.genome)
        rows.extend(measure(cfg, load_input, input_stage))

    args.outdir.mkdir(parents=True, exist_ok=True)
    path = args.outdir / "parallel_scaling.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
