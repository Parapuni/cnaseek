"""Command-line entry point for CNASeek."""

import argparse
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from . import CNASeekInput, CNASeekPipeline, PRESET_NAMES, __version__, get_preset_config
from .evaluator import evaluate_result_against_gt
from .io.hcbench_export import export_result_for_hcbench
from .io.matrix_io import load_matrix_dir, save_matrix_dir

_ALIGNMENT_DEFAULTS = {"block_size": 50_000, "min_mapq": 20, "min_baseq": 15}
_BARCODE_DEFAULTS = {"barcode_tag": "CB", "cell_barcodes": None, "min_cell_reads": 10_000}


def _info(_args: argparse.Namespace) -> None:
    print(f"cnaseek {__version__}")
    print(f"Python {sys.version.split()[0]}")
    for package in ("numpy", "scipy", "pandas", "scikit-learn"):
        print(f"{package} {version(package)}")
    for package in ("matplotlib", "pysam", "hcdsim", "hcbench"):
        available = find_spec(package) is not None
        print(f"{package}: {'available' if available else 'unavailable'}")


def _demo_data() -> tuple[CNASeekInput, dict]:
    rng = np.random.default_rng(6)
    bin_size = 100_000
    bins_per_chrom = 80
    regions = [
        f"{chrom}:{i * bin_size + 1}-{(i + 1) * bin_size}"
        for chrom in ("chr21", "chr22")
        for i in range(bins_per_chrom)
    ]
    clone_sizes = {"normal": 8, "clone1": 12, "clone2": 12}
    clones = np.repeat(list(clone_sizes), list(clone_sizes.values()))
    cells = [f"{clone}_cell{i+1}" for clone, count in clone_sizes.items() for i in range(count)]
    hap1 = np.ones((len(regions), len(cells)), dtype=int)
    hap2 = hap1.copy()
    clone_changes = []
    events = (
        ("chr21", 10, 28, "clone1", (1, 0)),  # CNL_LOH
        ("chr22", 8, 26, "clone2", (2, 0)),   # CNN_LOH
        ("chr22", 42, 72, "clone1", (2, 1)),  # 50:50 mirrored among the tumor cells
        ("chr22", 42, 72, "clone2", (1, 2)),
    )
    for chrom, start, stop, clone, (a, b) in events:
        offset = bins_per_chrom if chrom == "chr22" else 0
        rows = slice(offset + start, offset + stop)
        hap1[rows, clones == clone], hap2[rows, clones == clone] = a, b
        for haplotype, copies in (("maternal", a), ("paternal", b)):
            if copies != 1:
                clone_changes.append({
                    "Parent": "normal", "Child": clone, "Haplotype": haplotype,
                    "Segment": f"{chrom}:{start * bin_size + 1}-{stop * bin_size}",
                    "Change": f"1->{copies}", "Length": (stop - start) * bin_size,
                })

    raw = rng.poisson(120 * (hap1 + hap2))
    ref = np.full(len(regions), 240 * clone_sizes["normal"], dtype=float)
    data = CNASeekInput(
        regions=regions, cell_names=cells,
        rdr=CNASeekPipeline.compute_rdr_from_counts(raw, ref),
        block_A=rng.poisson(35 * (0.995 * hap1 + 0.005 * hap2)),
        block_B=rng.poisson(35 * (0.995 * hap2 + 0.005 * hap1)),
        block_to_bin=np.arange(len(regions)), raw_counts=raw, normal_ref_counts=ref,
    )

    def truth_matrix(values: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(values, columns=cells)
        frame.insert(0, "region", regions)
        return frame

    combined = np.char.add(np.char.add(hap1.astype(str), "|"), hap2.astype(str))
    gt = {
        "haplotype_1": truth_matrix(hap1),
        "haplotype_2": truth_matrix(hap2),
        "haplotype_combined": truth_matrix(combined),
        "clusters": pd.DataFrame({"cell_id": cells, "clone_id": clones}),
        "clone_changes": pd.DataFrame(clone_changes),
        "mirrored_subclonal_cnas": pd.DataFrame([{
            "Chromosome": "chr22", "Start": 42 * bin_size + 1, "End": 72 * bin_size,
            "Clone1": "clone1", "Clone2": "clone2", "Clone1_CNA": "2|1", "Clone2_CNA": "1|2",
        }]),
    }
    return data, gt


def _demo(args: argparse.Namespace) -> None:
    data, truth = _demo_data()
    config = get_preset_config(args.preset, n_jobs=args.threads)
    result = CNASeekPipeline(config=config).run(data)
    summary, _ = evaluate_result_against_gt(result, truth, preset_name=args.preset)
    export_result_for_hcbench(
        result, args.outdir, truth["haplotype_1"], truth["haplotype_2"], overwrite=args.overwrite
    )
    keys = ("Preset", "hcCNA_ACC", "Clone_ARI", "True_K", "Pred_K", "Mirrored_F1", "Macro_11Class_F1")
    print(json.dumps({key: summary[key] for key in keys}, allow_nan=False))


def _call(args: argparse.Namespace) -> None:
    reference_mode = None
    if args.matrix_dir is not None:
        data = load_matrix_dir(args.matrix_dir, genome=args.genome)
    else:
        from .io.bam_io import extract_from_bam_dir, extract_from_bam_manifest, extract_from_barcoded_bam

        options = {name: getattr(args, name) for name in (
            "genome", "bin_size", "block_size", "chroms", "vcf_sample", "ref_fasta",
            "min_mapq", "min_baseq", "normal_bam", "normal_cells", "cohort_relative",
        )}
        if args.bam_dir is not None:
            data = extract_from_bam_dir(args.bam_dir, args.phased_vcf, n_jobs=args.threads, **options)
        elif args.bam_manifest is not None:
            data = extract_from_bam_manifest(args.bam_manifest, args.phased_vcf, n_jobs=args.threads, **options)
        else:
            options.update({name: getattr(args, name) for name in _BARCODE_DEFAULTS})
            data = extract_from_barcoded_bam(args.barcoded_bam, args.phased_vcf, **options)
        if args.normal_bam is not None:
            reference_mode = "matched_normal"
        elif args.normal_cells is not None:
            reference_mode = "normal_cells"
        else:
            reference_mode = "cohort_relative"
        if args.save_matrices is not None:
            save_matrix_dir(data, args.save_matrices, overwrite=args.overwrite)

    config = get_preset_config(args.preset, genome=args.genome, bin_size=args.bin_size, n_jobs=args.threads)
    result = CNASeekPipeline(config=config).run(data)
    export_result_for_hcbench(
        result, args.outdir, overwrite=args.overwrite, reference_mode=reference_mode,
    )
    print(f"Saved CNASeek {args.preset} predictions to {args.outdir}")


def _positive_int(value: str) -> int:
    size = int(value)
    if size <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return size


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def _preflight_call(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    reference_given = args.normal_bam is not None or args.normal_cells is not None or args.cohort_relative
    barcode_given = any(getattr(args, name) is not None for name in _BARCODE_DEFAULTS)
    if args.matrix_dir is not None:
        alignment_only = ("phased_vcf", "vcf_sample", "chroms", "ref_fasta", "save_matrices", *_ALIGNMENT_DEFAULTS)
        if reference_given or barcode_given or any(getattr(args, name) is not None for name in alignment_only):
            parser.error("alignment, reference, and barcode options are incompatible with --matrix-dir")
        return

    if barcode_given and args.barcoded_bam is None:
        parser.error("--barcode-tag, --cell-barcodes, and --min-cell-reads require --barcoded-bam")
    if args.phased_vcf is None:
        parser.error("alignment inputs require --phased-vcf")
    if not reference_given:
        parser.error("alignment inputs require one of --normal-bam, --normal-cells, or --cohort-relative")
    for name, default in {**_ALIGNMENT_DEFAULTS, **_BARCODE_DEFAULTS}.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.bin_size % args.block_size:
        parser.error("--bin-size must be divisible by --block-size")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Haplotype- and clone-specific CNA calling")
    subcommands = parser.add_subparsers(dest="command", required=True)
    info = subcommands.add_parser("info", help="Show versions and optional component availability")
    info.set_defaults(run=_info)
    demo = subcommands.add_parser("demo", help="Run a deterministic synthetic demo")
    demo.set_defaults(run=_demo)
    call = subcommands.add_parser("call", help="Call CNAs from count matrices or alignments")
    call.set_defaults(run=_call)
    for command in (demo, call):
        command.add_argument("--outdir", type=Path, required=True)
        command.add_argument("--preset", choices=PRESET_NAMES, default="Full_v2")
        command.add_argument("--threads", type=_positive_int, default=1,
                             help="Maximum processes for supported stages (default 1)")
        command.add_argument("--overwrite", action="store_true", help="Replace existing output files")

    inputs = call.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--matrix-dir", type=Path, help="Directory of TSV or CSV input matrices")
    inputs.add_argument("--bam-dir", type=Path, help="Directory with one BAM or SAM per cell")
    inputs.add_argument("--bam-manifest", type=Path, help="Two-column TSV of cell IDs and alignment paths")
    inputs.add_argument("--barcoded-bam", type=Path, help="BAM, CRAM, or SAM with cell barcode tags")
    call.add_argument("--genome", choices=("hg19", "hg38"), default="hg38")
    call.add_argument("--bin-size", type=_positive_int, default=100_000, help="Bin size in bp")

    alignment = call.add_argument_group("alignment options")
    alignment.add_argument("--phased-vcf", type=Path, help="Phased germline VCF or VCF.gz")
    alignment.add_argument("--vcf-sample", help="Sample name or zero-based index")
    alignment.add_argument("--block-size", type=_positive_int, help="Allele tile size in bp (default 50000)")
    alignment.add_argument("--chroms", help="Comma-separated autosomes (default all present)")
    alignment.add_argument("--ref-fasta", type=Path, help="Reference FASTA for CRAM decoding")
    alignment.add_argument("--min-mapq", type=_nonnegative_int, help="Minimum mapping quality (default 20)")
    alignment.add_argument("--min-baseq", type=_nonnegative_int, help="Minimum base quality (default 15)")
    alignment.add_argument("--save-matrices", type=Path, metavar="DIR", help="Save extracted matrix TSVs")

    reference = call.add_mutually_exclusive_group()
    reference.add_argument("--normal-bam", type=Path, help="Matched bulk normal alignment")
    reference.add_argument("--normal-cells", type=Path, help="File of known diploid cell IDs, one per line")
    reference.add_argument("--cohort-relative", action="store_true", help="Use a cohort-relative depth reference")

    barcodes = call.add_argument_group("barcoded alignment options")
    barcodes.add_argument("--barcode-tag", help="SAM string tag containing the barcode (default CB)")
    barcodes.add_argument("--cell-barcodes", type=Path, help="Whitelist of full barcode strings, one per line")
    barcodes.add_argument("--min-cell-reads", type=_nonnegative_int, help="Discovery threshold (default 10000)")

    args = parser.parse_args(argv)
    if args.command == "call":
        _preflight_call(args, call)
    try:
        args.run(args)
    except Exception as error:
        message = " ".join(str(error).splitlines()) or type(error).__name__
        print(f"cnaseek {args.command}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
