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
from .io.matrix_io import load_matrix_dir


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
    result = CNASeekPipeline(preset=args.preset).run(data)
    summary, _ = evaluate_result_against_gt(result, truth, preset_name=args.preset)
    export_result_for_hcbench(
        result, args.outdir, truth["haplotype_1"], truth["haplotype_2"], overwrite=args.overwrite
    )
    keys = ("Preset", "hcCNA_ACC", "Clone_ARI", "True_K", "Pred_K", "Mirrored_F1", "Macro_11Class_F1")
    print(json.dumps({key: summary[key] for key in keys}, allow_nan=False))


def _call(args: argparse.Namespace) -> None:
    if args.matrix_dir is None:
        raise NotImplementedError("BAM inputs are planned for Milestone 2. Use --matrix-dir.")
    data = load_matrix_dir(args.matrix_dir, genome=args.genome)
    config = get_preset_config(args.preset, genome=args.genome, bin_size=args.bin_size)
    result = CNASeekPipeline(config=config).run(data)
    export_result_for_hcbench(result, args.outdir, overwrite=args.overwrite)
    print(f"Saved CNASeek {args.preset} predictions to {args.outdir}")


def _positive_int(value: str) -> int:
    size = int(value)
    if size <= 0:
        raise argparse.ArgumentTypeError("bin size must be positive")
    return size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Haplotype- and clone-specific CNA calling")
    subcommands = parser.add_subparsers(dest="command", required=True)
    info = subcommands.add_parser("info", help="Show versions and optional component availability")
    info.set_defaults(run=_info)
    demo = subcommands.add_parser("demo", help="Run a deterministic synthetic demo")
    demo.set_defaults(run=_demo)
    call = subcommands.add_parser("call", help="Call CNAs from count matrices")
    call.set_defaults(run=_call)
    for command in (demo, call):
        command.add_argument("--outdir", type=Path, required=True)
        command.add_argument("--preset", choices=PRESET_NAMES, default="Full_v2")
        command.add_argument("--overwrite", action="store_true", help="Replace existing output files")

    inputs = call.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--matrix-dir", type=Path, help="Directory of TSV or CSV input matrices")
    inputs.add_argument("--bam-dir", type=Path, help="Reserved for Milestone 2")
    inputs.add_argument("--barcoded-bam", type=Path, help="Reserved for Milestone 2")
    call.add_argument("--genome", choices=("hg19", "hg38"), default="hg38")
    call.add_argument("--bin-size", type=_positive_int, default=100_000, help="Bin size in bp")

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except Exception as error:
        message = " ".join(str(error).splitlines()) or type(error).__name__
        print(f"cnaseek {args.command}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
