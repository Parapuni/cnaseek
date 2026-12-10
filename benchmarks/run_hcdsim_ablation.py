"""Generate HCDSIM complex evolution datasets and run full CNASeek V0 -> Full_v2 ablations + HCBench check."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import pandas as pd

from cnaseek.config import PRESET_NAMES, get_preset_config
from cnaseek.evaluator import evaluate_result_against_gt
from cnaseek.io.hcbench_export import export_result_for_hcbench
from cnaseek.io.hcdsim_adapter import resolve_hcdsim, simulate_hcdsim_dataset
from cnaseek.pipeline import CNASeekPipeline

# 6 representative hg38 autosomes (~742 Mb = 7,424 bins at 100 kb) spanning large, medium & small chroms
PANEL_CHROMS = ["chr1", "chr8", "chr10", "chr17", "chr18", "chr22"]


def run_ablation_on_dataset(inp, gt_info, meta: dict, presets=PRESET_NAMES):
    summary_rows = []
    event_dfs = []
    results_map = {}

    for preset in presets:
        cfg = get_preset_config(preset, bin_size=int(meta["bin_size"]))
        res = CNASeekPipeline(config=cfg).run(inp)
        results_map[preset] = res
        summ, ev_df = evaluate_result_against_gt(res, gt_info, preset_name=preset)
        row = dict(meta)
        row.update(summ)
        summary_rows.append(row)

        for k, v in meta.items():
            ev_df[k] = v
        event_dfs.append(ev_df)
        print(
            f"  [{meta['suite']} | {meta['tag']} | {preset:9s}] "
            f"hcCNA_ACC={summ['hcCNA_ACC']:.4f} RMSE={summ['hcCNA_RMSE']:.3f} "
            f"Clone_ARI={summ['Clone_ARI']:.3f} (K={summ['Pred_K']}/{summ['True_K']}) "
            f"Mir_F1={summ['Mirrored_F1']} PhSw={summ['Phasing_Switch_Err']:.4f} "
            f"Macro11_F1={summ['Macro_11Class_F1']:.4f} t={summ['Runtime_s']:.1f}s",
            flush=True,
        )

    return summary_rows, pd.concat(event_dfs, ignore_index=True), results_map


def _load_gtbench(hcbench_root: Path | None):
    search_path = sys.path[:]
    try:
        if hcbench_root is not None:
            root = hcbench_root.resolve()
            if not (root / "hcbench").is_dir():
                raise ImportError(f"HCBench checkout has no hcbench package at {root}")
            sys.path.insert(0, str(root))
        from hcbench.gtbench.gtbench import GTBench

        return GTBench
    except ImportError as error:
        raise ImportError(
            f"Unable to load HCBench GTBench: {error}. Install HCBench and its dependencies, "
            "pass --hcbench-root, or use --skip-official-hcbench."
        ) from error
    finally:
        sys.path[:] = search_path


def run_official_hcbench_verification(
    gtbench, gt_dir: Path, v0_dir: Path, v2_dir: Path, out_dir: Path, bin_size: int
):
    """Invoke the official GTBench evaluator on the exported CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = gtbench(bin_size=bin_size, genome="hg38", output_dir=str(out_dir))
    tools = ["CNASeek_V0", "CNASeek_v2"]

    cna_hccna = bench.cna_values(
        tool_cna_files=[str(v0_dir / "haplotype_combined.csv"), str(v2_dir / "haplotype_combined.csv")],
        cna_profile_file=str(gt_dir / "haplotype_combined.csv"),
        tool_names=tools,
        haplotype="combined",
        outfile="hcbench_official_hccna_values.csv",
    )
    cna_accna = bench.cna_values(
        tool_cna_files=[str(v0_dir / "minor_major.csv"), str(v2_dir / "minor_major.csv")],
        cna_profile_file=str(gt_dir / "minor_major.csv"),
        tool_names=tools,
        haplotype="combined",
        outfile="hcbench_official_accna_values.csv",
    )
    clones_df = bench.global_tumor_clones(
        tool_clone_files=[str(v0_dir / "clusters.csv"), str(v2_dir / "clusters.csv")],
        tool_names=tools,
    )
    mir_df = bench.mirrored_subclonal_cnas(
        tool_cna_files=[str(v0_dir / "haplotype_combined.csv"), str(v2_dir / "haplotype_combined.csv")],
        tool_names=tools,
        changes_file=str(gt_dir / "mirrored_subclonal_cnas.csv"),
        cal_event_level=True,
        outfile="hcbench_official_mirrored.csv",
    )
    ph_gt = bench.global_cn_phasing(
        tool_hap1_cna_files=[str(v0_dir / "haplotype_1.csv"), str(v2_dir / "haplotype_1.csv")],
        tool_hap2_cna_files=[str(v0_dir / "haplotype_2.csv"), str(v2_dir / "haplotype_2.csv")],
        tool_names=tools,
        ground_truth_hap1_file=str(gt_dir / "haplotype_1.csv"),
        ground_truth_hap2_file=str(gt_dir / "haplotype_2.csv"),
        mode="GT-heterozygous",
        outprefix="hcbench_official_phasing",
    )
    return {
        "hccna_values": cna_hccna.to_dict(orient="records"),
        "accna_values": cna_accna.to_dict(orient="records"),
        "global_tumor_clones": clones_df.to_dict(orient="records"),
        "mirrored_subclonal_cnas": mir_df.to_dict(orient="records"),
        "phasing_gt_het_mean_mismatch": ph_gt.groupby("tool_name")["mismatch_ratio"].mean().to_dict(),
        "phasing_gt_het_mean_switch": ph_gt.groupby("tool_name")["switch_error_ratio"].mean().to_dict(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--hcdsim-src", help="HCDSIM checkout or src directory")
    parser.add_argument("--hcbench-root", type=Path, help="HCBench checkout directory")
    parser.add_argument("--skip-official-hcbench", action="store_true")
    args = parser.parse_args(argv)

    try:
        resolve_hcdsim(args.hcdsim_src)
        gtbench = None if args.skip_official_hcbench else _load_gtbench(args.hcbench_root)
    except ImportError as error:
        print(error, file=sys.stderr)
        return 1

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    simulate = partial(simulate_hcdsim_dataset, hcdsim_src=args.hcdsim_src)
    all_summaries = []
    all_events = []

    print("=== Suite 1: Coverage Sweep on hcCNA-bench (10 clones, Evolved Dominance, WGD, 100 kb) ===", flush=True)
    for cov in [0.01, 0.02, 0.05, 0.10, 0.20]:
        save_ds = str(outdir / "flagship_0.02x_100kb") if abs(cov - 0.02) < 1e-6 else None
        inp, gt = simulate(
            outdir=save_ds,
            chromosomes=PANEL_CHROMS,
            bin_size=100_000,
            clone_no=10,
            cell_no=180,
            tree_mode=2,
            cell_coverage=cov,
            wgd=True,
            max_ploidy=4,
            loh_cna_no=6,
            cna_prob=0.012,
            unique_ratio=0.5,
            phase_switch_prob=0.0,
            seed=6,
        )
        meta = {
            "suite": "coverage_sweep",
            "tag": f"cov_{cov:.2f}x",
            "coverage": cov,
            "bin_size": 100_000,
            "clone_no": 10,
            "tree_mode": "evolved_dominance",
            "seed": 6,
        }
        s_rows, ev_df, res_map = run_ablation_on_dataset(inp, gt, meta)
        all_summaries.extend(s_rows)
        all_events.append(ev_df)

        if save_ds is not None:
            flag_dir = Path(save_ds)
            export_result_for_hcbench(
                res_map["V0"], flag_dir / "CNASeek_V0", gt["haplotype_1"], gt["haplotype_2"],
                overwrite=True,
            )
            export_result_for_hcbench(
                res_map["Full_v2"], flag_dir / "CNASeek_v2", gt["haplotype_1"], gt["haplotype_2"],
                overwrite=True,
            )
            if gtbench is not None:
                hcbench_verify = run_official_hcbench_verification(
                    gtbench,
                    gt_dir=flag_dir / "gt",
                    v0_dir=flag_dir / "CNASeek_V0",
                    v2_dir=flag_dir / "CNASeek_v2",
                    out_dir=flag_dir / "hcbench_official_eval",
                    bin_size=100_000,
                )
                (outdir / "official_hcbench_verification.json").write_text(
                    json.dumps(hcbench_verify, indent=2), encoding="utf-8"
                )
                print("  -> Official HCBench GTBench verification succeeded!", flush=True)

    print("\n=== Suite 2: Clonal Architecture & Proportion Sweep (hcCNA-bench-tree, 0.02x, 100 kb) ===", flush=True)
    mode_names = {0: "uniform", 1: "ancestral_dominance", 2: "evolved_dominance"}
    for c_no in [6, 10]:
        for t_mode, m_name in mode_names.items():
            if c_no == 10 and t_mode == 2:
                continue  # Already evaluated in Suite 1 (cov=0.02x, seed=6); copy with suite label
            inp, gt = simulate(
                chromosomes=PANEL_CHROMS,
                bin_size=100_000,
                clone_no=c_no,
                cell_no=180,
                tree_mode=t_mode,
                cell_coverage=0.02,
                wgd=True,
                max_ploidy=4,
                loh_cna_no=6,
                cna_prob=0.012,
                unique_ratio=0.5,
                phase_switch_prob=0.0,
                seed=6 if c_no == 10 else 12,
            )
            meta = {
                "suite": "tree_sweep",
                "tag": f"{c_no}clones_{m_name}",
                "coverage": 0.02,
                "bin_size": 100_000,
                "clone_no": c_no,
                "tree_mode": m_name,
                "seed": 6 if c_no == 10 else 12,
            }
            s_rows, ev_df, _ = run_ablation_on_dataset(inp, gt, meta, presets=("V0", "Full_v2"))
            all_summaries.extend(s_rows)
            all_events.append(ev_df)

    print("\n=== Suite 3: Multi-Seed Evolutionary Generalization (3 Independent Histories at 0.02x, 100 kb) ===", flush=True)
    for sd in [17, 29]:
        inp, gt = simulate(
            chromosomes=PANEL_CHROMS,
            bin_size=100_000,
            clone_no=10,
            cell_no=180,
            tree_mode=2,
            cell_coverage=0.02,
            wgd=True,
            max_ploidy=4,
            loh_cna_no=6,
            cna_prob=0.012,
            unique_ratio=0.5,
            phase_switch_prob=0.0,
            seed=sd,
        )
        meta = {
            "suite": "multi_seed",
            "tag": f"seed_{sd}",
            "coverage": 0.02,
            "bin_size": 100_000,
            "clone_no": 10,
            "tree_mode": "evolved_dominance",
            "seed": sd,
        }
        s_rows, ev_df, _ = run_ablation_on_dataset(inp, gt, meta)
        all_summaries.extend(s_rows)
        all_events.append(ev_df)

    print("\n=== Suite 4: Coarse 5 Mb Baseline Comparison (0.02x, 5 Mb bins) ===", flush=True)
    inp_5m, gt_5m = simulate(
        chromosomes=PANEL_CHROMS,
        bin_size=5_000_000,
        clone_no=10,
        cell_no=180,
        tree_mode=2,
        cell_coverage=0.02,
        wgd=True,
        max_ploidy=4,
        loh_cna_no=3,
        cna_prob=0.06,
        unique_ratio=0.5,
        phase_switch_prob=0.0,
        seed=6,
    )
    meta_5m = {
        "suite": "resolution_5Mb",
        "tag": "5Mb_0.02x",
        "coverage": 0.02,
        "bin_size": 5_000_000,
        "clone_no": 10,
        "tree_mode": "evolved_dominance",
        "seed": 6,
    }
    s_rows_5m, ev_df_5m, _ = run_ablation_on_dataset(inp_5m, gt_5m, meta_5m)
    all_summaries.extend(s_rows_5m)
    all_events.append(ev_df_5m)

    print("\n=== Suite 5: Reference-Panel Phase-Switch Stress Test (0.05x, 100 kb, 6 clones) ===", flush=True)
    for sw in [0.0, 0.002, 0.005, 0.01]:
        inp_sw, gt_sw = simulate(
            chromosomes=PANEL_CHROMS,
            bin_size=100_000,
            clone_no=6,
            cell_no=120,
            tree_mode=2,
            cell_coverage=0.05,
            wgd=True,
            max_ploidy=4,
            loh_cna_no=6,
            cna_prob=0.012,
            unique_ratio=0.5,
            phase_switch_prob=sw,
            seed=12,
        )
        meta_sw = {
            "suite": "phase_switch_stress",
            "tag": f"sw_{sw:.3f}",
            "coverage": 0.05,
            "bin_size": 100_000,
            "clone_no": 6,
            "tree_mode": "evolved_dominance",
            "seed": 12,
            "phase_switch_prob": sw,
        }
        s_rows_sw, ev_df_sw, _ = run_ablation_on_dataset(inp_sw, gt_sw, meta_sw, presets=("V0", "Full_v2"))
        all_summaries.extend(s_rows_sw)
        all_events.append(ev_df_sw)

    summary_df = pd.DataFrame(all_summaries)
    events_df = pd.concat(all_events, ignore_index=True)

    summary_df.to_csv(outdir / "ablation_summary.csv", index=False)
    events_df.to_csv(outdir / "ablation_11class_events.csv", index=False)
    print(f"\nALL BENCHMARK SUITES COMPLETED! Saved to {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
