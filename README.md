# CNASeek

CNASeek infers haplotype- and clone-specific copy number alterations (hcCNAs) from low-coverage single-cell DNA sequencing (scDNA-seq). It combines read-depth ratios and phased allele counts to reconstruct clone and cell profiles, classify 11 CNA event types, and export HCBench-compatible files.

CNASeek 面向低覆盖度单细胞 DNA 测序，结合相对测序深度与已定相的等位基因计数，推断单倍型和克隆特异性的拷贝数改变。它可生成克隆与细胞的拷贝数谱、识别 11 类事件，并导出兼容 HCBench 的文件。

## Install / 安装

Use Python 3.10 or later. 建议在独立虚拟环境中安装。

```bash
pip install -e ".[dev]"
```

## CLI / 命令行

```bash
cnaseek info
cnaseek demo --outdir output/demo
cnaseek call --matrix-dir path/to/matrices --outdir output/calls
```

- `info` reports core versions and whether optional packages are discoverable.
- `demo` runs a seeded chr21/chr22 simulation with a diploid normal population, two tumor subclones, and LOH and mirrored CNA events. It prints a JSON evaluation summary and works with the core dependencies.
- `call` accepts `--genome hg19|hg38` (default `hg38`) and `--bin-size` in base pairs (default `100000`). Both `call` and `demo` default to `--preset Full_v2` and require `--overwrite` to replace any existing export file.

矩阵输入为 CSV 或 TSV。默认使用 `hg38`、100 kb 分箱和 `Full_v2`。演示无需安装 HCDSIM 或绘图库。现有结果须显式指定 `--overwrite` 才会覆盖。

### Matrix directory / 矩阵目录

| Files | Rows and values |
| --- | --- |
| `rdr.tsv` or `rdr.csv` | One row per bin and one column per cell with normalized read-depth ratios. |
| `allele_A.tsv` or `allele_A.csv`, and `allele_B.tsv` or `allele_B.csv` | Matching region and cell sets, with one row per bin or phased sub-bin block. Each block fits in one RDR bin. |
| `raw_counts.tsv` or `raw_counts.csv` (optional) | Raw read counts over the same bins and cells as RDR. |
| `normal_ref.tsv` or `normal_ref.csv` (optional) | Reference counts covering every RDR bin. Multiple count columns are summed per bin. |

The first column contains 1-based, inclusive `chr:start-end` identifiers such as `chr21:1-100000`. Value columns must contain finite, nonnegative numbers. The loader sorts regions genomically and aligns the cell columns to the RDR header.

### Coordinate-sorted alignments

```bash
cnaseek call --bam-dir alignments --phased-vcf donor.vcf.gz \
  --normal-bam normal.bam --outdir output/per-cell
cnaseek call --bam-manifest cells.tsv --phased-vcf donor.vcf.gz \
  --normal-cells diploid_cells.txt --outdir output/manifest
cnaseek call --barcoded-bam tumor.bam --cell-barcodes barcodes.txt \
  --phased-vcf donor.vcf.gz --normal-bam normal.bam \
  --save-matrices output/matrices --outdir output/barcoded
```

- `--bam-dir` discovers one `.bam`, `.sam`, or `.sam.gz` file per cell in a directory of a single alignment format. The filename stem is the cell ID. `--bam-manifest` reads a two-column TSV of `cell_id` and `path` with an optional header. Relative paths are resolved against the manifest directory. Manifests can list BAM, CRAM, SAM, or gzip-compressed SAM files.
- `--barcoded-bam` reads one tagged alignment file. It uses the full `CB:Z` tag by default, including suffixes such as `-1`. Supply a whitelist with `--cell-barcodes` or let CNASeek discover barcodes. Barcode and normal-cell lists contain one ID per line.
- `--min-cell-reads` sets the minimum eligible alignments per cell on selected contigs for all alignment input modes. The default is `0`. When using `--normal-cells`, at least one designated normal must pass the filter.
- Alignment mode requires a phased germline VCF and one depth reference. Use `--normal-bam` for a matched bulk normal, `--normal-cells` for known diploid cells, or `--cohort-relative` to explicitly pool the cohort. The cohort-relative reference can attenuate gains and losses shared by most cells. The export records the reference mode in `run_metadata.json`.
- Alignment input is limited to autosomes. `--chroms 21,chr22` selects a subset of the chromosomes in the primary header. Alignment headers and any VCF length annotations must match the selected `--genome`. A multisample VCF requires `--vcf-sample`. The default 50 kb allele tile size (`--block-size`) must divide `--bin-size` evenly.
- SAM works with the core installation. Run `pip install -e ".[bam]"` or put `samtools` on `PATH` for BAM and CRAM. Use `--ref-fasta` to supply the reference FASTA for CRAM. `--save-matrices` writes reusable TSVs for `--matrix-dir`.

## Linux cluster / Linux 集群

Activate a virtual environment on the cluster, install the editable package from the checkout, and use a separate output directory for each job. The figure script uses Matplotlib's headless Agg backend. Use the `bench` and `plot` extras plus the dependencies of your HCDSIM and HCBench checkouts for the full workflow.

See the [Linux cluster guide](docs/linux_cluster.md) for Slurm jobs running CNASeek on HCDSIM per-cell alignments and 10x or CHISEL-style barcoded alignments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,bench,plot]"
python -m pytest -q
python benchmarks/run_hcdsim_ablation.py --outdir output/benchmark_v2 \
  --hcdsim-src /path/to/HCDSIM/src --hcbench-root /path/to/HCBench
python benchmarks/plot_benchmark_figures.py --bench-dir output/benchmark_v2 \
  --outdir output/benchmark_v2/figures
```

`HCDSIM_SRC` can supply the HCDSIM path. Pass `--skip-official-hcbench` to run the ablation and generate plotting inputs without official GTBench evaluation. The plotter accepts `--stage-dir` to copy its figures to an additional directory.

集群上请在作业环境中激活虚拟环境，并为每次运行分配独立输出目录。绘图无需图形会话。

[Architecture and invariants](docs/architecture.md) · [Development and cross-review](docs/dev_workflow.md)
