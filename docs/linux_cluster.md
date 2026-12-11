# CNASeek on a Linux cluster

## Environment

From the CNASeek checkout, create a Python environment. For a virtual environment, use a cluster Python module providing Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[bam]'
cnaseek info
```

For Conda, create a dedicated environment and install CNASeek from the checkout.

```bash
conda create -n cnaseek -c conda-forge python=3.12 pip
conda activate cnaseek
python -m pip install -e '.[bam]'
cnaseek info
```

The `bam` extra installs `pysam`. A cluster-provided `samtools` executable on `PATH` can also read BAM and CRAM. For CRAM, supply the reference FASTA used to encode the file with `--ref-fasta`. Sort alignments by coordinate before submitting. CNASeek validates physical stream order against the file's `@SQ` order and reads sequentially without requiring an alignment index.

## HCDSIM per-cell alignments

Stage one coordinate-sorted BAM per cell in `data/hcdsim/bams`. Use the corresponding simulated phased germline VCF and a list of designated diploid cells. Each line in the diploid list contains one BAM filename stem. You can use `--bam-manifest data/hcdsim/cells.tsv` to select scattered files or assign your own cell IDs. Manifest paths are resolved relative to the manifest.

Submit this script with `sbatch` from the checkout. Set `CNASEEK_REPO` to run from another directory. If you use Conda, replace the activation line with your cluster's Conda initialization and `conda activate cnaseek`.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=cnaseek-hcdsim
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=cnaseek-hcdsim-%j.log

set -euo pipefail
cd "${CNASEEK_REPO:-$SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run="output/hcdsim-${SLURM_JOB_ID}"
cnaseek call \
  --threads "$SLURM_CPUS_PER_TASK" \
  --bam-dir data/hcdsim/bams \
  --phased-vcf data/hcdsim/phased.vcf.gz \
  --normal-cells data/hcdsim/diploid_cells.txt \
  --genome hg38 --bin-size 100000 --block-size 50000 \
  --save-matrices "$run/matrices" --outdir "$run/calls"
```

Set `--genome` to the build used for simulation. Set `--chroms chr21,chr22` to analyze those two autosomes when both appear in the header. Canonical aliases such as `21` and `chr21` resolve to the same chromosome across files. Each file must use a single name for a given chromosome.

## 10x or CHISEL-style barcoded BAM

Use a coordinate-sorted BAM with string cell tags and a phased germline VCF for the donor. The whitelist contains the exact tag values, including `-1` or other suffixes. Set `--barcode-tag` to the tag in the source file and `--vcf-sample` to the donor name or zero-based index if the VCF has multiple samples. The template uses a matched bulk normal alignment to preserve depth contrast in high-purity tumors.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=cnaseek-barcoded
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=cnaseek-barcoded-%j.log

set -euo pipefail
cd "${CNASEEK_REPO:-$SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run="output/barcoded-${SLURM_JOB_ID}"
cnaseek call \
  --threads "$SLURM_CPUS_PER_TASK" \
  --barcoded-bam data/tumor.bam --barcode-tag CB \
  --cell-barcodes data/barcodes.txt \
  --phased-vcf data/donor.phased.vcf.gz --vcf-sample donor \
  --normal-bam data/normal.bam \
  --genome hg38 --bin-size 100000 --block-size 50000 \
  --save-matrices "$run/matrices" --outdir "$run/calls"
```

Without a whitelist, CNASeek first counts eligible alignments per barcode on selected autosomes and then allocates matrices for barcodes that reach `--min-cell-reads`. The second pass collects depth and alleles. The threshold defaults to `0` and also applies to whitelisted barcodes, BAM directories, and BAM manifests. If you have verified diploid cell IDs, you can use `--normal-cells` as the reference. At least one designated normal must pass the filter. `--cohort-relative` pools library-normalized cohort profiles and can attenuate shared CNAs. Each alignment run records its reference mode in `run_metadata.json`.

## Counting and memory

The count pass streams the alignments once and adds one depth count to the bin containing each eligible alignment's leftmost 1-based position. A read spanning a boundary contributes depth to its start bin and can provide allele evidence at SNPs on either side. CHISEL-style counts or `bedtools` counts based on interval overlap or covered bases can differ around bin boundaries. For a depth comparison, count leftmost alignment positions and match the read filters. CNASeek excludes unmapped, secondary, QC-failed, duplicate, and supplementary alignments, along with mapping quality below `--min-mapq` (default `20`) or unavailable mapping quality (`255`). Allele counting applies `--min-baseq` (default `15`) and resolves overlapping mates at each SNP. Mixed phase sets within a tile emit separate rows, and SNP-free tiles retain an empty row.

Estimate the dense extraction matrices at `8 × cells × (2 × RDR bins + 2 × allele blocks)` bytes, plus small per-bin and per-block metadata. The 100 kb bins and 50 kb tiles over all hg38 autosomes give roughly 29,000 bins and 58,000 tiles before phase-set splits. The four matrices alone take about 1.3 GiB for 1,000 cells or 13 GiB for 10,000 cells. Phase-set splits add rows. SNP indexing, active mate observations, RDR normalization, calling, and exports can raise peak memory beyond this estimate. Saved TSVs also require disk space and temporary staging alongside existing files on overwrite.

Use the chromosome subset, barcode whitelist, or discovery threshold to size a pilot run. `peak_memory_mb` in `run_metadata.json` measures the peak allocations traced by Python `tracemalloc` in the inference parent process, in MiB. Use Slurm's resident-memory accounting via `sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS` to size `--mem`, including the memory cost of workers as tracked by your cluster. Use the saved matrices with `cnaseek call --matrix-dir ...` to rerun calling presets without re-reading alignments.

## Process scaling

`--threads` sets a process limit for chromosome segmentation, cell-private CNA scanning and per-cell alignment extraction. CNASeek also caps each pool by task count and Linux CPU affinity. Barcoded alignment extraction uses a single stream, with parallelism available during inference. Use `--threads 1` in environments that restrict multiprocessing.

Run the scaling benchmark within a CPU allocation to compare M2, M2b and end-to-end wall time and parent-process traced peaks. Each stage's peak includes traced memory already live when the stage begins. With synthetic input, end-to-end starts after input generation. With HCDSIM matrices or a per-cell manifest, it includes input loading or extraction, respectively. The benchmark ends after classification.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/bench_parallel_scaling.py \
  --chroms chr21,chr22,chr20 --n-cells 120 \
  --threads-list 1,2,4,8 --outdir output/scaling
```

Use `--matrix-dir` with saved HCDSIM matrices or `--bam-manifest`, `--phased-vcf` and `--normal-cells` with staged HCDSIM alignments to measure extraction as well. Results are written to `parallel_scaling.csv`.
