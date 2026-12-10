# CNASeek architecture

`CNASeekPipeline.run(CNASeekInput)` returns a `CNASeekResult` and can be called directly from Python. The pipeline imports the inference modules and works with in-memory arrays. The CLI prepares the input, selects a preset, and calls the export and evaluation adapters.

`CNASeekInput` contains ordered 1-based inclusive regions and cell IDs, a bin × cell RDR matrix, block × cell matrices for each phased allele, and a block-to-bin index. Optional inputs are a parallel bin × cell raw-count matrix and one normal-reference count per bin. The matrix adapter aligns all axes before inference, including when phased blocks are shorter than their atomic RDR bins.

| Module | Inference stage |
| --- | --- |
| M1 | Adaptive within-arm windowing, heterogeneity-aware local phasing, K=1-capable initial clustering, and clone-pooled global Viterbi phasing followed by one clustering refinement. |
| M2 | Clone-level multi-channel RDR and BAF segmentation with screened weighted PELT, followed by cell-private CNA scanning against the parent clone. |
| M3 | Joint ploidy and integer haplotype copy-number inference using candidate ploidies, segment RDR and SNP counts, including ambiguity flags for weakly identifiable scales. |
| M4 | Raw HCBench-compatible and evidence-filtered annotations using SNP support, phasing confidence, WGD evidence and reciprocal allelic imbalance. |

The ablation sequence is `V0`, `+M1`, `+M1+M2`, `+M1+M2+M3`, and `Full_v2`. The event vocabulary is `DEL`, `CNL_LOH`, `CNN_LOH`, `CNG_LOH`, `DUP`, `ARM-DEL`, `ARM-DUP`, `WCL`, `WCD`, `WGD`, and `Mirrored-subclonal-CNA`.

## Parallel execution

`CNASeekConfig.n_jobs` defaults to one. M2 pools clones and calibrates genome-wide noise in the parent, then dispatches independent contiguous chromosome runs and restores their original order. M3 infers ploidy and clone profiles in the parent. Both M3 and `+M1+M2` use the shared M2b scan, with compact clone state initialized once per worker and bounded chunks of eligible tumor-clone cells. Each cell's residual variance is still calibrated across its genome, and callability is passed through by the caller. Small workloads use the serial path.

Per-cell alignment extraction validates the first file in the parent and shares its derived reference grid with workers. Each worker uses the file's own `@SQ` order for coordinate validation. Counts and failures follow the original directory or manifest order. Barcoded extraction and custom alignment backends use a single process. Worker BLAS and OpenMP runtimes are limited to one thread.

In Python scripts that request multiple workers, place the calls under `if __name__ == "__main__":` so subprocesses can import the script safely.

## Callability and focal homozygous deletions

The bin callability mask uses normal-clone depth when available. Without a normal clone, sufficient depth in any clone or credible normal-reference counts support callability. Copy-number fitting pools callable bins within the original M2 segments. Fully uncallable segments inherit a callable flanking state with positive copy number on the same chromosome, with `1|1` as the fallback. M2b preserves the parent state on uncallable bins, and M4 marks segments with fewer than half their bins callable as `UNMAPPABLE` in filtered annotations.

Focal homozygous-deletion refinement runs per tumor clone after ploidy and segment states are inferred, including after the flat-WGD shortcut. It uses fixed ploidy, callable low-RDR runs, SNP depth, and raw-read depletion when available. RDR-only calls require a longer, deeper dip with contrast at its callable flanks. The original M2 partition and ploidy estimates are preserved. Cells inherit the refined calls before the private-CNA scan. The refinement is enabled from `+M1+M2` onward, where it uses the ploidy estimated by the selected caller.

## Nine invariants from the v2 handoff

1. **Model allelic error per read.** `cn_caller._build_state_table` uses `p_vec = (1.0 - 2.0 * eps) * (b_vec / t_vec) + eps` with `eps = 0.012`. LOH states such as `1|0` and `2|0` must have the same error floor. Pseudocount smoothing `(b_vec + eps) / (t_vec + 2.0 * eps)` would spuriously favor higher ploidy on LOH and break M07.
2. **Score depth residuals in copy-number units.** The RDR term is `-0.5 * eff_len * (P * seg_rdr - t)**2 / (4.0 * var_seg)` for ploidy `P` and total CN `t`. Scoring in normalized RDR units would pack more candidate states into the same range at higher ploidy and inflate WGD calls. Moving `P**2` into the denominator would collapse true WGD.
3. **Account for spatial WGA in RDR and retain conditional SNP power.** HCDSIM uses a Lorenz–Beta AR(1) Gaussian copula with a 10-bin correlation length at 100 kb. Keep multi-lag MAD at lags 1, 5 and 15 and set `eff_len = seg_len / (1 + 0.20 * min(seg_len, 20))` for RDR. Conditional on SNP depth, local WGA amplification cancels in the allele fraction. Keep the SNP Binomial cap `min(0.55 * N_seg, 750 + 2 * seg_len)` so balanced segments exclude odd total CN.
4. **Stitch phases across contiguous, uniform-RDR windows.** Apply negative somatic flip coupling only for adjacent or short-gap windows with `l - prev_inf <= 2`, `gap_blocks <= 6`, and `max_rdr_jump < 0.20`. Coupling across longer diploid gaps or depth breakpoints can erase true trans CNAs, such as `1|0` on the p arm and `1|2` on the q arm.
5. **Require opposite-sign evidence for mirrored events.** `classifier._mirror_log_bayes_factor` uses the constrained z-score LLR `0.5 * min(z1**2, z2**2)` with an overdispersion cap of 40 reads per bin. The soft Beta(3, 1.2) versus Beta(2, 2) comparison saturates below the 6.0 evidence threshold even with very high read depth.
6. **Use the raw library-depth mode for flat WGD while retaining ambiguity.** Normalized RDR and BAF coincide for flat `2|2` and normal `1|1`. The M1 split requires a bimodal library-depth ratio above 1.55 and enough cells for `min_clone_cells`. M3 resolves flat balanced clones with `frac_balanced > 0.94`, `frac_even > 0.94`, `rdr_spread < 0.14` and `raw_lib_ratio > 1.55`. Keep `ambiguous=True` for this case and preserve the M05 QC behavior. A clinical library-depth CLI option remains an advisor decision.
7. **Keep the PELT and private-scan runtime gates.** Multi-scale CUSUM screens candidate breakpoints with a cap of 200 for clones and 55 for cells. The O(m) max-window excursion gate in `_scan_cell_private_cnas` protects runtime on chromosomes without breakpoints, where ordinary PELT can degrade to O(m²).
8. **Request writable NumPy copies before in-place haplotype updates.** Keep `.to_numpy(dtype=int, copy=True)` in the exporter alignment and evaluator for pandas 3.1 Copy-on-Write. HCBench Method S5 uses one shared orientation per chromosome across all cells, preserving mirrored events and local switch errors.
9. **Keep the HCDSIM benchmark's phase protocol.** Run `hcCNA-bench` and `hcCNA-bench-tree` at `phase_switch_prob=0.0` to match their ground-truth phased SNPs. Reference-panel switch noise belongs in Suite 5.

## Export publication

The exporter stages all 10 files in a sibling directory. It publishes the complete directory with one rename. When replacing an existing directory, it first saves that directory temporarily, carries over unrelated entries, and restores the original if the publish rename fails. The output path can briefly be absent between directory renames. A sibling lock prevents concurrent CNASeek writers to the same destination.
