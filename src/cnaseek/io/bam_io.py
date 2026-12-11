"""Extract depth and phased allele matrices from coordinate-sorted alignments.

Depth counts each eligible alignment once in the bin containing its 1-based
leftmost position, even when the alignment crosses bins. Alleles use aligned
bases at SNP loci, with overlapping paired observations collapsed per SNP.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Generator, Iterable, Sequence
from contextlib import closing
import csv
from dataclasses import dataclass
import gzip
from heapq import heappop, heappush
from itertools import chain, groupby, islice
from pathlib import Path
import re
import shutil
import subprocess
from typing import Protocol

import numpy as np

from .._parallel import effective_workers, limit_worker_threads, run_bounded_pool, validate_n_jobs
from ..binning import HG19_CENTROMERES, HG38_CENTROMERES, generate_reference_bins
from ..pipeline import CNASeekInput, CNASeekPipeline

_BUILDS = {"hg19": HG19_CENTROMERES, "hg38": HG38_CENTROMERES}
_AUTOSOMES = {alias: chrom for chrom in HG38_CENTROMERES for alias in (chrom, chrom[3:])}
_BASES = frozenset("ACGT")
_CIGAR = re.compile(r"([0-9]+)([M=XIDNSHP])")
_VCF_CONTIG_FIELD = re.compile(r'\s*(\w+)=("(?:[^"\\]|\\.)*"|[^,]+)\s*(?:,|$)')


def _open_text(path: Path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig")


def _register_alias(aliases: dict[str, str], name: str, source: Path) -> str | None:
    chrom = _AUTOSOMES.get(name)
    if chrom is not None and aliases.setdefault(chrom, name) != name:
        raise ValueError(f"{source}: autosome alias collision for {chrom}: {aliases[chrom]} and {name}")
    return chrom


def _expected_lengths(genome: str, contig_lengths: dict[str, int] | None) -> dict[str, int]:
    build = _BUILDS.get(genome.lower())
    if build is None:
        raise ValueError(f"Unknown genome {genome!r}. Choose hg19 or hg38.")
    if contig_lengths is None:
        return {chrom: entry[2] for chrom, entry in build.items()}
    lengths = {}
    for name, length in contig_lengths.items():
        chrom = _AUTOSOMES.get(name)
        if chrom is None or chrom in lengths:
            raise ValueError(f"Invalid or duplicate autosome in contig_lengths: {name!r}")
        if not isinstance(length, (int, np.integer)) or length <= 0:
            raise ValueError(f"contig_lengths must contain positive integer lengths: {name!r}")
        lengths[chrom] = int(length)
    return lengths


def _select_chroms(chroms: Sequence[str] | str | None, available: Iterable[str]) -> list[str]:
    available = set(available)
    selected = available
    if chroms is not None:
        selected = set()
        names = chroms.split(",") if isinstance(chroms, str) else chroms
        for name in names:
            chrom = _AUTOSOMES.get(name.strip())
            if chrom is None:
                raise ValueError(f"Expected an autosome (chr1 through chr22), got {name!r}")
            if chrom in selected:
                raise ValueError(f"Duplicate autosome or alias in chroms: {name!r}")
            if chrom not in available:
                raise ValueError(f"Requested autosome {chrom} is missing from the alignment @SQ or contig lengths")
            selected.add(chrom)
    if not selected:
        raise ValueError("No supported autosomes selected")
    return [chrom for chrom in HG38_CENTROMERES if chrom in selected]


@dataclass(frozen=True, slots=True)
class PhasedSNP:
    pos: int
    hap1_base: str
    hap2_base: str
    phase_set: str


def _sample_column(header: list[str], sample: str | int | None) -> int:
    samples = header[9:]
    if not samples or any(not name for name in samples) or len(samples) != len(set(samples)):
        raise ValueError("VCF must have nonempty, unique sample names")
    if sample is None:
        if len(samples) != 1:
            raise ValueError("Multisample VCF requires an explicit vcf_sample")
        return 9
    if isinstance(sample, str) and sample in samples:
        return 9 + samples.index(sample)
    if isinstance(sample, str) and sample.isdecimal():
        sample = int(sample)
    if isinstance(sample, (int, np.integer)) and 0 <= sample < len(samples):
        return 9 + int(sample)
    raise ValueError(f"Unknown VCF sample {sample!r}")


def _load_phased_snps(
    path: Path, sample: str | int | None, lengths: dict[str, int],
) -> dict[str, list[PhasedSNP]]:
    aliases: dict[str, str] = {}
    by_chrom: dict[str, dict[int, PhasedSNP]] = {chrom: {} for chrom in lengths}
    sample_column = None
    with _open_text(path) as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if line.startswith("##contig=<") and line.endswith(">"):
                attributes = line[len("##contig=<"):-1]
                fields = {key: value.strip().strip('"') for key, value in _VCF_CONTIG_FIELD.findall(attributes)}
                if "ID" in fields:
                    chrom = _register_alias(aliases, fields["ID"], path)
                    if chrom in lengths and "length" in fields and int(fields["length"]) != lengths[chrom]:
                        raise ValueError(f"{path}: VCF contig length mismatch for {chrom}, expected {lengths[chrom]}")
                continue
            if line.startswith("#CHROM\t"):
                sample_column = _sample_column(line.split("\t"), sample)
                continue
            if not line or line.startswith("#"):
                continue
            if sample_column is None:
                raise ValueError(f"{path}: VCF is missing the #CHROM sample header")

            fields = line.split("\t")
            if len(fields) <= sample_column:
                raise ValueError(f"{path}: VCF record is missing the selected sample column")
            chrom = _register_alias(aliases, fields[0], path)
            if chrom not in lengths:
                continue
            pos = int(fields[1])
            if not 1 <= pos <= lengths[chrom]:
                raise ValueError(f"{path}: VCF position {chrom}:{pos} is out of bounds")
            ref, alt = fields[3], fields[4]
            if fields[6] not in {".", "PASS"} or ref not in _BASES or alt not in _BASES or ref == alt:
                continue
            genotype = dict(zip(fields[8].split(":"), fields[sample_column].split(":")))
            gt = genotype.get("GT")
            if gt not in {"0|1", "1|0"}:
                continue
            if pos in by_chrom[chrom]:
                raise ValueError(f"{path}: duplicate phased SNP at {chrom}:{pos}")
            a, b = (ref, alt) if gt == "0|1" else (alt, ref)
            phase_set = genotype.get("PS", ".")
            by_chrom[chrom][pos] = PhasedSNP(pos, a, b, "__default__" if phase_set in {"", "."} else phase_set)

    if sample_column is None:
        raise ValueError(f"{path}: VCF is missing the #CHROM sample header")
    if not any(by_chrom.values()):
        raise ValueError(f"{path}: no usable phased SNPs on selected autosomes")
    return {chrom: sorted(snps.values(), key=lambda snp: snp.pos) for chrom, snps in by_chrom.items()}


def load_phased_snps_vcf(
    phased_vcf: Path | str,
    vcf_sample: str | int | None = None,
    contig_lengths: dict[str, int] | None = None,
    *,
    chroms: Sequence[str] | str | None = None,
    genome: str = "hg38",
) -> dict[str, list[PhasedSNP]]:
    """Return usable phased heterozygous SNPs sorted by position on each selected autosome."""
    lengths = _expected_lengths(genome, contig_lengths)
    selected = {chrom: lengths[chrom] for chrom in _select_chroms(chroms, lengths)}
    return _load_phased_snps(Path(phased_vcf), vcf_sample, selected)


@dataclass(frozen=True, slots=True)
class Alignment:
    qname: str
    flag: int
    rname: str
    pos: int
    mapq: int
    cigar: str
    seq: str
    qual: str
    barcode: str | None
    read_group: str | None


class AlignmentBackend(Protocol):
    def read_header(self, path: Path) -> dict[str, int]: ...

    def iter_reads(
        self, path: Path, *, barcode_tag: str | None, include_bases: bool,
    ) -> Generator[Alignment, None, None]: ...


def _sam_header(lines: Iterable[str], path: Path) -> dict[str, int]:
    sq = {}
    for line in lines:
        if not line.startswith("@"):
            break
        if line.startswith("@SQ\t"):
            fields = dict(tag.split(":", 1) for tag in line.rstrip("\r\n").split("\t")[1:])
            if "SN" not in fields or "LN" not in fields or fields["SN"] in sq:
                raise ValueError(f"{path}: missing or duplicate @SQ sequence name or length")
            sq[fields["SN"]] = int(fields["LN"])
    return sq


def _sam_reads(lines: Iterable[str], path: Path, barcode_tag: str | None, include_bases: bool):
    barcode_prefix = f"{barcode_tag}:Z:"
    for line in lines:
        fields = line.rstrip("\r\n").split("\t")
        if len(fields) < 11:
            raise ValueError(f"{path}: malformed SAM alignment")
        flag = int(fields[1])
        tags = fields[11:]
        barcode = next((tag[5:] for tag in tags if tag.startswith(barcode_prefix)), None) if barcode_tag else None
        read_group = None
        if include_bases and flag & 1:
            read_group = next((tag[5:] for tag in tags if tag.startswith("RG:Z:")), None)
        yield Alignment(
            fields[0], flag, fields[2], int(fields[3]), int(fields[4]),
            fields[5] if include_bases else "*", fields[9] if include_bases else "*",
            fields[10] if include_bases else "*", barcode, read_group,
        )


class PureSamBackend:
    """Read SAM and gzip-compressed SAM with the standard library."""

    def read_header(self, path: Path) -> dict[str, int]:
        with _open_text(path) as stream:
            return _sam_header(stream, path)

    def iter_reads(self, path: Path, *, barcode_tag: str | None = None, include_bases: bool = True):
        with _open_text(path) as stream:
            for line in stream:
                if not line.startswith("@"):
                    yield from _sam_reads(chain((line,), stream), path, barcode_tag, include_bases)
                    break


class PysamBackend:
    """Read BAM or CRAM without requiring an index. Import pysam only on use."""

    def __init__(self, ref_fasta: Path | str | None = None):
        import pysam

        self._pysam = pysam
        self.ref_fasta = ref_fasta

    def _open(self, path: Path):
        mode = "rc" if path.suffix.lower() == ".cram" else "rb"
        options = {} if self.ref_fasta is None else {"reference_filename": str(self.ref_fasta)}
        return self._pysam.AlignmentFile(str(path), mode, **options)

    def read_header(self, path: Path) -> dict[str, int]:
        with self._open(path) as stream:
            if len(set(stream.references)) != len(stream.references):
                raise ValueError(f"{path}: duplicate @SQ sequence name")
            return dict(zip(stream.references, stream.lengths))

    @staticmethod
    def _tag(read, name: str) -> str | None:
        try:
            value, kind = read.get_tag(name, with_value_type=True)
        except KeyError:
            return None
        return value if kind == "Z" else None

    def iter_reads(self, path: Path, *, barcode_tag: str | None = None, include_bases: bool = True):
        with self._open(path) as stream:
            for read in stream.fetch(until_eof=True):
                yield Alignment(
                    read.query_name or "*", read.flag, read.reference_name or "*",
                    read.reference_start + 1, read.mapping_quality,
                    (read.cigarstring or "*") if include_bases else "*",
                    (read.query_sequence or "*") if include_bases else "*",
                    (read.qual or "*") if include_bases else "*",
                    self._tag(read, barcode_tag) if barcode_tag else None,
                    self._tag(read, "RG") if include_bases and read.flag & 1 else None,
                )


class SamtoolsBackend:
    """Stream SAM from samtools, checking that the command completes successfully."""

    def __init__(self, ref_fasta: Path | str | None = None, executable: str = "samtools"):
        self.command = [executable, "view"]
        if ref_fasta is not None:
            self.command.extend(["-T", str(ref_fasta)])

    def read_header(self, path: Path) -> dict[str, int]:
        result = subprocess.run([*self.command, "-H", str(path)], capture_output=True, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(
                f"samtools view -H failed for {path} (exit {result.returncode}): {result.stderr.strip()}"
            )
        return _sam_header(result.stdout.splitlines(), path)

    def iter_reads(self, path: Path, *, barcode_tag: str | None = None, include_bases: bool = True):
        with subprocess.Popen([*self.command, str(path)], stdout=subprocess.PIPE, encoding="utf-8") as process:
            try:
                yield from _sam_reads(process.stdout, path, barcode_tag, include_bases)
                code = process.wait()
                if code != 0:
                    raise RuntimeError(f"samtools view failed for {path} (exit {code})")
            finally:
                if process.poll() is None:
                    process.kill()


def _backend_for(path: Path, ref_fasta: Path | str | None) -> AlignmentBackend:
    name = path.name.lower()
    if name.endswith((".sam", ".sam.gz")):
        return PureSamBackend()
    if name.endswith((".bam", ".cram")):
        try:
            return PysamBackend(ref_fasta)
        except ImportError as error:
            executable = shutil.which("samtools")
            if executable:
                return SamtoolsBackend(ref_fasta, executable)
            raise RuntimeError('Reading BAM/CRAM requires `pip install "cnaseek[bam]"` or samtools on PATH') from error
    raise ValueError(f"Unsupported alignment format: {path}")


def _autosomal_header(sq: dict[str, int], path: Path) -> dict[str, int]:
    aliases: dict[str, str] = {}
    lengths = {}
    for name, length in sq.items():
        chrom = _register_alias(aliases, name, path)
        if chrom is not None:
            lengths[chrom] = length
    return lengths


def _validate_header(actual: dict[str, int], selected: dict[str, int], path: Path) -> None:
    for chrom, expected in selected.items():
        if chrom not in actual:
            raise ValueError(f"{path}: selected autosome {chrom} is missing from @SQ")
        if actual[chrom] != expected:
            raise ValueError(f"{path}: @SQ length mismatch for {chrom}, expected {expected}, got {actual[chrom]}")


def _open_header(
    path: Path, selected: dict[str, int], ref_fasta: Path | str | None, backend: AlignmentBackend | None = None,
) -> tuple[AlignmentBackend, dict[str, int]]:
    reader = backend if backend is not None else _backend_for(path, ref_fasta)
    sq = reader.read_header(path)
    _validate_header(_autosomal_header(sq, path), selected, path)
    return reader, sq


def _eligible_reads(
    backend: AlignmentBackend, path: Path, sq: dict[str, int], selected: dict[str, int],
    min_mapq: int, *, barcode_tag: str | None, include_bases: bool,
) -> Generator[tuple[str, Alignment], None, None]:
    order = {name: (index, length, _AUTOSOMES.get(name))
             for index, (name, length) in enumerate(sq.items())}
    last = (-1, 0)
    with closing(backend.iter_reads(path, barcode_tag=barcode_tag, include_bases=include_bases)) as reads:
        for read in reads:
            if read.rname == "*" and read.pos == 0 and read.flag & 4:
                key, chrom = (len(sq), 0), None
            else:
                if read.rname not in order:
                    raise ValueError(f"{path}: alignment contig {read.rname!r} is missing from @SQ")
                index, length, chrom = order[read.rname]
                min_pos = 0 if read.flag & 4 else 1
                if not min_pos <= read.pos <= length:
                    raise ValueError(f"{path}: alignment position {read.rname}:{read.pos} is out of bounds")
                key = (index, read.pos)
            if key < last:
                raise ValueError(f"{path}: out-of-order alignment {read.rname}:{read.pos}; expected coordinate order")
            last = key
            if chrom in selected and not (read.flag & 0xF04) and read.mapq >= min_mapq and read.mapq != 255:
                yield chrom, read


@dataclass(slots=True)
class _ContigGrid:
    bin_offset: int
    snps: list[PhasedSNP]
    positions: list[int]
    snp_blocks: list[int]


def _build_grid(
    lengths: dict[str, int], snps_by_chrom: dict[str, list[PhasedSNP]], bin_size: int,
    block_size: int, genome: str, *, custom_lengths: bool,
) -> tuple[list[str], list[str], np.ndarray, dict[str, _ContigGrid], list[str | None]]:
    regions = []
    if not custom_lengths:
        regions = generate_reference_bins(bin_size, genome, list(lengths))["region"].tolist()

    block_regions = []
    block_phase_sets = []
    block_to_bin = []
    grids = {}
    bin_offset = 0
    for chrom, length in lengths.items():
        if custom_lengths:
            regions.extend(f"{chrom}:{start}-{min(start + bin_size - 1, length)}"
                           for start in range(1, length + 1, bin_size))
        snps = snps_by_chrom[chrom]
        positions = [snp.pos for snp in snps]
        snp_blocks = []
        first = 0
        for start in range(1, length + 1, block_size):
            end = min(start + block_size - 1, length)
            stop = bisect_right(positions, end, lo=first)
            tile = snps[first:stop]
            parent = bin_offset + (start - 1) // bin_size
            if len({snp.phase_set for snp in tile}) < 2:
                snp_blocks.extend([len(block_regions)] * len(tile))
                block_regions.append(f"{chrom}:{start}-{end}")
                block_to_bin.append(parent)
                block_phase_sets.append(tile[0].phase_set if tile else None)
            else:
                for phase_set, run in groupby(tile, key=lambda snp: snp.phase_set):
                    same_phase = list(run)
                    snp_blocks.extend([len(block_regions)] * len(same_phase))
                    block_regions.append(f"{chrom}:{same_phase[0].pos}-{same_phase[-1].pos}")
                    block_to_bin.append(parent)
                    block_phase_sets.append(phase_set)
            first = stop
        grids[chrom] = _ContigGrid(bin_offset, snps, positions, snp_blocks)
        bin_offset += (length + bin_size - 1) // bin_size
    return regions, block_regions, np.asarray(block_to_bin, dtype=int), grids, block_phase_sets


def _alleles(read: Alignment, grid: _ContigGrid, min_baseq: int) -> Iterable[tuple[int, int, int, int]]:
    if read.seq == "*" or (read.qual == "*" and min_baseq > 0):
        return
    snp_index = bisect_left(grid.positions, read.pos)
    ref_pos, query_pos = read.pos, 0
    for match in _CIGAR.finditer(read.cigar):
        if snp_index == len(grid.positions):
            break
        size, op = int(match[1]), match[2]
        if op in "M=X":
            while snp_index < len(grid.positions) and grid.positions[snp_index] < ref_pos + size:
                snp = grid.snps[snp_index]
                offset = query_pos + snp.pos - ref_pos
                base = read.seq[offset].upper()
                baseq = ord(read.qual[offset]) - 33 if read.qual != "*" else 0
                if baseq >= min_baseq and base in (snp.hap1_base, snp.hap2_base):
                    yield snp.pos, grid.snp_blocks[snp_index], int(base == snp.hap2_base), baseq
                snp_index += 1
            ref_pos += size
            query_pos += size
        elif op in "DN":
            ref_pos += size
            snp_index = bisect_left(grid.positions, ref_pos, lo=snp_index)
        elif op in "IS":
            query_pos += size
        # H and P consume neither reference nor query bases.


class _MateBuffer:
    def __init__(self, allele_counts: tuple[np.ndarray, np.ndarray]):
        self.allele_counts = allele_counts
        self.positions: list[int] = []
        self.pending: dict[int, dict[tuple[int, str | None, str], tuple[int, int | None, int]]] = {}

    def add(self, read: Alignment, cell: int, pos: int, block: int, allele: int, baseq: int) -> None:
        if not read.flag & 1 or read.qname == "*":
            self.allele_counts[allele][block, cell] += 1
            return
        if pos not in self.pending:
            heappush(self.positions, pos)
            self.pending[pos] = {}
        observations = self.pending[pos]
        key = (cell, read.read_group, read.qname)
        previous = observations.get(key)
        if previous is None or baseq > previous[2]:
            observations[key] = (block, allele, baseq)
        elif baseq == previous[2] and allele != previous[1]:
            observations[key] = (block, None, baseq)

    def flush(self, before: int | None = None) -> None:
        while self.positions and (before is None or self.positions[0] < before):
            observations = self.pending.pop(heappop(self.positions))
            for (cell, _, _), (block, allele, _) in observations.items():
                if allele is not None:
                    self.allele_counts[allele][block, cell] += 1


def _count_alignments(
    reads: Iterable[tuple[str, Alignment]], grids: dict[str, _ContigGrid], bin_size: int,
    depth: np.ndarray, min_baseq: int, *,
    barcode_columns: dict[str, int] | None = None,
    allele_counts: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    mates = _MateBuffer(allele_counts) if allele_counts is not None else None
    for chrom, contig_reads in groupby(reads, key=lambda record: record[0]):
        grid = grids[chrom]
        for _, read in contig_reads:
            if mates is not None:
                mates.flush(before=read.pos)
            column = 0 if barcode_columns is None else barcode_columns.get(read.barcode)
            if column is None:
                continue
            depth[grid.bin_offset + (read.pos - 1) // bin_size, column] += 1
            if mates is not None:
                for pos, block, allele, baseq in _alleles(read, grid, min_baseq):
                    mates.add(read, column, pos, block, allele, baseq)
        if mates is not None:
            mates.flush()


def _count_single_cell(
    path: Path, selected: dict[str, int], grids: dict[str, _ContigGrid], bin_size: int,
    min_mapq: int, min_baseq: int, ref_fasta: Path | str | None, backend: AlignmentBackend | None = None,
    *, counts: tuple[np.ndarray, np.ndarray, np.ndarray],
    header: tuple[AlignmentBackend, dict[str, int]] | None = None,
) -> None:
    """Count into single-column views or buffers using the alignment's own header order."""
    reader, sq = header if header is not None else _open_header(path, selected, ref_fasta, backend)
    raw, allele_a, allele_b = counts
    with closing(_eligible_reads(
        reader, path, sq, selected, min_mapq, barcode_tag=None, include_bases=True,
    )) as reads:
        _count_alignments(reads, grids, bin_size, raw, min_baseq, allele_counts=(allele_a, allele_b))


def _init_alignment_worker(selected, grids, bin_size, min_mapq, min_baseq, ref_fasta, n_bins, n_blocks):
    global _alignment_context
    limit_worker_threads()
    _alignment_context = (selected, grids, bin_size, min_mapq, min_baseq, ref_fasta, n_bins, n_blocks)


def _count_alignment_worker(path):
    *options, n_bins, n_blocks = _alignment_context
    counts = tuple(np.zeros((size, 1), dtype=np.int64) for size in (n_bins, n_blocks, n_blocks))
    _count_single_cell(path, *options, counts=counts)
    return tuple(matrix[:, 0] for matrix in counts)


def _validate_ids(ids: Sequence[str], label: str) -> list[str]:
    if not ids or any(not cell.strip() or cell == "region" for cell in ids):
        raise ValueError(f"{label} requires nonempty cell IDs other than 'region'")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{label} contains duplicate cell IDs")
    return list(ids)


def _read_ids(source: Path | str | Sequence[str], label: str) -> list[str]:
    if isinstance(source, (Path, str)):
        with _open_text(Path(source)) as stream:
            ids = [line.rstrip("\r\n") for line in stream if line.strip()]
    else:
        ids = source
    return _validate_ids(ids, label)


def _pooled_reference(raw: np.ndarray, cells: list[str], normal_cells: list[str] | None) -> np.ndarray:
    if normal_cells is None:
        pool = raw
    else:
        index = {cell: i for i, cell in enumerate(cells)}
        missing = [cell for cell in normal_cells if cell not in index]
        if missing:
            raise ValueError(f"Unknown or unretained normal cell IDs: {missing}")
        pool = raw[:, [index[cell] for cell in normal_cells]]
    libraries = pool.sum(axis=0)
    contributing = libraries > 0
    if normal_cells is not None and not contributing.all():
        raise ValueError("All designated normal cells must have eligible reads")
    if not contributing.any():
        raise ValueError("No reads available to build a pooled normal reference")
    libraries = libraries[contributing]
    return np.sum(pool[:, contributing] / libraries, axis=1) * np.median(libraries)


def _extract(
    alignments: list[tuple[str, Path]], phased_vcf: Path | str, *, genome: str = "hg38",
    bin_size: int = 100_000, block_size: int = 50_000, chroms: Sequence[str] | str | None = None,
    contig_lengths: dict[str, int] | None = None, vcf_sample: str | int | None = None,
    normal_bam: Path | str | None = None, normal_cells: Path | str | Sequence[str] | None = None,
    cohort_relative: bool = False, ref_fasta: Path | str | None = None, min_mapq: int = 20,
    min_baseq: int = 15, backend: AlignmentBackend | None = None, barcode_tag: str | None = None,
    cell_barcodes: Path | str | Sequence[str] | None = None, min_cell_reads: int = 0,
    n_jobs: int = 1,
) -> CNASeekInput:
    validate_n_jobs(n_jobs)
    if sum((normal_bam is not None, normal_cells is not None, cohort_relative)) != 1:
        raise ValueError("Choose exactly one of normal_bam, normal_cells, or cohort_relative=True")
    if bin_size <= 0 or block_size <= 0 or bin_size % block_size:
        raise ValueError("bin_size and block_size must be positive, and bin_size must be divisible by block_size")
    if min_mapq < 0 or min_baseq < 0 or min_cell_reads < 0:
        raise ValueError("Read count and quality thresholds must be nonnegative")

    expected = _expected_lengths(genome, contig_lengths)
    first = alignments[0][1]
    first_backend = backend if backend is not None else _backend_for(first, ref_fasta)
    first_sq = first_backend.read_header(first)
    first_lengths = _autosomal_header(first_sq, first)
    selected = {}
    for chrom in _select_chroms(chroms, first_lengths):
        if chrom not in expected:
            raise ValueError(f"Missing expected length for {chrom} in contig_lengths")
        selected[chrom] = expected[chrom]
    _validate_header(first_lengths, selected, first)

    normal_path = Path(normal_bam) if normal_bam is not None else None
    if normal_path is not None:
        normal_reader, normal_sq = _open_header(normal_path, selected, ref_fasta, backend)

    snps = _load_phased_snps(Path(phased_vcf), vcf_sample, selected)
    regions, block_regions, mapping, grids, block_phase_sets = _build_grid(
        selected, snps, bin_size, block_size, genome, custom_lengths=contig_lengths is not None,
    )

    barcode_columns = None
    discovered_totals = None
    if barcode_tag is None:
        cells = [cell for cell, _ in alignments]
    else:
        if cell_barcodes is None:
            with closing(_eligible_reads(
                first_backend, first, first_sq, selected, min_mapq,
                barcode_tag=barcode_tag, include_bases=False,
            )) as reads:
                totals = Counter(read.barcode for _, read in reads if read.barcode)
            discovered_totals = totals
            cells = sorted(cell for cell, total in totals.items() if total >= min_cell_reads)
            if not cells:
                raise ValueError("No cells retained after applying min_cell_reads")
            _validate_ids(cells, "Discovered barcodes")
        else:
            cells = _read_ids(cell_barcodes, "Cell barcode whitelist")
        barcode_columns = {cell: i for i, cell in enumerate(cells)}

    designated = _read_ids(normal_cells, "Normal cells") if normal_cells is not None else None
    if designated is not None:
        available = set(discovered_totals) if discovered_totals is not None else set(cells)
        missing = set(designated) - available
        if missing:
            raise ValueError(f"Unknown or unretained normal cell IDs: {sorted(missing)}")
    raw = np.zeros((len(regions), len(cells)), dtype=np.int64)
    allele_a = np.zeros((len(block_regions), len(cells)), dtype=np.int64)
    allele_b = np.zeros_like(allele_a)
    if barcode_columns is None:
        matrices = (raw, allele_a, allele_b)
        options = (selected, grids, bin_size, min_mapq, min_baseq, ref_fasta)
        _count_single_cell(first, *options, counts=tuple(matrix[:, :1] for matrix in matrices),
                           header=(first_backend, first_sq))
        remaining = (path for _, path in islice(alignments, 1, None))
        workers = 1
        if backend is None and len(alignments) >= 4:
            workers = effective_workers(n_jobs, len(alignments) - 1)
        if workers > 1:
            for index, (raw_col, a_col, b_col) in run_bounded_pool(
                "BAM extraction", remaining, _count_alignment_worker, max_workers=workers,
                initializer=_init_alignment_worker, initargs=(*options, len(regions), len(block_regions)),
            ):
                raw[:, index + 1], allele_a[:, index + 1], allele_b[:, index + 1] = raw_col, a_col, b_col
        else:
            for column, path in enumerate(remaining, start=1):
                counts = tuple(matrix[:, column:column + 1] for matrix in matrices)
                _count_single_cell(path, *options, backend=backend, counts=counts)
    else:
        with closing(_eligible_reads(
            first_backend, first, first_sq, selected, min_mapq, barcode_tag=barcode_tag, include_bases=True,
        )) as reads:
            _count_alignments(
                reads, grids, bin_size, raw, min_baseq,
                barcode_columns=barcode_columns, allele_counts=(allele_a, allele_b),
            )
    if min_cell_reads > 0:
        keep = raw.sum(axis=0) >= min_cell_reads
        if not keep.any():
            raise ValueError("No cells retained after applying min_cell_reads")
        cells = [cell for cell, retained in zip(cells, keep) if retained]
        if not keep.all():
            raw, allele_a, allele_b = raw[:, keep], allele_a[:, keep], allele_b[:, keep]
        if designated is not None:
            retained_ids = set(cells)
            designated = [cell for cell in designated if cell in retained_ids]
            if not designated:
                raise ValueError("No designated normal cells retained after applying min_cell_reads")
    if barcode_columns is not None and not (allele_a.any() or allele_b.any()):
        raise ValueError("No usable allele observations across retained cells")

    if normal_path is None:
        reference_mode = "normal_cells" if designated is not None else "cohort_relative"
        reference = _pooled_reference(raw, cells, designated)
    else:
        reference_mode = "matched_normal"
        normal_depth = np.zeros((len(regions), 1), dtype=np.int64)
        with closing(_eligible_reads(
            normal_reader, normal_path, normal_sq, selected, min_mapq,
            barcode_tag=None, include_bases=False,
        )) as reads:
            _count_alignments(reads, grids, bin_size, normal_depth, min_baseq)
        reference = normal_depth[:, 0]

    return CNASeekInput(
        regions=regions, cell_names=cells, rdr=CNASeekPipeline.compute_rdr_from_counts(raw, reference),
        block_A=allele_a, block_B=allele_b, block_to_bin=mapping, raw_counts=raw,
        normal_ref_counts=reference, block_regions=block_regions,
        known_normal_cells=designated,
        reference_mode=reference_mode,
        block_phase_sets=block_phase_sets if any(ps not in (None, "__default__") for ps in block_phase_sets) else None,
    )


def extract_from_bam_dir(
    bam_dir: Path | str, phased_vcf: Path | str, *, min_cell_reads: int = 0, n_jobs: int = 1, **options,
) -> CNASeekInput:
    """Extract from sorted per-cell BAM, SAM, or SAM.gz files of a single format.

    A custom backend is always used serially because it may not be picklable.
    """
    alignments = []
    formats = set()
    for path in sorted(Path(bam_dir).iterdir()):
        for suffix in (".bam", ".sam", ".sam.gz"):
            if path.name.lower().endswith(suffix) and path.is_file():
                alignments.append((path.name[:-len(suffix)], path))
                formats.add(suffix)
                break
    _validate_ids([cell for cell, _ in alignments], "Alignment directory")
    if len(formats) > 1:
        raise ValueError("Alignment directory contains mixed formats; use a manifest for mixed inputs")
    return _extract(alignments, phased_vcf, min_cell_reads=min_cell_reads, n_jobs=n_jobs, **options)


def extract_from_bam_manifest(
    manifest_path: Path | str, phased_vcf: Path | str, *, min_cell_reads: int = 0, n_jobs: int = 1, **options,
) -> CNASeekInput:
    """Extract from a two-column TSV listing cell IDs and paths relative to the manifest.

    A custom backend is always used serially because it may not be picklable.
    """
    manifest = Path(manifest_path)
    alignments = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = (row for row in csv.reader(stream, delimiter="\t", strict=True) if row)
        first = next(rows, None)
        if first is not None and first != ["cell_id", "path"]:
            rows = chain((first,), rows)
        for row in rows:
            if len(row) != 2 or not row[1].strip():
                raise ValueError(f"{manifest}: expected two columns, cell_id and path")
            alignments.append((row[0], manifest.parent / row[1]))
    _validate_ids([cell for cell, _ in alignments], "Alignment manifest")
    return _extract(alignments, phased_vcf, min_cell_reads=min_cell_reads, n_jobs=n_jobs, **options)


def extract_from_barcoded_bam(
    bam_path: Path | str, phased_vcf: Path | str, barcode_tag: str = "CB",
    cell_barcodes: Path | str | Sequence[str] | None = None, min_cell_reads: int = 0,
    *, n_jobs: int = 1, **options,
) -> CNASeekInput:
    """Extract exact barcode tags from a single stream, regardless of n_jobs.

    If needed, discover cells in a depth-only pass before counting alleles.
    """
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]", barcode_tag):
        raise ValueError("barcode_tag must be a two-character SAM tag")
    return _extract(
        [("", Path(bam_path))], phased_vcf, barcode_tag=barcode_tag,
        cell_barcodes=cell_barcodes, min_cell_reads=min_cell_reads, n_jobs=n_jobs, **options,
    )
