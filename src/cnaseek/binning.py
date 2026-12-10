"""Genomic coordinate utilities, centromere tables, and adaptive variable super-binning."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


# Exact hg38 & hg19 autosomal centromere and chromosome length tables matching HCBench/hcbench/ref/
HG38_CENTROMERES: Dict[str, Tuple[int, int, int]] = {
    "chr1": (121700000, 125100000, 248956422),
    "chr2": (91800000, 96000000, 242193529),
    "chr3": (87800000, 94000000, 198295559),
    "chr4": (48200000, 51800000, 190214555),
    "chr5": (46100000, 51400000, 181538259),
    "chr6": (58500000, 62600000, 170805979),
    "chr7": (58100000, 62100000, 159345973),
    "chr8": (43200000, 47200000, 145138636),
    "chr9": (42200000, 45500000, 138394717),
    "chr10": (38000000, 41600000, 133797422),
    "chr11": (51000000, 55800000, 135086622),
    "chr12": (33200000, 37800000, 133275309),
    "chr13": (16500000, 18900000, 114364328),
    "chr14": (16100000, 18200000, 107043718),
    "chr15": (17500000, 20500000, 101991189),
    "chr16": (35300000, 38400000, 90338345),
    "chr17": (22700000, 27400000, 83257441),
    "chr18": (15400000, 21500000, 80373285),
    "chr19": (24200000, 28100000, 58617616),
    "chr20": (25700000, 30400000, 64444167),
    "chr21": (10900000, 13000000, 46709983),
    "chr22": (13700000, 17400000, 50818468),
}

HG19_CENTROMERES: Dict[str, Tuple[int, int, int]] = {
    "chr1": (121500000, 128900000, 249250621),
    "chr2": (90500000, 96800000, 243199373),
    "chr3": (87900000, 93900000, 198022430),
    "chr4": (48200000, 52700000, 191154276),
    "chr5": (46100000, 50700000, 180915260),
    "chr6": (58700000, 63300000, 171115067),
    "chr7": (58000000, 61700000, 159138663),
    "chr8": (43100000, 48100000, 146364022),
    "chr9": (47300000, 50700000, 141213431),
    "chr10": (38000000, 42300000, 135534747),
    "chr11": (51600000, 55700000, 135006516),
    "chr12": (33300000, 38200000, 133851895),
    "chr13": (16300000, 19500000, 115169878),
    "chr14": (16100000, 19100000, 107349540),
    "chr15": (15800000, 20700000, 102531392),
    "chr16": (34600000, 38600000, 90354753),
    "chr17": (22200000, 25800000, 81195210),
    "chr18": (15400000, 19000000, 78077248),
    "chr19": (24400000, 28600000, 59128983),
    "chr20": (25600000, 29400000, 63025520),
    "chr21": (10900000, 14300000, 48129895),
    "chr22": (12200000, 17900000, 51304566),
}


def get_centromere_df(genome: str = "hg38") -> pd.DataFrame:
    table = HG38_CENTROMERES if genome.lower() == "hg38" else HG19_CENTROMERES
    rows = [
        {"chrom": ch, "p_arm_end": p_end, "q_arm_start": q_start, "chrom_length": length}
        for ch, (p_end, q_start, length) in table.items()
    ]
    return pd.DataFrame(rows)


def chrom_sort_key(chrom: str) -> Tuple[int, str]:
    c = str(chrom)
    if c.startswith("chr"):
        c = c[3:]
    if c.isdigit():
        return (int(c), "")
    if c.upper() == "X":
        return (23, "X")
    if c.upper() == "Y":
        return (24, "Y")
    return (99, c)


def parse_regions(regions: List[str], genome: str = "hg38") -> pd.DataFrame:
    """Parse ['chr1:1-100000', ...] into a structured bin metadata DataFrame."""
    centro_map = HG38_CENTROMERES if genome.lower() == "hg38" else HG19_CENTROMERES
    rows = []
    for idx, reg in enumerate(regions):
        chrom, coords = str(reg).split(":", 1)
        if not chrom.startswith("chr"):
            chrom = "chr" + chrom
        s_str, e_str = coords.split("-", 1)
        start, end = int(s_str), int(e_str)
        p_end, q_start, chr_len = centro_map.get(chrom, (end // 2, end // 2 + 1, end))
        mid = 0.5 * (start + end)
        if end <= p_end or mid < 0.5 * (p_end + q_start):
            arm = "p"
        else:
            arm = "q"
        in_centro = (end > p_end) and (start < q_start)
        rows.append(
            {
                "bin_idx": idx,
                "region": f"{chrom}:{start}-{end}",
                "chrom": chrom,
                "start": start,
                "end": end,
                "length": end - start + 1,
                "arm": arm,
                "in_centromere": in_centro,
                "chrom_length": chr_len,
            }
        )
    return pd.DataFrame(rows)


def generate_reference_bins(
    bin_size: int = 100_000,
    genome: str = "hg38",
    chromosomes: List[str] = None,
) -> pd.DataFrame:
    """Generate 1-based inclusive fixed-size reference bins matching HCDSIM."""
    centro_map = HG38_CENTROMERES if genome.lower() == "hg38" else HG19_CENTROMERES
    if chromosomes is None:
        chroms = list(centro_map.keys())
    else:
        chroms = [c if c.startswith("chr") else f"chr{c}" for c in chromosomes]

    regions = []
    for ch in chroms:
        _, _, chr_len = centro_map[ch]
        start = 1
        k = 1
        while start <= chr_len:
            end = min(bin_size * k, chr_len)
            regions.append(f"{ch}:{start}-{end}")
            k += 1
            start = end + 1
    return parse_regions(regions, genome=genome)


@dataclass
class AdaptiveWindowSet:
    """Mapping between atomic 100 kb bins and dynamic evidence-driven super-bins."""

    n_windows: int
    window_chroms: List[str]
    window_arms: List[str]
    window_bins: List[np.ndarray]       # List of 1D int arrays of atomic bin indices
    bin_to_window: np.ndarray           # Shape (n_bins,), int window index for each bin
    window_centers_bp: np.ndarray       # Shape (n_windows,), genomic midpoint in bp


def build_adaptive_windows(
    bin_df: pd.DataFrame,
    pooled_total_reads: np.ndarray,
    pooled_snp_reads: np.ndarray,
    use_adaptive: bool = True,
    min_snp_reads: int = 40,
    min_total_reads: int = 200,
    max_window_bins: int = 30,
) -> AdaptiveWindowSet:
    """
    Merge sparse adjacent atomic bins within each chromosome arm into variable-size
    windows until reaching minimum SNP and read-depth evidence (or max_window_bins).
    When use_adaptive=False, each atomic bin forms its own 1-bin window (V0 behavior).
    """
    n_bins = len(bin_df)
    if not use_adaptive:
        window_bins = [np.array([i], dtype=int) for i in range(n_bins)]
        centers = 0.5 * (bin_df["start"].to_numpy(float) + bin_df["end"].to_numpy(float))
        return AdaptiveWindowSet(
            n_windows=n_bins,
            window_chroms=bin_df["chrom"].tolist(),
            window_arms=bin_df["arm"].tolist(),
            window_bins=window_bins,
            bin_to_window=np.arange(n_bins, dtype=int),
            window_centers_bp=centers,
        )

    window_chroms: List[str] = []
    window_arms: List[str] = []
    window_bins: List[np.ndarray] = []
    bin_to_window = np.zeros(n_bins, dtype=int)
    centers: List[float] = []

    chroms = bin_df["chrom"].to_numpy()
    arms = bin_df["arm"].to_numpy()
    starts = bin_df["start"].to_numpy(float)
    ends = bin_df["end"].to_numpy(float)

    i = 0
    while i < n_bins:
        ch = chroms[i]
        arm = arms[i]
        # Collect all bins on this (chrom, arm)
        j = i
        while j < n_bins and chroms[j] == ch and arms[j] == arm:
            j += 1

        # Greedily form adaptive windows on [i, j)
        arm_windows: List[List[int]] = []
        cur: List[int] = []
        cur_snp = 0.0
        cur_tot = 0.0
        for b in range(i, j):
            cur.append(b)
            cur_snp += float(pooled_snp_reads[b])
            cur_tot += float(pooled_total_reads[b])
            if (cur_snp >= min_snp_reads and cur_tot >= min_total_reads) or len(cur) >= max_window_bins:
                arm_windows.append(cur)
                cur = []
                cur_snp = 0.0
                cur_tot = 0.0

        if cur:
            if arm_windows and (cur_snp < 0.5 * min_snp_reads or cur_tot < 0.5 * min_total_reads):
                arm_windows[-1].extend(cur)
            else:
                arm_windows.append(cur)

        for w_list in arm_windows:
            w_idx = len(window_bins)
            arr = np.array(w_list, dtype=int)
            window_bins.append(arr)
            window_chroms.append(ch)
            window_arms.append(arm)
            bin_to_window[arr] = w_idx
            centers.append(0.5 * (starts[arr[0]] + ends[arr[-1]]))

        i = j

    return AdaptiveWindowSet(
        n_windows=len(window_bins),
        window_chroms=window_chroms,
        window_arms=window_arms,
        window_bins=window_bins,
        bin_to_window=bin_to_window,
        window_centers_bp=np.array(centers, dtype=float),
    )
