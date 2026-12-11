"""Regression tests for M4 covariance, segmentation, and ploidy calibration."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from cnaseek import CNASeekInput, CNASeekPipeline, get_preset_config
from cnaseek._ploidy_tree import (
    PloidyMode, _interval_edit_distance, _lineage_arborescence, _resolve_tree_coherent_ploidies,
)
from cnaseek.clustering import _split_flat_library_sizes
from cnaseek.cn_caller import (
    _build_state_table, _infer_clone_ploidy_modes, _potts_viterbi, _rdr_log_likelihood, call_copy_numbers_m3,
)
from cnaseek.io.matrix_io import load_matrix_dir, save_matrix_dir
from cnaseek.segmentation import (
    Segment, _pelt_weighted_multichannel, _propose_candidate_boundaries, estimate_spatial_rdr_covariance,
    segment_clones_m2, segment_genome_m2, segment_mean_variance,
)


def test_minimum_length_dp_regression():
    x = np.array([4, 0, 4, 4, 0], dtype=float)[:, None]
    segments = _pelt_weighted_multichannel(x, np.ones_like(x), penalty=1.0, min_seg_len=2)
    assert segments == [(0, 5)]
    cost = sum(np.sum((x[s:e] - x[s:e].mean())**2) for s, e in segments) + len(segments) - 1
    assert cost == pytest.approx(19.20)


def test_candidate_nms_keeps_close_focal_pair_and_mask_edges():
    x = np.zeros((500, 1))
    x[200:202] = 10
    w = np.ones_like(x)
    w[300:318] = 0
    candidates = _propose_candidate_boundaries(x, w, max_cands=30, min_seg_len=2)
    assert len(candidates) <= 30
    assert {200, 202, 300, 318}.issubset(candidates)
    x[201:202] = 0
    coarse = _propose_candidate_boundaries(x, w, max_cands=30, bin_size=5_000_000)
    assert {200, 201}.issubset(coarse)


def test_observation_space_scale_invariance_and_imbalanced_alias():
    a, b = np.array([1, 2, 1]), np.array([0, 1, 1])
    ploidy = 2.0
    variance = np.array([0.004, 0.001, 0.002])
    rdr = (a + b) / ploidy + np.array([0.01, -0.05, 0.02])
    np.testing.assert_array_equal(
        _rdr_log_likelihood(rdr, a + b, ploidy, variance),
        _rdr_log_likelihood(rdr, 2 * a + 2 * b, 2 * ploidy, variance),
    )
    modes, ambiguous = _infer_clone_ploidy_modes(
        (a + b) / ploidy, 300 * a, 300 * b, np.full(3, 10.0), variance,
        get_preset_config(), _build_state_table(10),
    )
    assert ambiguous
    doubled = next(m for m in modes if m.ploidy == pytest.approx(4.0))
    np.testing.assert_array_equal(doubled.a, 2 * a)
    np.testing.assert_array_equal(doubled.b, 2 * b)
    assert doubled.data_ll == pytest.approx(modes[0].data_ll)
    assert modes[0].ploidy == pytest.approx(2.0)


def test_four_bin_mixed_boundary_does_not_shift_diploid_ploidy():
    # Four 100 kb bins straddling a diploid/LOH boundary can have deep SNP
    # coverage even though no single copy-number state fits the pooled signal.
    modes, _ = _infer_clone_ploidy_modes(
        np.array([1.0, 0.625]), np.array([5000, 600]), np.array([5000, 3400]),
        np.array([599.6, 0.4]), np.full(2, 0.001), get_preset_config(), _build_state_table(10),
    )
    assert modes[0].ploidy == pytest.approx(2.0, abs=0.01)
    assert (modes[0].a[0], modes[0].b[0]) == (1, 1)
    assert (modes[0].a[1], modes[0].b[1]) == (0, 1)


@pytest.mark.parametrize(
    "ploidy, states, widths, aliases",
    [
        (2.0, [(1, 0), (2, 0), (3, 0), (1, 1)], [100, 300, 100, 2300], (4.0, 6.0)),
        (4.2, [(2, 2), (3, 2), (2, 1), (4, 2)], [2020, 580, 140, 60], (2.1, 6.3)),
    ],
)
def test_ploidy_lattice_penalty_prefers_supported_scale(ploidy, states, widths, aliases):
    a, b = np.array(states).T
    observations = (a + b) / ploidy, 300 * a, 300 * b, np.array(widths), np.full(len(a), 0.001)
    state_table = _build_state_table(10)
    modes, ambiguous = _infer_clone_ploidy_modes(*observations, get_preset_config(), state_table)
    best = modes[0]
    assert best.ploidy == pytest.approx(ploidy, abs=0.04)
    np.testing.assert_array_equal(best.a, a)
    np.testing.assert_array_equal(best.b, b)
    assert ambiguous == (ploidy == 2.0)

    for alias in aliases:
        cfg = get_preset_config(min_ploidy=alias, max_ploidy=alias)
        alternative = _infer_clone_ploidy_modes(*observations, cfg, state_table)[0][0]
        assert best.score > alternative.score
        if ploidy == 2.0:
            assert best.data_ll == pytest.approx(alternative.data_ll)


@pytest.mark.parametrize("bin_size", [100_000, 5_000_000])
def test_exponential_segment_variance(bin_size):
    nugget, wave = 0.012, 0.023
    lengths = np.array([1, 2, 10, 120])
    for rho in (np.exp(-bin_size / 1e6), 0.0, 1e-14, 1 - 1e-12):
        expected = [(nugget * n + wave * np.sum(rho**np.abs(np.subtract.outer(np.arange(n), np.arange(n)))))
                    / n**2 for n in lengths]
        np.testing.assert_allclose(segment_mean_variance(lengths, nugget, wave, rho), expected, rtol=1e-12)
    assert segment_mean_variance(0, nugget, wave, 0.75) == nugget + wave
    assert segment_mean_variance(10, nugget, wave, 0.0) == (nugget + wave) / 10


def test_spatial_calibration_ignores_masked_bins_and_chromosome_offsets():
    rng = np.random.default_rng(47)
    r = rng.normal(size=300)
    chroms = np.repeat(["chr21", "chr22"], 150)
    mask = np.arange(300) % 5 != 0
    perturbed = r + 500 * (chroms == "chr22")
    perturbed[~mask] = 1e6
    for bin_size in (100_000, 5_000_000):
        fit = estimate_spatial_rdr_covariance(r, chroms, mask, bin_size)
        assert fit == pytest.approx(estimate_spatial_rdr_covariance(perturbed, chroms, mask, bin_size))
        assert fit[0] + fit[1] >= 4e-4
    assert estimate_spatial_rdr_covariance(r[:4], chroms[:4], mask[:4], 5_000_000) == (4e-4, 0.0, 0.0)


def _mode(p, a, b, ll=0.0):
    return PloidyMode(p, np.array(a), np.array(b), ll, tie_break=-1e-4 * p)


def _doubled(mode, ll=0.0):
    return _mode(2 * mode.ploidy, 2 * mode.a, 2 * mode.b, ll)


@pytest.mark.parametrize("case", ["post_wgd", "mixed", "diploid"])
def test_tree_scale_coupling(case):
    baseline = [1] * 8
    # Each weak clone's evidence is within the ambiguity margin and below the
    # standalone evolutionary cost of doubling, but the pair can share an event.
    low = _mode(2, [2, 1, 2, 1, 1, 1, 1, 1], baseline)
    weak = [low, _doubled(low, ll=0.45)]
    descendant = _mode(2, [2, 1, 2, 1, 1, 1, 2, 1], baseline)
    weak_descendant = [descendant, _doubled(descendant, ll=0.45)]
    diploid = _mode(2, baseline, [1, 2, 1, 2, 1, 1, 1, 1])
    diploid_group = [diploid, _doubled(diploid)]
    post_wgd = _mode(4, [4, 2, 4, 2, 2, 3, 2, 2], [2] * 8)
    locked = [post_wgd, _mode(2, low.a, low.b, -20.0)]
    modes = [weak, weak_descendant, locked]
    expected = [4, 4, 4]
    if case == "mixed":
        modes.append(diploid_group)
        expected.append(2)
    if case == "diploid":
        modes = [weak, weak_descendant, diploid_group]
        expected = [2, 2, 2]
    indices = _resolve_tree_coherent_ploidies(modes, np.arange(8), np.zeros(8, bool), get_preset_config())
    assert [group[i].ploidy for group, i in zip(modes, indices)] == expected


def test_interval_distance_and_lineage_constraint():
    before = np.array([[1, 1, 1, 1, 1]])
    after = np.array([[3, 3, 3, 3, 3]])
    contiguous = np.array([False, True, True, False, True])
    distance = _interval_edit_distance(before, before, after, before, contiguous, 1)
    assert distance.item() == 4
    rng = np.random.default_rng(63)
    for _ in range(12):
        cost = rng.uniform(0, 5, (4, 4, 2))
        cost[:, 0] = np.inf
        for i in range(4):
            cost[i, i] = np.inf
        best = np.inf
        for edges in product(*[[(p, w) for p in range(4) if p != c for w in (0, 1)] for c in range(1, 4)]):
            parents, wgds = zip((0, 0), *edges)
            valid = True
            for child in range(1, 4):
                node, visited, n_wgd = child, set(), 0
                while node and node not in visited:
                    visited.add(node)
                    n_wgd += wgds[node]
                    node = parents[node]
                valid &= node == 0 and n_wgd <= 1
            if valid:
                best = min(best, sum(cost[p, c, w] for c, (p, w) in enumerate(edges, 1)))
        assert _lineage_arborescence(cost)[0] == pytest.approx(best)


def test_lineage_search_budget_returns_valid_tree():
    cost = np.full((3, 3, 2), np.inf)
    cost[0, 1] = (4, 1)
    cost[0, 2] = (6, 5)
    cost[1, 2] = (2, 1)
    total, parents = _lineage_arborescence(cost, max_nodes=0)
    assert total == 3
    np.testing.assert_array_equal(parents[1:], [0, 1])


def test_log_library_bic_flat_split():
    low = np.exp(np.linspace(-0.09, 0.09, 12)) * 1e4
    mixed = np.ravel(np.column_stack([low, 2 * low]))
    np.testing.assert_array_equal(_split_flat_library_sizes(mixed, 3), np.arange(24) % 2 == 1)
    assert not _split_flat_library_sizes(np.r_[low, low], 3).any()
    assert not _split_flat_library_sizes(np.full(24, 1e4), 3).any()


def test_clone_segmentation_parallel_parity(monkeypatch):
    from cnaseek import _parallel, segmentation

    monkeypatch.setattr(_parallel, "available_cpus", lambda: 2)
    pools = []

    def track_pool(stage, tasks, worker, **kwargs):
        pools.append((len(tasks), kwargs["max_workers"]))
        return _parallel.run_bounded_pool(stage, tasks, worker, **kwargs)

    monkeypatch.setattr(segmentation, "run_bounded_pool", track_pool)
    labels = np.repeat([0, 1, 2], 3)
    chroms = np.repeat(["chr22", "chr21"], 60)
    bins = pd.DataFrame({"chrom": chroms})
    rdr = np.ones((len(bins), len(labels)))
    a = np.full_like(rdr, 30)
    b = a.copy()
    rdr[20:40, labels == 1] = 1.5
    a[20:40, labels == 1] = 60
    b[85:105, labels == 2] = 0
    normal = np.array([True, False, False])
    callable_mask = np.arange(len(bins)) != 56
    cfg = get_preset_config()
    serial = segment_clones_m2(rdr, a, b, labels, 3, normal, bins, cfg, callable_mask)
    assert not pools
    parallel = segment_clones_m2(rdr, a, b, labels, 3, normal, bins, get_preset_config(n_jobs=2), callable_mask)
    assert serial == parallel
    assert pools == [(4, 2)]

    by_clone, union = serial
    assert by_clone[0] == [Segment("chr22", 0, 60), Segment("chr21", 60, 120)]
    for g in (1, 2):
        members = labels == g
        assert by_clone[g] == segment_genome_m2(
            rdr[:, members], a[:, members], b[:, members], np.zeros(3, dtype=int), 1,
            np.array([False]), bins, cfg, callable_mask,
        )
    assert {s.start_bin for s in union} == {s.start_bin for spans in by_clone.values() for s in spans}
    assert {20, 40, 85, 105} <= {s.start_bin for s in union}


@pytest.mark.parametrize("ratio,normal_depths,n_focal_bins,expected", [
    (2.0, [98, 100, 102], 1, 4.0),
    (1.0, [98, 100, 102], 1, 2.0),
    (2.0, [37, 100, 270], 1, 2.0),
    (2.0, [98, 100, 102], 10, 2.0),
])
def test_mostly_flat_ploidy_uses_calibrated_library_evidence(ratio, normal_depths, n_focal_bins, expected):
    n_bins = 50
    focal = n_bins - n_focal_bins
    starts = 100_000 * np.arange(n_bins) + 1
    bins = pd.DataFrame({"chrom": "chr22", "start": starts, "end": starts + 99_999})
    rdr = np.ones((n_bins, 6))
    a = np.full_like(rdr, 50)
    b = a.copy()
    rdr[focal:, 3:] = 0.5
    b[focal:, 3:] = 0
    raw = np.broadcast_to([*normal_depths, *([100 * ratio] * 3)], rdr.shape)
    names = ["normal", "tumor"]
    labels = np.repeat([0, 1], 3)
    union = [Segment("chr22", 0, focal), Segment("chr22", focal, n_bins)]
    result = call_copy_numbers_m3(
        rdr, a, b, raw, union, np.array(names)[labels], labels, names, labels == 0, {"normal": True}, bins,
        get_preset_config(scan_cell_private=False),
        clone_segments={0: [Segment("chr22", 0, n_bins)], 1: union},
    )
    assert result.clone_ploidy_ambiguous["tumor"]
    assert result.clone_ploidy["tumor"] == pytest.approx(expected)
    np.testing.assert_array_equal(result.clone_hap1[:, 1], expected / 2)
    np.testing.assert_array_equal(result.clone_hap2[:focal, 1], expected / 2)
    np.testing.assert_array_equal(result.clone_hap2[focal:, 1], 0)


def test_potts_viterbi_removes_wave_blip_and_keeps_focal_cna():
    likelihood = np.array([[0, -20], [-1, 0], [0, -20], [-20, 0], [0, -20]])
    np.testing.assert_array_equal(_potts_viterbi(likelihood, 0.0), [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(_potts_viterbi(likelihood, 1.5), [0, 0, 0, 1, 0])


def test_tree_projects_clone_modes_and_writes_the_selected_local_states(monkeypatch):
    from cnaseek import cn_caller

    starts = 100_000 * np.arange(8) + 1
    bins = pd.DataFrame({"chrom": "chr22", "start": starts, "end": starts + 99_999})
    rdr = np.ones((8, 2))
    rdr[:2, 0] = rdr[4:, 1] = 0.5
    a = np.full_like(rdr, 100)
    b = np.where(rdr == 1.0, a, 0)
    union = [Segment("chr22", 0, 2), Segment("chr22", 2, 4), Segment("chr22", 4, 8)]
    clone_segments = {
        0: [union[0], Segment("chr22", 2, 8)],
        1: [Segment("chr22", 0, 4), union[2]],
    }

    def choose_modes(modes, intervals, contiguous, cfg):
        np.testing.assert_array_equal(intervals, [0, 1, 2, 2])
        np.testing.assert_array_equal(contiguous, [False, True, True, False])
        i = next(i for i, mode in enumerate(modes[0]) if mode.ploidy == pytest.approx(4.0))
        j = next(j for j, mode in enumerate(modes[1]) if mode.ploidy == pytest.approx(2.0))
        np.testing.assert_array_equal(modes[0][i].a, [2, 2, 2])
        np.testing.assert_array_equal(modes[0][i].b, [0, 2, 2])
        np.testing.assert_array_equal(modes[1][j].a, [1, 1, 1])
        np.testing.assert_array_equal(modes[1][j].b, [1, 1, 0])
        return [i, j]

    monkeypatch.setattr(cn_caller, "_resolve_tree_coherent_ploidies", choose_modes)
    names = ["clone0", "clone1"]
    result = call_copy_numbers_m3(
        rdr, a, b, None, union, np.array(names), np.arange(2), names, np.zeros(2, dtype=bool), {}, bins,
        get_preset_config(min_ploidy=2.0, max_ploidy=4.0, scan_cell_private=False, detect_clonal_homdel=False),
        callable_mask=np.arange(8) != 5, clone_segments=clone_segments,
    )
    assert result.clone_ploidy == pytest.approx({"clone0": 4.0, "clone1": 2.0})
    np.testing.assert_array_equal(result.clone_hap2, b // 100 * [2, 1])


def test_verified_normal_roundtrip_flat_wgd_and_parallel(tmp_path, monkeypatch):
    from cnaseek import _parallel, pipeline

    monkeypatch.setattr(_parallel, "available_cpus", lambda: 2)
    names = ["verified", *[f"cell{i}" for i in range(8)]]
    regions = [f"{chrom}:{i * 100_000 + 1}-{(i + 1) * 100_000}"
               for chrom in ("chr21", "chr22") for i in range(35)]
    depths = np.ones((len(regions), len(names)))
    depths[:, 1:] = 2
    ref = np.full(len(regions), 100.0)
    ref[12] = depths[12] = 0
    rdr = CNASeekPipeline.compute_rdr_from_counts(100 * depths, ref)
    data = CNASeekInput(regions, names, rdr, 20 * depths, 20 * depths, np.arange(len(regions)),
                        raw_counts=100 * depths, normal_ref_counts=ref, known_normal_cells=["verified"],
                        reference_mode="normal_cells")
    save_matrix_dir(data, tmp_path / "matrices")
    loaded = load_matrix_dir(tmp_path / "matrices")
    assert loaded.known_normal_cells == ["verified"]
    assert loaded.reference_mode == "normal_cells"

    masks = []
    segment = pipeline.segment_clones_m2

    def record_mask(**kwargs):
        masks.append(kwargs["callable_mask"])
        return segment(**kwargs)

    monkeypatch.setattr(pipeline, "segment_clones_m2", record_mask)
    results = [CNASeekPipeline(get_preset_config(n_jobs=jobs)).run(loaded) for jobs in (1, 2)]
    serial, parallel = results
    assert serial.known_normal_cells == ["verified"]
    assert serial.reference_mode == "normal_cells"
    np.testing.assert_array_equal(serial.clustering.normal_cells, np.arange(len(names)) == 0)
    assert len(masks) == len(results)
    for result, mask in zip(results, masks):
        assert mask is result.cn.callable_mask
        assert not mask[12]
        assert result.cn.clone_ploidy["normal"] == 2.0
        assert result.cn.clone_ploidy["clone1"] == pytest.approx(4.0)
        assert result.cn.clone_ploidy_ambiguous["clone1"]
    assert serial.segments == parallel.segments
    assert serial.cn.clone_ploidy == parallel.cn.clone_ploidy
    assert serial.cn.clone_ploidy_ambiguous == parallel.cn.clone_ploidy_ambiguous
    for attr in ("cell_hap1", "cell_hap2", "clone_hap1", "clone_hap2", "callable_mask"):
        np.testing.assert_array_equal(getattr(serial.cn, attr), getattr(parallel.cn, attr), strict=True)

    disabled = CNASeekPipeline(get_preset_config(auto_resolve_flat_wgd=False)).run(loaded)
    assert disabled.cn.clone_ploidy["clone1"] == pytest.approx(2.0)
