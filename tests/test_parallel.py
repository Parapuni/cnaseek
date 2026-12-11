"""Process execution, order preservation, and serial/parallel scientific parity."""

from functools import partial
import json
import os
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from cnaseek import CNASeekInput, CNASeekPipeline, get_preset_config
from cnaseek import _parallel, cli, cn_caller, pipeline, segmentation
from cnaseek.clustering import ClusteringOutput
from cnaseek.io import bam_io
from cnaseek.io.hcbench_export import export_result_for_hcbench
from cnaseek.io.matrix_io import save_matrix_dir


def _invoke_with_pid(worker_fn, item):
    return os.getpid(), worker_fn(item)


def _delay_first_invalid_alignment(worker_fn, first, second, marker, path):
    if path == first:
        deadline = time.monotonic() + 20
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("The second invalid alignment did not finish")
            time.sleep(0.01)
        time.sleep(0.2)
    try:
        return worker_fn(path)
    finally:
        if path == second:
            marker.touch()


@pytest.fixture
def worker_pids(monkeypatch):
    observed = {}
    monkeypatch.setattr(_parallel, "available_cpus", lambda: 2)

    def observe(stage, items, worker_fn, **kwargs):
        pids = observed.setdefault(stage, [])
        for ordinal, (pid, result) in _parallel.run_bounded_pool(
            stage, items, partial(_invoke_with_pid, worker_fn), **kwargs,
        ):
            pids.append(pid)
            yield ordinal, result

    for module in (segmentation, cn_caller, bam_io):
        monkeypatch.setattr(module, "run_bounded_pool", observe)
    return observed


def _assert_csv_parity(serial_dir, parallel_dir):
    serial = {file.name: file.read_bytes() for file in serial_dir.glob("*.csv")}
    parallel = {file.name: file.read_bytes() for file in parallel_dir.glob("*.csv")}
    assert len(serial) == 9
    assert parallel == serial


@pytest.fixture
def mirrored_input():
    regions = [f"{chrom}:{i * 100_000 + 1}-{(i + 1) * 100_000}"
               for chrom in ("chr21", "chr22", "chr20") for i in range(80)]
    labels = np.repeat([0, 1, 2], [4, 7, 6])
    clones = ["normal", "clone1", "clone2"]
    normal_cells = labels == 0
    normal_cells[4] = True
    clustering = ClusteringOutput(
        clone_ids=np.array(clones)[labels], clone_int=labels, unique_clones=clones,
        normal_cells=normal_cells, normal_clones={"normal": True}, selected_k=3,
        cell_confidence=np.ones(labels.size),
    )

    hap1 = np.ones((len(regions), labels.size), dtype=int)
    hap2 = np.ones_like(hap1)
    hap1[15:49, labels == 1] = 2
    hap2[15:49, labels == 2] = 2
    hap1[103:108, labels == 1] = hap2[103:108, labels == 1] = 0
    hap1[175:185, 4] = 0
    return regions, hap1, hap2, clustering


@pytest.mark.parametrize("preset,mask_bin", [("Full_v2", False), ("Full_v2", True), ("+M1+M2", True)])
def test_pipeline_parallel_parity(preset, mask_bin, mirrored_input, worker_pids, monkeypatch, tmp_path):
    regions, hap1, hap2, clustering = mirrored_input
    # Keep the clone assignments fixed to exercise the normal-flagged tumor cell deterministically.
    monkeypatch.setattr(pipeline, "cluster_cells_m1", lambda **kwargs: clustering)
    raw = 300 * (hap1 + hap2)
    allele_a, allele_b = 120 * hap1, 120 * hap2
    reference = np.full(len(regions), 600)
    if mask_bin:
        raw[180] = allele_a[180] = allele_b[180] = reference[180] = 0
    data = CNASeekInput(
        regions=regions, cell_names=[f"cell_{i}" for i in range(raw.shape[1])],
        rdr=CNASeekPipeline.compute_rdr_from_counts(raw, reference),
        block_A=allele_a, block_B=allele_b, block_to_bin=np.arange(len(regions)),
        raw_counts=raw, normal_ref_counts=reference,
    )

    scans = []
    original_scan = cn_caller.scan_cells_private_cnas

    def track_mask(*args, **kwargs):
        scans.append(args[12])
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(cn_caller, "scan_cells_private_cnas", track_mask)
    monkeypatch.setattr(pipeline, "scan_cells_private_cnas", track_mask)
    serial = CNASeekPipeline(get_preset_config(preset, n_jobs=1)).run(data)
    assert worker_pids == {}
    parallel = CNASeekPipeline(get_preset_config(preset, n_jobs=2)).run(data)

    # Two tumor clones span three chromosomes. Thirteen cells make four private-scan chunks.
    assert {stage: len(pids) for stage, pids in worker_pids.items()} == {
        "M2 segmentation": 6, "M2b private scan": 4,
    }
    assert all(pid != os.getpid() for pids in worker_pids.values() for pid in pids)
    assert parallel.segments == serial.segments
    assert list(dict.fromkeys(segment.chrom for segment in parallel.segments)) == ["chr21", "chr22", "chr20"]
    np.testing.assert_array_equal(parallel.clustering.clone_ids, serial.clustering.clone_ids)
    for name in ("cell_hap1", "cell_hap2", "clone_hap1", "clone_hap2"):
        np.testing.assert_array_equal(getattr(parallel.cn, name), getattr(serial.cn, name), strict=True)
    for name in ("clone_segments_df", "mirrored_clones_df"):
        pd.testing.assert_frame_equal(getattr(parallel.classification, name), getattr(serial.classification, name),
                                      check_exact=True)

    cn = parallel.cn
    assert not parallel.classification.mirrored_clones_df.empty
    assert np.all((cn.clone_hap1 + cn.clone_hap2)[103:108, 1] == 0)
    assert cn.cell_hap1[177, 4] + cn.cell_hap2[177, 4] == 1
    assert cn.clone_hap1[177, 1] + cn.clone_hap2[177, 1] == 2
    if mask_bin:
        assert not cn.callable_mask[180]
        assert scans[0] is serial.cn.callable_mask and scans[1] is cn.callable_mask
        assert (cn.cell_hap1[180, 4], cn.cell_hap2[180, 4]) == (cn.clone_hap1[180, 1], cn.clone_hap2[180, 1])
    else:
        assert scans == [None, None]

    export_result_for_hcbench(serial, tmp_path / "serial")
    export_result_for_hcbench(parallel, tmp_path / "parallel")
    _assert_csv_parity(tmp_path / "serial", tmp_path / "parallel")


def test_small_workloads_stay_serial(worker_pids):
    cfg = get_preset_config(n_jobs=2)
    rdr = np.ones((12, 7))
    bin_A = bin_B = 15 * rdr
    labels = np.zeros(7, dtype=int)
    profile = np.ones((12, 1), dtype=int)
    bins = pd.DataFrame({"chrom": ["chr21"] * 12})
    assert segmentation.segment_genome_m2(rdr, bin_A, bin_B, labels, 1, np.array([False]), bins, cfg)
    cn_caller.scan_cells_private_cnas(rdr, bin_A, bin_B, profile, profile, labels, ["clone1"], {},
                                    {"clone1": 2.0}, bins, cn_caller._build_state_table(cfg.max_cn), cfg)
    assert worker_pids == {}


def test_pipeline_preserves_tracing_on_failure(monkeypatch):
    def fail(_self, _data):
        raise ValueError("invalid input")

    monkeypatch.setattr(CNASeekPipeline, "_run", fail)
    assert not tracemalloc.is_tracing()
    with pytest.raises(ValueError, match="invalid input"):
        CNASeekPipeline().run(None)
    assert not tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="invalid input"):
            CNASeekPipeline().run(None)
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


@pytest.fixture
def sam_manifest(tmp_path):
    names = ["zeta", "middle", "alpha", "beta", "delta"]
    paths = [tmp_path / f"{name}.sam" for name in names]
    for i, path in enumerate(paths):
        chroms = ["chr22", "chr21"] if i % 2 else ["chr21", "chr22"]
        path.write_text(
            "".join(f"@SQ\tSN:{chrom}\tLN:25\n" for chrom in chroms)
            + "".join(f"read{j}\t0\t{chrom}\t{pos}\t60\t1M\t*\t0\t0\t{base}\tI\n"
                      for chrom in chroms for pos in (2, 12, 22) for j, base in enumerate("A" * (i + 1) + "G")),
            encoding="utf-8",
        )
    manifest = tmp_path / "cells.tsv"
    manifest.write_text("cell_id\tpath\n" + "".join(f"{name}\t{path.name}\n" for name, path in zip(names, paths)),
                        encoding="utf-8")
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tdonor\n"
        + "".join(f"{chrom}\t{pos}\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
                  for chrom in ("chr21", "chr22") for pos in (2, 12, 22)),
        encoding="utf-8",
    )
    options = dict(bin_size=10, block_size=5, contig_lengths={"chr21": 25, "chr22": 25}, normal_cells=["zeta"])
    return manifest, vcf, paths, options


def _assert_input_parity(serial, parallel):
    for name in ("cell_names", "regions", "block_regions"):
        assert getattr(serial, name) == getattr(parallel, name)
    for name in ("raw_counts", "block_A", "block_B", "rdr", "normal_ref_counts", "block_to_bin"):
        np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name), strict=True)


@pytest.mark.parametrize("source", ["manifest", "directory"])
def test_bam_parallel_parity(source, sam_manifest, worker_pids):
    manifest, vcf, paths, options = sam_manifest
    if source == "directory":
        extract, path = bam_io.extract_from_bam_dir, manifest.parent
        expected = sorted(file.stem for file in paths)
    else:
        extract, path = bam_io.extract_from_bam_manifest, manifest
        expected = [file.stem for file in paths]
    serial = extract(path, vcf, n_jobs=1, **options)
    assert worker_pids == {}
    parallel = extract(path, vcf, n_jobs=2, **options)
    _assert_input_parity(serial, parallel)
    assert parallel.cell_names == expected
    assert len(worker_pids["BAM extraction"]) == len(paths) - 1
    assert all(pid != os.getpid() for pid in worker_pids["BAM extraction"])


@pytest.mark.parametrize("first_error", ["@SQ length mismatch", "out-of-order alignment"])
def test_bam_parallel_error_order(first_error, sam_manifest, worker_pids, monkeypatch, tmp_path):
    manifest, vcf, paths, options = sam_manifest
    bad_header, bad_order = paths[1:3] if first_error.startswith("@SQ") else paths[2:0:-1]
    text = bad_header.read_text(encoding="utf-8").replace("LN:25", "LN:24", 1)
    bad_header.write_text(text, encoding="utf-8")
    with bad_order.open("a", encoding="utf-8") as stream:
        last_chrom = "chr21" if bad_order == paths[1] else "chr22"
        stream.write(f"low_mapq\t0\t{last_chrom}\t1\t1\t1M\t*\t0\t0\tA\tI\n")
    marker = tmp_path / "later-error"
    observe = bam_io.run_bounded_pool

    def delay(stage, items, worker_fn, **kwargs):
        delayed_worker = partial(_delay_first_invalid_alignment, worker_fn, paths[1], paths[2], marker)
        return observe(stage, items, delayed_worker, **kwargs)

    monkeypatch.setattr(bam_io, "run_bounded_pool", delay)

    messages = []
    for n_jobs in (1, 2):
        with pytest.raises(ValueError, match=first_error) as caught:
            bam_io.extract_from_bam_manifest(manifest, vcf, n_jobs=n_jobs, **options)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]
    assert str(paths[1]) in messages[1]
    assert "BAM extraction" in worker_pids
    assert marker.exists()


def test_custom_alignment_backend_stays_serial(sam_manifest, worker_pids):
    class LocalBackend(bam_io.PureSamBackend):
        def read_header(self, path):
            assert os.getpid() == parent
            return super().read_header(path)

    parent = os.getpid()
    manifest, vcf, _, options = sam_manifest
    backend = LocalBackend()
    serial = bam_io.extract_from_bam_manifest(manifest, vcf, n_jobs=1, backend=backend, **options)
    requested_parallel = bam_io.extract_from_bam_manifest(manifest, vcf, n_jobs=2, backend=backend, **options)
    _assert_input_parity(serial, requested_parallel)
    assert worker_pids == {}


@pytest.mark.parametrize("n_jobs", [False, True, 0, -1, 1.0, "2"])
def test_n_jobs_validation(n_jobs, sam_manifest):
    manifest, vcf, _, options = sam_manifest
    with pytest.raises(ValueError, match="^n_jobs must be a positive integer$"):
        get_preset_config(n_jobs=n_jobs)
    with pytest.raises(ValueError, match="^n_jobs must be a positive integer$"):
        bam_io.extract_from_bam_manifest(manifest, vcf, n_jobs=n_jobs, **options)


@pytest.mark.parametrize("command", ["demo", "call"])
def test_cli_threads_parity(command, tmp_path):
    args = [command]
    if command == "call":
        data, _ = cli._demo_data()
        matrix_dir = tmp_path / "matrices"
        save_matrix_dir(data, matrix_dir)
        args.extend(["--matrix-dir", str(matrix_dir)])

    for n_jobs in (1, 2):
        outdir = tmp_path / str(n_jobs)
        run = subprocess.run(
            [sys.executable, "-m", "cnaseek.cli", *args, "--threads", str(n_jobs), "--outdir", str(outdir)],
            capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
        assert run.returncode == 0, run.stderr
        metadata = json.loads((outdir / "run_metadata.json").read_text(encoding="utf-8"))
        assert metadata["config"]["n_jobs"] == n_jobs
    _assert_csv_parity(tmp_path / "1", tmp_path / "2")


@pytest.mark.parametrize("value", ["0", "-1"])
@pytest.mark.parametrize("args", [["demo"], ["call", "--matrix-dir", "unused"]])
def test_cli_rejects_invalid_threads(args, value):
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--outdir", "unused", "--threads", value])
    assert error.value.code == 2
