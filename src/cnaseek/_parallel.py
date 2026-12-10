"""Shared process-pool policy for independent CNASeek work units."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
import sys


def validate_n_jobs(n_jobs: int) -> int:
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    return n_jobs


def available_cpus() -> int:
    if sys.platform == "linux" and hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def effective_workers(n_jobs: int, n_tasks: int) -> int:
    return min(validate_n_jobs(n_jobs), max(0, n_tasks), available_cpus())


def mp_context():
    if os.name == "posix":
        try:
            return multiprocessing.get_context("forkserver")
        except ValueError:
            pass
    return multiprocessing.get_context("spawn")


def limit_worker_threads() -> None:
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(limits=1)


class _TaskFailed(Exception):
    """Distinguish worker function errors from executor and serialization errors."""


def _run_task(worker_fn, item):
    try:
        return worker_fn(item)
    except Exception as error:
        raise _TaskFailed(error) from error


def run_bounded_pool(stage, items_iter, worker_fn, *, max_workers, initializer=None,
                     initargs=(), max_in_flight=None):
    """Yield (input ordinal, result) pairs as batches finish, with bounded submission.

    On error, stop feeding the pool and check all earlier outstanding tasks before
    propagating the first failure in input order.
    """
    window = max_in_flight or 2 * max_workers
    if window < 1:
        raise ValueError("max_in_flight must be positive")
    items = enumerate(items_iter)
    executor = None
    in_flight = {}
    try:
        executor = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context(),
                                       initializer=initializer, initargs=initargs)
        while True:
            for ordinal, item in items:
                in_flight[executor.submit(_run_task, worker_fn, item)] = ordinal
                if len(in_flight) == window:
                    break
            if not in_flight:
                break

            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=in_flight.__getitem__):
                ordinal = in_flight.pop(future)
                try:
                    result = future.result()
                except Exception:
                    for pending, index in in_flight.items():
                        if index > ordinal:
                            pending.cancel()
                    for pending, index in sorted(in_flight.items(), key=lambda entry: entry[1]):
                        if index >= ordinal:
                            break
                        pending.result()
                    raise
                yield ordinal, result
    except _TaskFailed as failure:
        raise failure.args[0] from failure.__cause__
    except Exception as error:
        raise RuntimeError(f"{stage} parallel execution failed (retry with --threads 1): {error}") from error
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
