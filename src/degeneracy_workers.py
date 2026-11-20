"""Evaluate independent finite-difference geometries on GPUs within one allocation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, ExitStack
from multiprocessing import get_context
import os

from .degeneracy_3d import Experiment, hardware


def _open_worker(case, signature, device):
    global _experiment
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ["MADMAX_SBP_CUDA_DEVICE"] = "0"
    _experiment = Experiment(case).open()
    hardware()
    if _experiment.signature != signature:
        raise ValueError("GPU workers loaded different experimental inputs")


def _solve_chunk(trials):
    return [_experiment.solve(u) for u in trials]


@contextmanager
def gradient_workers(experiment, count):
    """Use the existing main GPU plus one independent native solver per extra GPU."""
    if count < 1:
        raise ValueError("The number of GPUs must be positive")
    if count == 1:
        yield
        return
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = mask.split(",") if mask else list(map(str, range(count)))
    if len(set(devices[:count])) != count or os.environ.get("MADMAX_SBP_CUDA_DEVICE", "0") != "0":
        raise ValueError("Select an allocation with enough visible devices and main CUDA device 0")
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"), initializer=_open_worker,
            initargs=(experiment.name, experiment.signature, device))) for device in devices[1:count]]

        def solve_many(trials):
            futures = [worker.submit(_solve_chunk, trials[i::count]) for i, worker in enumerate(workers, 1)]
            result = [None]*len(trials)
            result[::count] = [experiment.solve(u) for u in trials[::count]]
            for i, future in enumerate(futures, 1):
                result[i::count] = future.result()
            return result

        experiment.solve_many = solve_many
        try:
            yield
        finally:
            del experiment.solve_many
