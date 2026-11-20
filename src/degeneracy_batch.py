"""Schedule independent diagnostic starts on each GPU of an exclusive Maxwell node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback

import numpy as np
from .degeneracy_3d import CASE_NAMES, Experiment, WORK, save_json


def make_plan(path, local):
    if local:
        tasks = [["local", case, ref] for ref in ("fit", "nominal") for case in CASE_NAMES]
    else:
        from .degeneracy_profiles import geometry_inequalities, profile_definition
        tasks = []
        for case in CASE_NAMES:
            e = Experiment(case).open()
            A, b = geometry_inequalities(e)
            with np.load(e.out/"local_fit.npz") as archive:
                assert str(archive["signature"]) == e.signature
                for kind in ("disk", "weak", "boost"):
                    _, _, targets = profile_definition(e, kind, archive, A, b)
                    for i in range(len(targets)):
                        for start in ("fit", "peer"):
                            tasks.append(["profile", case, kind, str(i), start])
    save_json(path, tasks)
    print(len(tasks), "tasks", flush=True)


def result_path(task):
    _, name, kind, index, start = task
    return WORK/name/f"{kind}_{index}_{start}.json"


def finished(path, signature):
    if not path.is_file():
        return False
    return json.loads(path.read_text())["signature"] == signature


def remaining_plan(source, output):
    """Build a direct array after an interrupted pool, including unfinished optimizations."""
    signatures = {}
    pending = []
    for task in json.loads(Path(source).read_text()):
        action, case, *args = task
        if action != "profile":
            raise ValueError("Use the original finite profile plan")
        if case not in signatures:
            with np.load(WORK/case/"local_fit.npz") as a:
                signatures[case] = a["signature"].item()
        path = result_path(task)
        previous = json.loads(path.read_text()) if path.is_file() else {}
        if previous.get("signature") != signatures[case]:
            pending.append(task)
        elif not (previous["converged"] and previous["feasible"]):
            pending.append(["resume", case, *args])
    save_json(output, pending)
    print(len(pending), "tasks remaining", flush=True)


def run_case(tasks, case):
    from .degeneracy_profiles import run_profile
    ordered = [task for task in tasks if task[1] == case]
    seed = hashlib.sha256((socket.gethostname()+os.environ.get("CUDA_VISIBLE_DEVICES", "")).encode()).digest()
    np.random.default_rng(int.from_bytes(seed[:4], "big")).shuffle(ordered)
    experiment = None
    with np.load(WORK/case/"local_fit.npz") as sensitivity:
        signature = sensitivity["signature"].item()
    for task in ordered:
        path = result_path(task)
        if finished(path, signature):
            continue
        claim = path.with_suffix(".claim")
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        try:
            (claim/"owner").write_text(os.environ.get("SLURM_JOB_ID", socket.gethostname()))
            if finished(path, signature) or path.with_suffix(".error").exists():
                continue
            try:
                if experiment is None:
                    experiment = Experiment(case).open()
                    if experiment.signature != signature:
                        raise ValueError("Recompute local sensitivities for the current fit")
                print("Starting", task, flush=True)
                run_profile(experiment, *task[2:])
            except Exception:
                path.with_suffix(".error").write_text(traceback.format_exc())
                traceback.print_exc()
                if experiment is None:
                    raise
        finally:
            (claim/"owner").unlink(missing_ok=True)
            claim.rmdir()


def dispatch(plan, lanes, pool):
    tasks = json.loads(Path(plan).read_text())
    elem = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else list(map(str, range(lanes)))
    if lanes < 1 or len(devices) < lanes:
        raise ValueError("Request one visible CUDA device per worker")
    if pool:
        def run(device):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[device])
            first = (elem*lanes+device) % len(CASE_NAMES)
            for name in CASE_NAMES[first:] + CASE_NAMES[:first]:
                with np.load(WORK/name/"local_fit.npz") as sensitivity:
                    signature = sensitivity["signature"].item()
                if any(t[1] == name and not finished(result_path(t), signature) for t in tasks):
                    subprocess.run([sys.executable, "-u", "-m", "src.degeneracy_batch", plan,
                                    "--worker-case", name], env=env, check=True)
    else:
        tasks = tasks[elem*lanes:(elem+1)*lanes]
        def run(device):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[device])
            module = "src.degeneracy_results" if tasks[device][0] == "verify" else "src.degeneracy_3d"
            subprocess.run([sys.executable, "-u", "-m", module, *tasks[device]],
                           env=env, check=True)
        lanes = len(tasks)
    with ThreadPoolExecutor(max_workers=lanes) as executor:
        futures = [executor.submit(run, i) for i in range(lanes)]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("--lanes", type=int, default=1)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--write-locals", action="store_true")
    actions.add_argument("--write-profiles", action="store_true")
    actions.add_argument("--write-verification", action="store_true")
    actions.add_argument("--remaining-from", metavar="PROFILE_PLAN",
                         help="write a direct retry array after all previous workers exit")
    actions.add_argument("--pool", action="store_true")
    actions.add_argument("--worker-case", choices=CASE_NAMES)
    args = parser.parse_args()
    if args.remaining_from:
        remaining_plan(args.remaining_from, args.plan)
    elif args.write_verification:
        save_json(args.plan, [["verify", case] for case in CASE_NAMES])
    elif args.write_locals or args.write_profiles:
        make_plan(args.plan, args.write_locals)
    elif args.worker_case:
        run_case(json.loads(Path(args.plan).read_text()), args.worker_case)
    else:
        dispatch(args.plan, args.lanes, args.pool)


if __name__ == "__main__":
    main()
