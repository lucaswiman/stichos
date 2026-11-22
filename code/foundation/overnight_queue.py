"""Run distinct scroll experiments until completed workers cover the requested duration."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc)


def write(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def result_hash(directory, job):
    path = directory / "jobs" / f"{job:04d}" / "result.json"
    if not path.is_file():
        return None
    blob = path.read_bytes()
    try:
        result = json.loads(blob)
    except (ValueError, UnicodeError):
        return None
    if not isinstance(result, dict):
        return None
    identity = result.get("identity", {})
    if result.get("job", identity.get("job")) != job or result.get("smoke") or identity.get("pilot_steps"):
        return None
    return hashlib.sha256(blob).hexdigest()


def gpu_snapshot():
    try:
        run = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
        fields = run.stdout.strip().split(", ")
        if run.returncode == 0 and len(fields) == 3:
            return dict(name=fields[0], utilization_percent=int(fields[1]), temperature_c=int(fields[2]))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def run_queue(args):
    out, worker = args.out.resolve(), args.worker.resolve()
    for name in ("receipts", "logs"):
        (out / name).mkdir(parents=True, exist_ok=True)
    lock = (out / ".queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    budget = args.hours * 3600
    config = dict(host=socket.gethostname(), worker=worker.name, max_jobs=args.max_jobs, budget_seconds=budget,
                  worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest())
    plan = read(out / "queue.json")
    if plan is None:
        plan = config | dict(started=now().isoformat())
        write(out / "queue.json", plan)
    elif any(plan.get(k) != v for k, v in config.items()):
        raise ValueError("The current worker or requested schedule differs from this queue's recorded plan")
    successful = failed = 0
    completed_seconds = 0.
    gpu = None

    def update(stage, job=None, elapsed=0., attempt=None):
        remaining = max(0., budget - completed_seconds - elapsed)
        stamp = now()
        write(out / "status.json", dict(host=plan["host"], state=stage, started=plan["started"],
              updated=stamp.isoformat(), current_job=job, attempt=attempt, completed=successful, failed=failed,
              current_attempt_seconds=round(elapsed, 1), completed_worker_seconds=round(completed_seconds, 1),
              budget_seconds=budget, max_jobs=plan["max_jobs"], gpu=gpu,
              earliest_budget_at=(stamp + timedelta(seconds=remaining)).isoformat()))

    for job in range(args.max_jobs):
        receipt = out / "receipts" / f"{job:04d}.json"
        entry = read(receipt, {})
        if entry.get("state") == "complete":
            if result_hash(out, job) != entry["result_sha256"]:
                raise ValueError(f"Completed result {job} failed its integrity check")
            successful += 1
            completed_seconds += entry["credited_seconds"]
        elif entry.get("state") == "failed":
            failed += 1
        else:
            # A worker may have committed its result just before the queue service restarted.
            # Credit only the duration already witnessed by this supervisor.
            checksum = result_hash(out, job)
            if checksum:
                elapsed = entry.get("observed_seconds", 0.)
                write(receipt, dict(state="complete", job=job, recovered=True, credited_seconds=elapsed,
                                    result_sha256=checksum, ended=now().isoformat()))
                successful += 1
                completed_seconds += elapsed
            else:
                failures = entry.get("worker_failures", 0)
                while failures < 2:
                    attempt = entry.get("attempt", 0) + 1
                    log = out / "logs" / f"{job:04d}-{attempt}.log"
                    entry = dict(job=job, attempt=attempt, worker_failures=failures,
                                 state="running", started=now().isoformat(), observed_seconds=0.)
                    write(receipt, entry)
                    t0 = time.monotonic()
                    with log.open("ab") as capture:
                        command = [sys.executable, "-IBu", str(worker), "--job", str(job), "--out", str(out)]
                        with subprocess.Popen(command, stdout=capture, stderr=subprocess.STDOUT) as child:
                            while True:
                                gpu = gpu_snapshot()
                                elapsed = time.monotonic() - t0
                                entry["observed_seconds"] = round(elapsed, 2)
                                write(receipt, entry)
                                update("running", job, elapsed, attempt)
                                try:
                                    code = child.wait(timeout=30)
                                    break
                                except subprocess.TimeoutExpired:
                                    pass
                    elapsed = time.monotonic() - t0
                    checksum = result_hash(out, job) if code == 0 else None
                    if checksum:
                        successful += 1
                        completed_seconds += elapsed
                        entry.update(state="complete", credited_seconds=elapsed, result_sha256=checksum,
                                     ended=now().isoformat(), returncode=code)
                        write(receipt, entry)
                        break
                    failures += 1
                    entry.update(worker_failures=failures, ended=now().isoformat(), returncode=code,
                                 state="retry" if failures < 2 else "failed")
                    write(receipt, entry)
                    if failures == 2:
                        failed += 1
        if completed_seconds >= budget:
            update("complete")
            return
    update("backlog_exhausted")
    raise RuntimeError("The configured backlog finished before the requested successful worker time")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--hours", type=float, default=8.25)
    p.add_argument("--max-jobs", type=int, required=True)
    args = p.parse_args()
    if not (args.hours > 0 and args.max_jobs > 0):
        p.error("A positive budget and backlog are required")
    run_queue(args)
