"""Mirror small RTX result files and update the shared morning review."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overnight_queue import read


ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"complete", "backlog_exhausted"}


def local_time(value):
    return datetime.fromisoformat(value).astimezone().strftime("%H:%M %Z")


def collect(root, remote):
    (root / "mcr").mkdir(parents=True, exist_ok=True)
    # Copy metadata, progress and numerical results; full model checkpoints stay on their training host.
    cmd = ["rsync", "-rtz", "--delay-updates", "--timeout=40", "--prune-empty-dirs",
           "-e", "ssh -o BatchMode=yes -o ConnectTimeout=8",
           "--include=/queue.json", "--include=/status.json", "--include=/receipts/",
           "--include=/receipts/*.json", "--include=/jobs/", "--include=/jobs/*/",
           "--include=/jobs/*/result.json", "--include=/jobs/*/progress.json", "--exclude=*",
           remote.rstrip("/") + "/", str(root / "mcr") + "/"]
    remote_ok = False
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        remote_ok = result.returncode == 0
        if not remote_ok:
            print("RTX sync:", result.stderr[-500:], flush=True)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print("RTX sync:", exc, flush=True)

    statuses = {host: read(root / host / "status.json", {}) for host in ("dgx","mcr")}
    lines = ["# Overnight scroll experiments", "",
        f"Updated {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}. Each queue finishes its current experiment "
        "after accumulating at least 8 hours 15 minutes in successful worker processes. Failed attempts and queue downtime "
        "earn zero credit. The minimum finish time assumes the active run succeeds.", "",
        "| Host | State | Current job | Finished | Failed | Completed experiment time | Current attempt | Earliest finish | Last worker update |",
        "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for host,s in statuses.items():
        if not s:
            lines.append(f"| {host} | Awaiting first status | | | | | | | |")
            continue
        current = s["current_job"] if s["current_job"] is not None else "—"
        elapsed = s["completed_worker_seconds"]/3600
        lines.append(f"| {host} | {s['state']} | {current} | {s['completed']} | {s['failed']} | "
                     f"{elapsed:.2f} h | {s['current_attempt_seconds']/60:.1f} min | "
                     f"{local_time(s['earliest_budget_at'])} | {local_time(s['updated'])} |")
    if not remote_ok:
        lines += ["", "The RTX mirror is showing its last available status. The remote worker runs independently."]
    for name, label in (("plan.md","Experiment plan and commands"),("review.md","Results from completed jobs"),
                        ("reference.md","Reference readers and controls")):
        if (root/name).is_file():
            lines += ["", f"[{label}]({name})"]
    temp = root / ".status.md.tmp"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(root / "status.md")
    return remote_ok and all(s.get("state") in TERMINAL for s in statuses.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"outputs/foundation/overnight_20261121")
    p.add_argument("--remote", default="mcr.local:personal/scrollprize-transformer/outputs/foundation/overnight_20261121/mcr")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    review = Path(__file__).resolve().with_name("overnight_review.py")
    previous = None
    while True:
        finished = collect(args.root, args.remote)
        results = sorted((str(path),path.stat().st_mtime_ns) for path in args.root.glob("*/jobs/*/result.json"))
        if review.is_file() and (args.root/"reference.json").is_file() and (results != previous or finished):
            cmd = [sys.executable, "-IB", str(review), "--root", str(args.root)]
            report = subprocess.run(cmd, timeout=120)
            if report.returncode == 0:
                previous = results
                if finished:
                    collect(args.root, args.remote)
        if args.once or finished:
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
