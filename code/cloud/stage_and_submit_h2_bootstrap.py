"""Stage data locally, run local smoke verification, build/upload, and submit AWS Experiment #1
(Multi-Scroll Ancient Greek-Prior Bootstrapping across PHerc0139/0172/0211/0343) to AWS Batch us-east-2.

Usage:
  python code/cloud/stage_and_submit_h2_bootstrap.py --pack          # Pack local staging directory (~2.5 GB)
  python code/cloud/stage_and_submit_h2_bootstrap.py --smoke-local   # Verify full script end-to-end locally first
  python code/cloud/stage_and_submit_h2_bootstrap.py --upload-submit # Upload tmp/ to S3, CodeBuild image, submit Batch job
  python code/cloud/stage_and_submit_h2_bootstrap.py --status JOBID  # Check Batch status & recent CloudWatch logs
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("code/foundation", "code/cloud"):
    sys.path.insert(0, str(ROOT / p))

BUCKET = "scrollprize-ml-683642083856-use2"
REGION = "us-east-2"
PROFILE = "agent-workspace"
ACCOUNT = "683642083856"
S3_PREFIX = "tmp/h2_bootstrap"
STAGE_DIR = ROOT / "outputs/cloud_staging/h2_bootstrap"
LOG_GROUP = "/aws/batch/scrollprize"


def pack_staging_data():
    """Pack balanced 4 unlabeled scrolls + stratified donor replay + locked eval sets into STAGE_DIR/data/."""
    from locked_eval import load_pherc1447_locked
    from resunet_384_wholeletter import load_all_donor_tiles_with_bare
    from wide_dense_adapt import load_supervised_studio_tiles
    from wide_dense_converge import split_train_val_tiles
    from wide_dense_pretrain import TRAIN_SCROLLS

    data_dir = STAGE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Packing AWS Experiment #1 staging data into {data_dir} ===", flush=True)

    # 1) Copy checkpoints (scratch_eq_s0_ema.pt + LetterSeg v1 foldA/foldB)
    import shutil
    for src, name in (
        (ROOT / "outputs/foundation/h1_surface_ssl_gate/scratch_eq_s0_ema.pt", "scratch_eq_s0_ema.pt"),
        (ROOT / "outputs/letterseg/foldA.pt", "foldA.pt"),
        (ROOT / "outputs/letterseg/foldB.pt", "foldB.pt"),
    ):
        dst = data_dir / name
        if not dst.exists():
            shutil.copy2(src, dst)
        print(f"  ckpt {name}: {dst.stat().st_size/1e6:.1f} MB", flush=True)

    # 2) Pack balanced 4 unlabeled Herculaneum scrolls (max 4096x4096 highest-valid crop for huge canvases -> ~10-16 cm^2 each)
    scroll_specs = [
        ("PHerc0139", ROOT / "data/pherc0139_w034/ct96.npy", ROOT / "data/pherc0139_w034/valid96.npy", 4096),
        ("PHerc0172", ROOT / "data/pherc0172_seg4/ct96.npy", ROOT / "data/pherc0172_seg4/valid96.npy", 4096),
        ("PHerc0211", ROOT / "data/pherc0211_lines123/ct96.npy", ROOT / "data/pherc0211_lines123/valid96.npy", None),
        ("PHerc0343", ROOT / "data/pherc0343_w047/ct96.npy", ROOT / "data/pherc0343_w047/valid96.npy", None),
    ]
    for sname, ct_fp, va_fp, max_side in scroll_specs:
        out_fp = data_dir / f"unlabeled_{sname}.npz"
        if out_fp.exists():
            print(f"  exists {out_fp.name}: {out_fp.stat().st_size/1e6:.1f} MB", flush=True)
            continue
        ct = np.load(ct_fp, mmap_mode="r")  # (H, W, 16) uint8
        va = (np.load(va_fp) > 0) if va_fp.exists() else (np.asarray(ct[:, :, 7]) > 5)
        h, w, _ = ct.shape
        if max_side is not None and (h > max_side or w > max_side):
            ch, cw = min(h, max_side), min(w, max_side)
            best_s, by0, bx0 = -1.0, (h - ch) // 2, (w - cw) // 2
            for y0 in range(0, h - ch + 1, 512):
                for x0 in range(0, w - cw + 1, 512):
                    s = float(va[y0 : y0 + ch : 8, x0 : x0 + cw : 8].mean())
                    if s > best_s:
                        best_s, by0, bx0 = s, y0, x0
            ct_sub = np.ascontiguousarray(np.asarray(ct[by0 : by0 + ch, bx0 : bx0 + cw], dtype=np.uint8).transpose(2, 0, 1))
            va_sub = np.ascontiguousarray(va[by0 : by0 + ch, bx0 : bx0 + cw])
        else:
            ct_sub = np.ascontiguousarray(np.asarray(ct, dtype=np.uint8).transpose(2, 0, 1))
            va_sub = np.ascontiguousarray(va)
        np.savez(out_fp, ct=ct_sub, valid=va_sub)
        print(f"  packed {out_fp.name}: shape={ct_sub.shape} valid={va_sub.mean():.2f} ({out_fp.stat().st_size/1e6:.1f} MB)", flush=True)

    # 3) Pack stratified donor training bank (600 tiles: 300 PHerc0814 + 300 PHerc0009B, keeping all pure-bare tiles -> ~2.5 GB raw, fast S3!)
    don_fp = data_dir / "donor_train.npz"
    if not don_fp.exists():
        donor_all = load_all_donor_tiles_with_bare(TRAIN_SCROLLS)
        donor_tr, _ = split_train_val_tiles(donor_all)
        rng = np.random.default_rng(42)
        keep = []
        for sc in sorted(TRAIN_SCROLLS):
            bare = [it for it in donor_tr if it["scroll"] == sc and it["is_bare"]]
            mix = [it for it in donor_tr if it["scroll"] == sc and not it["is_bare"]]
            rng.shuffle(mix)
            keep.extend(bare)
            keep.extend(mix[: max(0, 300 - len(bare))])
        np.savez(
            don_fp,
            ct=np.stack([it["ct"] for it in keep]),
            mask=np.stack([it["mask"] for it in keep]),
            scroll=np.array([it["scroll"] for it in keep]),
            is_bare=np.array([it["is_bare"] for it in keep], dtype=bool),
        )
    print(f"  packed {don_fp.name}: {don_fp.stat().st_size/1e6:.1f} MB", flush=True)

    # 4) Pack locked never-touched eval sets (PHerc0841 48 tiles + PHerc1447 w058 & w060)
    e841_fp = data_dir / "eval_0841.npz"
    if not e841_fp.exists():
        e841 = load_supervised_studio_tiles(("PHerc0841",), max_tiles_per_scroll=48, seed=99)
        np.savez(e841_fp, ct=np.stack([it["ct"] for it in e841]), mask=np.stack([it["mask"] for it in e841]))
    print(f"  packed {e841_fp.name}: {e841_fp.stat().st_size/1e6:.1f} MB", flush=True)

    for wn in ("w058", "w060"):
        ew_fp = data_dir / f"eval_1447_{wn}.npz"
        if not ew_fp.exists():
            w = load_pherc1447_locked(wn)
            np.savez(ew_fp, ct=w["ct"], ink=w["ink"], mask=w["mask"])
        print(f"  packed {ew_fp.name}: {ew_fp.stat().st_size/1e6:.1f} MB", flush=True)

    tot_mb = sum(f.stat().st_size for f in data_dir.iterdir() if f.is_file()) / 1e6
    print(f"Total staged payload: {tot_mb:.1f} MB ({tot_mb/1024:.2f} GB)", flush=True)


def run_local_smoke():
    cmd = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "code/cloud/h2_multiscroll_bootstrap_job.py"),
        "--work-dir", str(STAGE_DIR),
        "--smoke",
        "--batch", "16",
    ]
    print("Running local smoke test:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def upload_build_and_submit(steps=4000, timeout_sec=28800):
    import boto3
    from setup_aws_batch import build_and_push_image

    s = boto3.Session(profile_name=PROFILE, region_name=REGION)
    s3 = s.client("s3")
    batch = s.client("batch")
    data_dir = STAGE_DIR / "data"

    print(f"\n=== Uploading staged data to s3://{BUCKET}/{S3_PREFIX}/data/ ===", flush=True)
    for fp in sorted(data_dir.iterdir()):
        if not fp.is_file():
            continue
        key = f"{S3_PREFIX}/data/{fp.name}"
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if head["ContentLength"] == fp.stat().st_size:
                print(f"  [S3 SKIP] {key} (already uploaded, {fp.stat().st_size/1e6:.1f} MB)", flush=True)
                continue
        except Exception:
            pass
        t0 = time.monotonic()
        s3.upload_file(str(fp), BUCKET, key)
        dt = max(time.monotonic() - t0, 1e-3)
        print(f"  [S3 UP]   {key} ({fp.stat().st_size/1e6:.1f} MB in {dt:.1f}s, {fp.stat().st_size/1e6/dt:.1f} MB/s)", flush=True)

    print("\n=== Rebuilding x86_64 Docker image via CodeBuild (us-east-2) ===", flush=True)
    build_and_push_image(s)

    ecr_uri = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/scrollprize-gpu:latest"
    job_role = f"arn:aws:iam::{ACCOUNT}:role/scrollprize-batch-job-role"
    jd_name = "scrollprize-h2-bootstrap"
    batch.register_job_definition(
        jobDefinitionName=jd_name,
        type="container",
        timeout={"attemptDurationSeconds": timeout_sec},
        retryStrategy={"attempts": 1},
        containerProperties={
            "image": ecr_uri,
            "jobRoleArn": job_role,
            "resourceRequirements": [
                {"type": "VCPU", "value": "8"},
                {"type": "MEMORY", "value": "28000"},
                {"type": "GPU", "value": "1"},
            ],
            "command": [
                "code/cloud/h2_multiscroll_bootstrap_job.py",
                "--bucket", BUCKET,
                "--s3-prefix", S3_PREFIX,
                "--region", REGION,
                "--steps", str(steps),
                "--batch", "32",
            ],
            "linuxParameters": {"sharedMemorySize": 8192},
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {"awslogs-group": LOG_GROUP, "awslogs-region": REGION, "awslogs-stream-prefix": "h2-bootstrap"},
            },
        },
    )
    print(f"Registered job definition {jd_name} (timeout={timeout_sec}s = {timeout_sec/3600:.1f}h)", flush=True)

    jid = batch.submit_job(
        jobName=f"h2-multiscroll-bootstrap-{time.strftime('%Y%m%d-%H%M')}",
        jobQueue="scrollprize-train-q",
        jobDefinition=jd_name,
    )["jobId"]
    print(f"SUBMITTED AWS BATCH JOB: {jid}", flush=True)
    (STAGE_DIR / "last_job_id.txt").write_text(jid + "\n")
    return jid


def check_status(jid):
    import boto3
    s = boto3.Session(profile_name=PROFILE, region_name=REGION)
    j = s.client("batch").describe_jobs(jobs=[jid])["jobs"][0]
    print(f"Job {jid}: status={j['status']} reason={j.get('statusReason','')}", flush=True)
    ls = j.get("container", {}).get("logStreamName")
    if ls:
        ev = s.client("logs").get_log_events(logGroupName=LOG_GROUP, logStreamName=ls, limit=80, startFromHead=False)["events"]
        print(f"--- Last {len(ev)} CloudWatch log lines ({ls}) ---")
        for e in ev:
            print(e["message"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--smoke-local", action="store_true")
    p.add_argument("--upload-submit", action="store_true")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--timeout", type=int, default=28800, help="Safety timeout seconds (default 8h)")
    p.add_argument("--status", default="")
    args = p.parse_args()

    if args.pack:
        pack_staging_data()
    if args.smoke_local:
        run_local_smoke()
    if args.upload_submit:
        upload_build_and_submit(steps=args.steps, timeout_sec=args.timeout)
    if args.status:
        check_status(args.status)


if __name__ == "__main__":
    main()
