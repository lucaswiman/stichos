"""Stage local unlabeled supplemental shards, verify locally, build x86_64 Docker via CodeBuild,
run a 3-min AWS g6e.xlarge L40S benchmark/smoke check, and submit the full 20k-step 16-scroll
256x256 ResUNetHybridLooped pretrain job to AWS Batch (us-east-2).

Usage:
  .venv/bin/python code/cloud/stage_and_submit_pretrain_256.py --pack-local
  .venv/bin/python code/cloud/stage_and_submit_pretrain_256.py --smoke-local
  .venv/bin/python code/cloud/stage_and_submit_pretrain_256.py --upload-build-bench
  .venv/bin/python code/cloud/stage_and_submit_pretrain_256.py --submit-full --batch 32 --micro-batch 32 --steps 20000 --timeout 28800
  .venv/bin/python code/cloud/stage_and_submit_pretrain_256.py --status JOBID
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/foundation", "code/cloud"):
    sys.path.insert(0, str(ROOT / _p))

BUCKET = "scrollprize-ml-683642083856-use2"
REGION = "us-east-2"
PROFILE = "agent-workspace"
ACCOUNT = "683642083856"
S3_PREFIX = "tmp/pretrain_16scroll_256"
PERM_PREFIX = "models/pretrain_16scroll_256"
STAGE_DIR = ROOT / "outputs/cloud_staging/pretrain_16scroll_256"
LOG_GROUP = "/aws/batch/scrollprize"
STUDIO = ROOT / "data/studio-training-data/donor-studio-resunet-scratch-20260926/prepared"


def _sample_canvas_crops(ct_paths: list[tuple[Path, Path]], n_crops: int = 192, crop_hw: int = 320, seed: int = 42) -> np.ndarray:
    """Sample n_crops valid (16, crop_hw, crop_hw) uint8 slabs from local (H, W, 16) ct96 canvases."""
    rng = np.random.default_rng(seed)
    cands = []
    loaded = []
    for ct_fp, va_fp in ct_paths:
        if not ct_fp.exists():
            continue
        ct = np.load(ct_fp, mmap_mode="r")
        h, w, _ = ct.shape
        va = (np.load(va_fp) > 0) if va_fp.exists() else (np.asarray(ct[:, :, 7]) > 5)
        ci = len(loaded)
        loaded.append(ct)
        step = crop_hw // 2
        for y0 in range(0, h - crop_hw + 1, step):
            for x0 in range(0, w - crop_hw + 1, step):
                if va[y0 : y0 + crop_hw : 8, x0 : x0 + crop_hw : 8].mean() >= 0.85:
                    cands.append((ci, y0, x0))
    assert cands, f"No valid {crop_hw}x{crop_hw} crops found in {ct_paths}"
    rng.shuffle(cands)
    out = np.empty((min(n_crops, len(cands)), 16, crop_hw, crop_hw), dtype=np.uint8)
    for i, (ci, y0, x0) in enumerate(cands[: len(out)]):
        patch = np.asarray(loaded[ci][y0 : y0 + crop_hw, x0 : x0 + crop_hw, :], dtype=np.uint8)
        out[i] = np.ascontiguousarray(patch.transpose(2, 0, 1))
    return out


def _sample_unlabeled_studio_0841(n_crops: int = 192, crop_hw: int = 320, seed: int = 77) -> np.ndarray:
    """Sample unlabeled PHerc0841 raw CT tiles (ZERO labels touched!) as (N, 16, crop_hw, crop_hw) uint8."""
    rng = np.random.default_rng(seed)
    ds_list = []
    for d in sorted(STUDIO.iterdir()):
        if not (d / "ct-tiles.npy").exists() or not (d / "render.json").exists():
            continue
        sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
        ren = json.loads((d / "render.json").read_text())
        rec = ren.get("recipe", {})
        sc = sel.get("scroll") or (rec["url"].split("amazonaws.com/")[1].split("/")[0] if "url" in rec else "")
        if sc == "PHerc0841":
            ds_list.append(d)
    rng.shuffle(ds_list)
    collected = []
    for d in ds_list:
        if len(collected) >= n_crops:
            break
        ct = np.load(d / "ct-tiles.npy", mmap_mode="r")  # (N, 512, 512, 16)
        take = min(6, len(ct), n_crops - len(collected))
        for p in rng.choice(len(ct), size=take, replace=False):
            tile = np.asarray(ct[p], dtype=np.uint8)
            if (tile > 5).mean() < 0.45:
                continue
            y0 = int(rng.integers(0, tile.shape[0] - crop_hw + 1))
            x0 = int(rng.integers(0, tile.shape[1] - crop_hw + 1))
            collected.append(np.ascontiguousarray(tile[y0 : y0 + crop_hw, x0 : x0 + crop_hw, :].transpose(2, 0, 1)))
    assert collected, "No PHerc0841 studio tiles found"
    return np.stack(collected[:n_crops], axis=0)


def pack_local_shards():
    """Pack compact pre-transposed uint8 (N, 16, 320, 320) local supplemental shards (ZERO labels!)."""
    lp = STAGE_DIR / "local_pack"
    lp.mkdir(parents=True, exist_ok=True)
    specs = [
        ("PHerc1447_w058", [(ROOT / "data/pherc1447_ymn_w058/ct96.npy", ROOT / "data/pherc1447_ymn_w058/valid96.npy")], 192),
        ("PHerc1447_w060", [(ROOT / "data/pherc1447_ymn_w060/ct96.npy", ROOT / "data/pherc1447_ymn_w060/valid96.npy")], 192),
        ("PHerc0841_w00", [(ROOT / "data/pherc0841_w00/ct96.npy", ROOT / "data/pherc0841_w00/valid96.npy")], 192),
        ("MAN5", [(ROOT / "data/man5_MAN5_025901/ct96.npy", ROOT / "data/man5_MAN5_025901/valid96.npy")], 192),
        (
            "MANBp",
            [
                (ROOT / "data/manbp_w0_010446/ct96.npy", ROOT / "data/manbp_w0_010446/valid96.npy"),
                (ROOT / "data/manbp_w3_211706/ct96.npy", ROOT / "data/manbp_w3_211706/valid96.npy"),
                (ROOT / "data/manbp_w4/ct96.npy", ROOT / "data/manbp_w4/valid96.npy"),
            ],
            192,
        ),
    ]
    print(f"=== Packing local supplemental 320x320x16 shards into {lp} ===", flush=True)
    for name, paths, n_crops in specs:
        out_fp = lp / f"{name}.npy"
        if out_fp.exists():
            a = np.load(out_fp, mmap_mode="r")
            print(f"  [EXISTS] {out_fp.name:24s}: {a.shape} ({out_fp.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        arr = _sample_canvas_crops(paths, n_crops=n_crops, crop_hw=320, seed=42)
        np.save(out_fp, arr)
        print(f"  [PACKED] {out_fp.name:24s}: {arr.shape} ({out_fp.stat().st_size/1e6:.1f} MB)", flush=True)

    st_fp = lp / "PHerc0841_studio.npy"
    if not st_fp.exists():
        arr = _sample_unlabeled_studio_0841(n_crops=192, crop_hw=320, seed=77)
        np.save(st_fp, arr)
        print(f"  [PACKED] {st_fp.name:24s}: {arr.shape} ({st_fp.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        a = np.load(st_fp, mmap_mode="r")
        print(f"  [EXISTS] {st_fp.name:24s}: {a.shape} ({st_fp.stat().st_size/1e6:.1f} MB)", flush=True)

    tot_mb = sum(f.stat().st_size for f in lp.glob("*.npy")) / 1e6
    print(f"Total local supplemental pack: {tot_mb:.1f} MB ({tot_mb/1024:.2f} GB)", flush=True)


def run_local_smoke(arch_preset: str = "wide_full3d", s3_ring_stream: bool = True, ring_workers: int = 4):
    """Verify full job script locally on GB10 (compiled + Triton + optional live S3 ring stream)."""
    cmd = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "code/cloud/pretrain_16scroll_256_job.py"),
        "--local-pack-dir", str(STAGE_DIR / "local_pack"),
        "--work-dir", str(STAGE_DIR / f"smoke_work_{arch_preset}"),
        "--arch-preset", arch_preset,
        "--patches-per-scroll", "8",
        "--max-segs-per-scroll", "2",
        "--steps", "20",
        "--batch", "16",
        "--micro-batch", "16",
        "--log-every", "5",
        "--ckpt-every", "20",
    ]
    if s3_ring_stream:
        cmd.extend(["--s3-ring-stream", "--ring-workers", str(ring_workers)])
    else:
        cmd.append("--skip-s3-scrolls")
    print("Running local GB10 end-to-end smoke test:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _upload_local_pack(s, s3_prefix: str = S3_PREFIX):
    s3 = s.client("s3")
    lp = STAGE_DIR / "local_pack"
    assert lp.exists(), "Run --pack-local first"
    print(f"\n=== Uploading local pack to s3://{BUCKET}/{s3_prefix}/local_pack/ ===", flush=True)
    for fp in sorted(lp.glob("*.npy")):
        key = f"{s3_prefix}/local_pack/{fp.name}"
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if head["ContentLength"] == fp.stat().st_size:
                print(f"  [S3 SKIP] {key} ({fp.stat().st_size/1e6:.1f} MB)", flush=True)
                continue
        except Exception:
            pass
        t0 = time.monotonic()
        s3.upload_file(str(fp), BUCKET, key)
        dt = max(time.monotonic() - t0, 1e-3)
        print(f"  [S3 UP]   {key} ({fp.stat().st_size/1e6:.1f} MB in {dt:.1f}s, {fp.stat().st_size/1e6/dt:.1f} MB/s)", flush=True)


def _register_and_submit(s, jd_name: str, job_name: str, cmd: list[str], timeout_sec: int):
    batch = s.client("batch")
    ecr_uri = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/scrollprize-gpu:latest"
    job_role = f"arn:aws:iam::{ACCOUNT}:role/scrollprize-batch-job-role"
    # VCPU=4 + MEMORY=26000 forces BEST_FIT_PROGRESSIVE onto g6e.xlarge (L40S 48 GB, 4 vCPU, 32 GB RAM)
    batch.register_job_definition(
        jobDefinitionName=jd_name,
        type="container",
        timeout={"attemptDurationSeconds": timeout_sec},
        retryStrategy={"attempts": 1},
        containerProperties={
            "image": ecr_uri,
            "jobRoleArn": job_role,
            "resourceRequirements": [
                {"type": "VCPU", "value": "4"},
                {"type": "MEMORY", "value": "26000"},
                {"type": "GPU", "value": "1"},
            ],
            "command": cmd,
            "linuxParameters": {"sharedMemorySize": 8192},
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {"awslogs-group": LOG_GROUP, "awslogs-region": REGION, "awslogs-stream-prefix": jd_name},
            },
        },
    )
    jid = batch.submit_job(
        jobName=job_name,
        jobQueue="scrollprize-train-q",
        jobDefinition=jd_name,
    )["jobId"]
    print(f"SUBMITTED AWS BATCH JOB: {jid} ({jd_name}, timeout={timeout_sec/3600:.2f}h)", flush=True)
    return jid


def upload_build_and_bench(
    arch_preset: str = "wide_full3d",
    bench_mbs: str = "16,24,32",
    s3_prefix: str = S3_PREFIX,
    s3_ring_stream: bool = False,
):
    import boto3
    from setup_aws_batch import build_and_push_image

    s = boto3.Session(profile_name=PROFILE, region_name=REGION)
    _upload_local_pack(s, s3_prefix=s3_prefix)
    print("\n=== Rebuilding x86_64 Docker image via CodeBuild (PyTorch 2.6 + Triton 3.2) ===", flush=True)
    build_and_push_image(s)

    cmd = [
        "code/cloud/pretrain_16scroll_256_job.py",
        "--bucket", BUCKET,
        "--s3-prefix", s3_prefix,
        "--region", REGION,
        "--arch-preset", arch_preset,
        "--bench-only",
        "--bench-mbs", bench_mbs,
    ]
    if s3_ring_stream:
        cmd.append("--s3-ring-stream")
    jid = _register_and_submit(
        s,
        jd_name=f"scrollprize-pretrain256-bench-{arch_preset}",
        job_name=f"pretrain256-bench-{arch_preset}-{time.strftime('%Y%m%d-%H%M')}",
        cmd=cmd,
        timeout_sec=1800,  # strict 30-min cap (< $0.93 worst case; expected ~4-5 min = ~$0.15)
    )
    (STAGE_DIR / "last_bench_job_id.txt").write_text(jid + "\n")
    return jid


def submit_full(
    steps: int,
    batch: int,
    micro_batch: int,
    patches_per_scroll: int,
    lr: float,
    timeout_sec: int,
    arch_preset: str = "wide_full3d",
    s3_ring_stream: bool = True,
    ring_workers: int = 4,
    s3_prefix: str = S3_PREFIX,
    perm_prefix: str = PERM_PREFIX,
    seed: int = 0,
    rebuild: bool = False,
):
    import boto3
    from setup_aws_batch import build_and_push_image

    s = boto3.Session(profile_name=PROFILE, region_name=REGION)
    if rebuild:
        _upload_local_pack(s, s3_prefix=s3_prefix)
        build_and_push_image(s)

    cmd = [
        "code/cloud/pretrain_16scroll_256_job.py",
        "--bucket", BUCKET,
        "--s3-prefix", s3_prefix,
        "--perm-prefix", perm_prefix,
        "--region", REGION,
        "--arch-preset", arch_preset,
        "--patches-per-scroll", str(patches_per_scroll),
        "--steps", str(steps),
        "--batch", str(batch),
        "--micro-batch", str(micro_batch),
        "--lr", str(lr),
        "--seed", str(seed),
        "--ckpt-every", "5000",
        "--log-every", "250",
    ]
    if s3_ring_stream:
        cmd.extend(["--s3-ring-stream", "--ring-workers", str(ring_workers)])
    jid = _register_and_submit(
        s,
        jd_name=f"scrollprize-pretrain256-{arch_preset}",
        job_name=f"pretrain16-{arch_preset}-s{steps}-{time.strftime('%Y%m%d-%H%M')}",
        cmd=cmd,
        timeout_sec=timeout_sec,
    )
    (STAGE_DIR / "last_full_job_id.txt").write_text(jid + "\n")
    return jid


def check_status(jid: str):
    import boto3

    s = boto3.Session(profile_name=PROFILE, region_name=REGION)
    j = s.client("batch").describe_jobs(jobs=[jid])["jobs"][0]
    print(f"Job {jid}: status={j['status']} reason={j.get('statusReason','')}", flush=True)
    ls = j.get("container", {}).get("logStreamName")
    if ls:
        ev = s.client("logs").get_log_events(logGroupName=LOG_GROUP, logStreamName=ls, limit=60, startFromHead=False)["events"]
        print(f"--- Last {len(ev)} CloudWatch log lines ({ls}) ---")
        for e in ev:
            print(e["message"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-local", action="store_true")
    ap.add_argument("--smoke-local", action="store_true")
    ap.add_argument("--upload-build-bench", action="store_true")
    ap.add_argument("--submit-full", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--arch-preset", default="wide_full3d", choices=["base_fast", "wide_full3d", "wide_2p1d"])
    ap.add_argument("--s3-ring-stream", dest="s3_ring_stream", action="store_true", default=True)
    ap.add_argument("--no-s3-ring-stream", dest="s3_ring_stream", action="store_false")
    ap.add_argument("--ring-workers", type=int, default=4)
    ap.add_argument("--s3-prefix", default="")
    ap.add_argument("--perm-prefix", default="")
    ap.add_argument("--bench-mbs", default="16,24,32")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--patches-per-scroll", type=int, default=213)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=36000, help="Hard timeout in seconds (default 10h)")
    ap.add_argument("--status", default="")
    args = ap.parse_args()

    s3_prefix = args.s3_prefix or (S3_PREFIX if args.arch_preset == "base_fast" else f"tmp/pretrain_16scroll_256_{args.arch_preset}")
    perm_prefix = args.perm_prefix or (PERM_PREFIX if args.arch_preset == "base_fast" else f"models/pretrain_16scroll_256_{args.arch_preset}")

    if args.pack_local:
        pack_local_shards()
    if args.smoke_local:
        run_local_smoke(
            arch_preset=args.arch_preset,
            s3_ring_stream=args.s3_ring_stream,
            ring_workers=args.ring_workers,
        )
    if args.upload_build_bench:
        upload_build_and_bench(
            arch_preset=args.arch_preset,
            bench_mbs=args.bench_mbs,
            s3_prefix=s3_prefix,
            s3_ring_stream=args.s3_ring_stream,
        )
    if args.submit_full:
        submit_full(
            steps=args.steps,
            batch=args.batch,
            micro_batch=args.micro_batch,
            patches_per_scroll=args.patches_per_scroll,
            lr=args.lr,
            timeout_sec=args.timeout,
            arch_preset=args.arch_preset,
            s3_ring_stream=args.s3_ring_stream,
            ring_workers=args.ring_workers,
            s3_prefix=s3_prefix,
            perm_prefix=perm_prefix,
            seed=args.seed,
            rebuild=args.rebuild,
        )
    if args.status:
        check_status(args.status)


if __name__ == "__main__":
    main()
