"""Stage PROD_ALL_SCROLLS + argus-v3 + LetterSeg models to S3, build x86_64 Docker via CodeBuild,
submit Spot smoke or full AWS Batch Array Job on `scrollprize-infer-q`, monitor status, and
compile the final cross-scroll decoding report.

Strictly follows AGENTS.md:
  - Zero-idle AWS Batch Spot (`scrollprize-infer-q`, `SPOT_CAPACITY_OPTIMIZED`, `minvCpus=0`)
  - Hard per-shard timeouts (`attemptDurationSeconds`) and Spot retry (`attempts=3`)
  - S3 `STANDARD_IA` for large permanent model checkpoints & output archives
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[2]
for _p in ("code/cloud", "code/foundation"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

BUCKET = "scrollprize-ml-683642083856-use2"
REGION = "us-east-2"
PROFILE = os.environ.get("AWS_PROFILE", "scrollprize-runner")
ACCOUNT = "683642083856"
LOG_GROUP = "/aws/batch/scrollprize"
MODEL_PREFIX = "models/prod_infer"
DEFAULT_OUT_PREFIX = "models/s3_full_decode_v1"

LOCAL_MODEL_MAP = {
    "prod384_wide_full3d_st55_s0_ema.pt": ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st55_s0_ema.pt",
    "prod384_wide_full3d_st75_s1_ema.pt": ROOT / "outputs/foundation/prod_all_labels/prod384_wide_full3d_st75_s1_ema.pt",
    "prod384_base_fast_st55_s0_ema.pt": ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st55_s0_ema.pt",
    "prod384_base_fast_st65_bag_s2_ema.pt": ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st65_bag_s2_ema.pt",
    "prod384_base_fast_st75_s1_ema.pt": ROOT / "outputs/foundation/prod_all_labels/prod384_base_fast_st75_s1_ema.pt",
    "argus-v3.pth": ROOT / "models/argus-v3/argus-v3.pth",
    "foldA.pt": ROOT / "outputs/letterseg/foldA.pt",
    "foldB.pt": ROOT / "outputs/letterseg/foldB.pt",
}


def get_session():
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def stage_models(s, model_prefix: str = MODEL_PREFIX):
    s3 = s.client("s3")
    print(f"=== Staging inference models to s3://{BUCKET}/{model_prefix}/ (STANDARD_IA) ===", flush=True)
    for fn, fp in LOCAL_MODEL_MAP.items():
        assert fp.exists(), f"Missing model checkpoint: {fp}"
        key = f"{model_prefix.rstrip('/')}/{fn}"
        sz = fp.stat().st_size
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
            if head["ContentLength"] == sz:
                print(f"  [S3 SKIP] {key} ({sz/1e6:.1f} MB)", flush=True)
                continue
        except Exception:
            pass
        t0 = time.monotonic()
        extra = {"StorageClass": "STANDARD_IA"} if sz >= 131072 else None
        s3.upload_file(str(fp), BUCKET, key, ExtraArgs=extra)
        print(f"  [S3 UP]   {key} ({sz/1e6:.1f} MB in {time.monotonic()-t0:.1f}s)", flush=True)


def ensure_spot_ce_for_parallel_l4(s, max_vcpus: int = 8):
    """Ensure `scrollprize-infer-spot` includes `g6.xlarge` (4 vCPU, L4 24GB, ~$0.42/hr) so 2 Spot GPUs fit in 8 vCPU quota."""
    batch = s.client("batch")
    ce = batch.describe_compute_environments(computeEnvironments=["scrollprize-infer-spot"])["computeEnvironments"][0]
    cr = ce["computeResources"]
    want_types = ["g6.xlarge", "g6.2xlarge", "g5.xlarge", "g5.2xlarge", "g4dn.xlarge", "g4dn.2xlarge"]
    if cr.get("instanceTypes") != want_types or cr.get("maxvCpus") != max_vcpus or cr.get("minvCpus") != 0 or cr.get("bidPercentage") != 100:
        batch.update_compute_environment(
            computeEnvironment="scrollprize-infer-spot",
            computeResources={
                "minvCpus": 0,
                "maxvCpus": max_vcpus,
                "bidPercentage": 100,
                "instanceTypes": want_types,
            },
        )
        print(f"  [Batch] Updated scrollprize-infer-spot: min=0, max={max_vcpus} vCPUs, types={want_types}", flush=True)
        for _ in range(30):
            st = batch.describe_compute_environments(computeEnvironments=["scrollprize-infer-spot"])["computeEnvironments"][0]["status"]
            if st == "VALID":
                break
            time.sleep(2)
    else:
        print(f"  [Batch] scrollprize-infer-spot ready: min=0, max={max_vcpus} vCPUs, types={want_types}", flush=True)


def register_and_submit(
    s,
    jd_name: str,
    job_name: str,
    cmd: list[str],
    timeout_sec: int,
    num_shards: int = 1,
    retries: int = 3,
    queue: str = "scrollprize-infer-q",
    memory_mb: int = 13000,
    shm_mb: int = 4096,
) -> str:
    batch = s.client("batch")
    ecr_uri = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/scrollprize-gpu:latest"
    job_role = f"arn:aws:iam::{ACCOUNT}:role/scrollprize-batch-job-role"
    batch.register_job_definition(
        jobDefinitionName=jd_name,
        type="container",
        timeout={"attemptDurationSeconds": timeout_sec},
        retryStrategy={"attempts": retries},
        containerProperties={
            "image": ecr_uri,
            "jobRoleArn": job_role,
            "resourceRequirements": [
                {"type": "VCPU", "value": "4"},
                {"type": "MEMORY", "value": str(memory_mb)},
                {"type": "GPU", "value": "1"},
            ],
            "command": cmd,
            "linuxParameters": {"sharedMemorySize": shm_mb},
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {"awslogs-group": LOG_GROUP, "awslogs-region": REGION, "awslogs-stream-prefix": jd_name},
            },
        },
    )
    kw = {"jobName": job_name, "jobQueue": queue, "jobDefinition": jd_name}
    if num_shards > 1:
        kw["arrayProperties"] = {"size": num_shards}
    jid = batch.submit_job(**kw)["jobId"]
    print(f"SUBMITTED AWS BATCH SPOT JOB: {jid} ({job_name}, shards={num_shards}, timeout={timeout_sec/3600:.2f}h, queue={queue})", flush=True)
    return jid


def check_status(s, jid: str):
    batch = s.client("batch")
    j = batch.describe_jobs(jobs=[jid])["jobs"][0]
    st = j["status"]
    ap = j.get("arrayProperties", {})
    print(f"Job {jid}: status={st} reason={j.get('statusReason','')} array={ap.get('statusSummary', {})}", flush=True)
    ls = j.get("container", {}).get("logStreamName")
    if ls:
        try:
            ev = s.client("logs").get_log_events(logGroupName=LOG_GROUP, logStreamName=ls, limit=50, startFromHead=False)["events"]
            print(f"--- Last {len(ev)} log lines ({ls}) ---")
            for e in ev:
                print(e["message"])
        except Exception as e:
            print(f"  (Log stream not ready yet: {e})")


def pull_summaries_and_report(s, out_prefix: str, local_out_dir: Path):
    s3 = s.client("s3")
    local_out_dir.mkdir(parents=True, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    summaries = []
    errors = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{out_prefix.rstrip('/')}/segments/"):
        for obj in page.get("Contents", []):
            k = obj["Key"]
            if k.endswith("/summary.json"):
                body = s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()
                summaries.append(json.loads(body))
            elif k.endswith("/error.json"):
                body = s3.get_object(Bucket=BUCKET, Key=k)["Body"].read()
                errors.append(json.loads(body))

    (local_out_dir / "all_summaries.json").write_text(json.dumps(summaries, indent=2))
    (local_out_dir / "all_errors.json").write_text(json.dumps(errors, indent=2))
    print(f"Fetched {len(summaries)} completed summaries and {len(errors)} errors -> {local_out_dir}", flush=True)

    # Download top-24 highest LetterSeg comparison panels for visual inspection & report
    ranked = sorted(
        [x for x in summaries if x.get("metrics", {}).get("ensemble", {}).get("ls_max") is not None],
        key=lambda x: float(x["metrics"]["ensemble"]["ls_max"] or -9.0),
        reverse=True,
    )
    panel_dir = local_out_dir / "top_panels"
    panel_dir.mkdir(exist_ok=True)
    for rank_i, x in enumerate(ranked[:24], 1):
        sid, gid = x["scroll"], x["gid"]
        dst = panel_dir / f"{rank_i:02d}_{sid}_{gid}.jpg"
        if not dst.exists():
            key = f"{out_prefix.rstrip('/')}/segments/{sid}/{gid}/comparison_panel.jpg"
            try:
                s3.download_file(BUCKET, key, str(dst))
            except Exception as e:
                print(f"  Warn: could not download {key}: {e}")

    # Aggregate per-scroll markdown table
    by_sc: dict[str, list[dict]] = {}
    for x in summaries:
        by_sc.setdefault(x["scroll"], []).append(x)
    lines = [
        "# Full S3 Vesuvius Scroll Decoding Report (PROD_ALL_SCROLLS + argus-v3 + Ensemble)",
        "",
        f"- **Completed segments:** `{len(summaries)}` (`{len(errors)}` errors) across `{len(by_sc)}` scrolls",
        f"- **S3 Output Prefix:** `s3://{BUCKET}/{out_prefix}/`",
        "",
        "## Per-Scroll Summary",
        "",
        "| Scroll | Segs | Area (cm²) | Ours LS mean (max) | Argus LS mean (max) | Ensemble LS mean (max) | Top Segment |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for sc in sorted(by_sc.keys()):
        xs = by_sc[sc]
        area = sum(float(x.get("source_meta", {}).get("area_cm2", 0.0)) for x in xs)
        o_m = [x["metrics"]["ours"]["ls_mean"] for x in xs if x["metrics"]["ours"]["n_frames"] > 0]
        a_m = [x["metrics"]["argus"]["ls_mean"] for x in xs if x["metrics"]["argus"]["n_frames"] > 0]
        e_m = [x["metrics"]["ensemble"]["ls_mean"] for x in xs if x["metrics"]["ensemble"]["n_frames"] > 0]
        o_x = [x["metrics"]["ours"]["ls_max"] for x in xs if x["metrics"]["ours"]["n_frames"] > 0]
        a_x = [x["metrics"]["argus"]["ls_max"] for x in xs if x["metrics"]["argus"]["n_frames"] > 0]
        e_x = [x["metrics"]["ensemble"]["ls_max"] for x in xs if x["metrics"]["ensemble"]["n_frames"] > 0]
        top_x = max(xs, key=lambda r: float(r["metrics"]["ensemble"]["ls_max"] or -9.0))
        def _fmt(ms, mxs):
            return f"{sum(ms)/len(ms):+.3f} ({max(mxs):+.3f})" if ms else "n/a"
        lines.append(
            f"| `{sc}` | {len(xs)} | {area:.1f} | {_fmt(o_m, o_x)} | {_fmt(a_m, a_x)} | {_fmt(e_m, e_x)} | `{top_x['gid']}` ({top_x['depth_selection']['best_order']}, z0={top_x['depth_selection']['best_z0']}) |"
        )

    lines += [
        "",
        "## Top 24 Highest-Contrast Segments (Ranked by Ensemble Peak 1 cm LetterSeg)",
        "",
        "| Rank | Scroll / Segment | Area (cm²) | Optimal Z & Polarity | Ours LS max (mean) | Argus LS max (mean) | Ensemble LS max (mean) |",
        "|---:|---|---:|---|---:|---:|---:|",
    ]
    for i, x in enumerate(ranked[:24], 1):
        d = x["depth_selection"]
        mo, ma, me = x["metrics"]["ours"], x["metrics"]["argus"], x["metrics"]["ensemble"]
        lines.append(
            f"| {i} | `{x['scroll']}/{x['gid']}` | {x['source_meta']['area_cm2']:.1f} | z0={d['best_z0']} ({d['offset_um']:+.0f} um, {d['best_order']}) | "
            f"{mo['ls_max']:+.3f} ({mo['ls_mean']:+.3f}) | {ma['ls_max']:+.3f} ({ma['ls_mean']:+.3f}) | **{me['ls_max']:+.3f}** ({me['ls_mean']:+.3f}) |"
        )
    rep_fp = local_out_dir / "report.md"
    rep_fp.write_text("\n".join(lines) + "\n")
    print(f"Wrote report: {rep_fp}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-models", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--smoke-aws", action="store_true")
    ap.add_argument("--smoke-scroll-gid", default="PHerc0306B/20261028110559")
    ap.add_argument("--submit-array", action="store_true")
    ap.add_argument("--submit-hybrid", action="store_true", help="Submit split array across BOTH scrollprize-train-q (2x L40S) and scrollprize-infer-q (2x Spot)")
    ap.add_argument("--num-shards", type=int, default=32)
    ap.add_argument("--ondemand-shards", type=int, default=24, help="Number of shards (out of --num-shards) sent to 2x g6e.xlarge L40S On-Demand")
    ap.add_argument("--max-vcpus", type=int, default=0, help="If >0, update scrollprize-infer-spot maxvCpus before submitting")
    ap.add_argument("--max-canvas-px", type=int, default=6144)
    ap.add_argument("--tta", type=int, default=2, choices=[1, 2, 4, 8])
    ap.add_argument("--timeout", type=int, default=7200, help="Hard per-shard timeout seconds (default 2h)")
    ap.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    ap.add_argument("--scrolls", nargs="*", default=None)
    ap.add_argument("--status", default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--report-dir", default=str(ROOT / "outputs/s3_full_decode_report"))
    args = ap.parse_args()

    s = get_session()
    if args.stage_models:
        stage_models(s)
    if args.build:
        from setup_aws_batch import build_and_push_image
        build_and_push_image(s)
    if args.max_vcpus > 0 or args.smoke_aws or args.submit_array or args.submit_hybrid:
        ensure_spot_ce_for_parallel_l4(s, max_vcpus=args.max_vcpus if args.max_vcpus > 0 else 8)
    if args.smoke_aws:
        cmd = [
            "code/cloud/infer_all_s3_scrolls_job.py",
            "--bucket", BUCKET,
            "--region", REGION,
            "--model-prefix", MODEL_PREFIX,
            "--out-prefix", f"tmp/smoke_infer_{time.strftime('%Y%m%d')}",
            "--only-scroll-gid", args.smoke_scroll_gid,
            "--max-canvas-px", str(args.max_canvas_px),
            "--tta", str(args.tta),
        ]
        register_and_submit(
            s,
            jd_name="scrollprize-infer-s3-smoke",
            job_name=f"infer-s3-smoke-{time.strftime('%Y%m%d-%H%M')}",
            cmd=cmd,
            timeout_sec=1800,
            num_shards=1,
            retries=2,
        )
    if args.submit_array:
        cmd = [
            "code/cloud/infer_all_s3_scrolls_job.py",
            "--bucket", BUCKET,
            "--region", REGION,
            "--model-prefix", MODEL_PREFIX,
            "--out-prefix", args.out_prefix,
            "--num-shards", str(args.num_shards),
            "--max-canvas-px", str(args.max_canvas_px),
            "--tta", str(args.tta),
        ]
        if args.scrolls:
            cmd.extend(["--scrolls", *args.scrolls])
        register_and_submit(
            s,
            jd_name="scrollprize-infer-s3-all",
            job_name=f"infer-s3-all-{args.num_shards}sh-{time.strftime('%Y%m%d-%H%M')}",
            cmd=cmd,
            timeout_sec=args.timeout,
            num_shards=args.num_shards,
            retries=3,
        )
    if args.submit_hybrid:
        od_n = args.ondemand_shards
        sp_n = args.num_shards - od_n
        assert od_n > 0 and sp_n > 0
        ts = time.strftime("%Y%m%d-%H%M")
        # 1) Fast 2x g6e.xlarge (L40S 48 GB, MEMORY=26000 forces g6e.xlarge) on scrollprize-train-q
        cmd_od = [
            "code/cloud/infer_all_s3_scrolls_job.py",
            "--bucket", BUCKET,
            "--region", REGION,
            "--model-prefix", MODEL_PREFIX,
            "--out-prefix", args.out_prefix,
            "--num-shards", str(args.num_shards),
            "--shard-offset", "0",
            "--max-canvas-px", str(args.max_canvas_px),
            "--tta", str(args.tta),
        ]
        if args.scrolls:
            cmd_od.extend(["--scrolls", *args.scrolls])
        register_and_submit(
            s,
            jd_name="scrollprize-infer-s3-l40s",
            job_name=f"infer-s3-l40s-{od_n}of{args.num_shards}-{ts}",
            cmd=cmd_od,
            timeout_sec=args.timeout,
            num_shards=od_n,
            retries=2,
            queue="scrollprize-train-q",
            memory_mb=26000,
            shm_mb=8192,
        )
        # 2) Parallel 2x Spot GPUs on scrollprize-infer-q
        cmd_sp = [
            "code/cloud/infer_all_s3_scrolls_job.py",
            "--bucket", BUCKET,
            "--region", REGION,
            "--model-prefix", MODEL_PREFIX,
            "--out-prefix", args.out_prefix,
            "--num-shards", str(args.num_shards),
            "--shard-offset", str(od_n),
            "--max-canvas-px", str(args.max_canvas_px),
            "--tta", str(args.tta),
        ]
        if args.scrolls:
            cmd_sp.extend(["--scrolls", *args.scrolls])
        register_and_submit(
            s,
            jd_name="scrollprize-infer-s3-spot",
            job_name=f"infer-s3-spot-{sp_n}of{args.num_shards}-{ts}",
            cmd=cmd_sp,
            timeout_sec=max(args.timeout, 10800),
            num_shards=sp_n,
            retries=3,
            queue="scrollprize-infer-q",
            memory_mb=13000,
            shm_mb=4096,
        )
    if args.status:
        check_status(s, args.status)
    if args.report:
        pull_summaries_and_report(s, args.out_prefix, Path(args.report_dir))


if __name__ == "__main__":
    main()
