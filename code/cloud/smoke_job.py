"""Minimal AWS Batch GPU smoke test: verifies CUDA/BF16, multi-worker DataLoader, torch.compile,
Vesuvius public S3 read, project S3 tmp/ write, and Standard-IA artifact write, then exits cleanly."""

import argparse
import io
import json
import os
import time
from pathlib import Path

import boto3
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Synthetic3DSlabDataset(Dataset):
    """Mimics 2x16x128x128 shift-invariant 3D slabs to verify multi-worker DataLoader + pinned memory."""

    def __init__(self, n_samples=256):
        self.n_samples = n_samples

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)
        x = rng.standard_normal((2, 16, 128, 128)).astype(np.float32)
        y = (rng.random((128, 128)) > 0.7).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


class Tiny3D2DBench(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(2, 24, 3, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.Conv3d(24, 48, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv3d(48, 48, (8, 1, 1), stride=(8, 1, 1), bias=False),
        )
        self.head = nn.Sequential(
            nn.ConvTranspose2d(48, 24, 2, stride=2),
            nn.GELU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        f = self.enc(x)[:, :, 0]
        return self.head(f)[:, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", default="", help="Project S3 bucket in us-east-2 (empty = local-only dry run)")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-compile", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[SMOKE] GPU={gpu_name} ({vram_gb:.1f} GB) torch={torch.__version__} cpus={os.cpu_count()}", flush=True)

    # 1. Verify multi-worker DataLoader + pinned memory + BF16 + optional torch.compile
    torch.set_float32_matmul_precision("high")
    ds = Synthetic3DSlabDataset(n_samples=args.steps * args.batch)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=True, persistent_workers=(args.workers > 0))
    model = Tiny3D2DBench().to(dev)
    if not args.skip_compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)

    t_train = time.monotonic()
    losses = []
    for step, (x, y) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(x)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    train_sec = time.monotonic() - t_train
    sps = (args.steps * args.batch) / max(train_sec, 1e-3)
    print(f"[SMOKE] {args.steps} steps (batch={args.batch}) in {train_sec:.2f}s ({sps:.1f} slabs/s), last_loss={losses[-1]:.4f}", flush=True)

    report = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "torch": torch.__version__,
        "steps": args.steps,
        "batch": args.batch,
        "train_sec": round(train_sec, 2),
        "slabs_per_sec": round(sps, 2),
        "last_loss": round(losses[-1], 4),
        "nvme_tmp_free_gb": round(os.statvfs("/tmp").f_bavail * os.statvfs("/tmp").f_frsize / (1024**3), 1),
    }

    # 2. Verify S3 read/write (if --bucket is passed)
    if args.bucket:
        s3 = boto3.client("s3", region_name=args.region)
        # 2a. Tiny JSON report to auto-expiring tmp/ prefix (S3 Standard)
        tmp_key = "tmp/smoke/smoke_report.json"
        s3.put_object(Bucket=args.bucket, Key=tmp_key, Body=json.dumps(report, indent=2).encode(), ContentType="application/json")
        got = json.loads(s3.get_object(Bucket=args.bucket, Key=tmp_key)["Body"].read().decode())
        assert got["gpu_name"] == gpu_name
        print(f"[SMOKE] Verified S3 Standard write/read: s3://{args.bucket}/{tmp_key}", flush=True)

        # 2b. Verify Standard-IA storage class on a >=128 KB dummy checkpoint (put in tmp/ so lifecycle cleans it!)
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        payload = buf.getvalue()
        if len(payload) < 131072:
            payload = payload + b"\x00" * (131072 - len(payload))
        ia_key = "tmp/smoke/test_ckpt_ia.pt"
        s3.put_object(Bucket=args.bucket, Key=ia_key, Body=payload, StorageClass="STANDARD_IA")
        head = s3.head_object(Bucket=args.bucket, Key=ia_key)
        assert head.get("StorageClass") == "STANDARD_IA"
        print(f"[SMOKE] Verified S3 STANDARD_IA write ({len(payload)//1024} KB): s3://{args.bucket}/{ia_key}", flush=True)

        # 2c. Verify unsigned read access to public Vesuvius open-data S3 bucket (metadata only, <1 KB)
        from botocore import UNSIGNED
        from botocore.config import Config

        s3_pub = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
        resp = s3_pub.list_objects_v2(Bucket="vesuvius-challenge-open-data", MaxKeys=3)
        keys = [o["Key"] for o in resp.get("Contents", [])]
        report["vesuvius_s3_sample_keys"] = keys
        print(f"[SMOKE] Verified public Vesuvius S3 read: {keys}", flush=True)

    report["total_sec"] = round(time.monotonic() - t0, 2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
