# AGENTS.md

Project guidelines for agents working in `/home/lucaswiman/personal/scrollprize`.

> **How to apply these rules:** Treat the items below as **goals and strong defaults**, not a rigid straitjacket. Use engineering judgment if a literal reading would lead to an absurd, slower, or more expensive outcome—just call out the tradeoff briefly and always respect the user-approval gate before incurring nontrivial or ongoing AWS spend.

---

## AWS Cost Control & Cloud Execution Guidelines

This is a **personal project** with a tight budget. The overarching goal is to get maximal research throughput per dollar while avoiding idle compute, surprise storage/egress bills, and wasted runs from unverified code.

### 1. Zero-Idle Compute via AWS Batch (On-Demand for Training, Spot for Inference)
- **Prefer AWS Batch** with `minvCpus=0` compute environments so GPU instances start on demand and terminate the instant a job exits—never leave interactive GPU boxes running idle.
- **On-Demand vs. Spot:**
  - Use **EC2 On-Demand** (`train-ondemand`) for longer training/pretraining runs where preemption wastes wall-clock time and complicates state. Still checkpoint periodically to S3 as crash insurance.
  - Use **EC2 Spot** (`infer-spot`, `SPOT_CAPACITY_OPTIMIZED`) for embarrassingly parallel, easily retryable **inference-only** workloads (e.g., AWS Batch Array Jobs scanning many scroll surfaces).
- Always set sensible **`maxvCpus` caps** and job timeouts (`attemptDurationSeconds`) so a hung process cannot burn budget overnight.
- *Judgment call:* If a short one-off interactive debugging/setup task genuinely makes Batch counterproductive, propose it explicitly with an auto-shutdown timer and cost cap rather than forcing an awkward Batch workaround.

### 2. Stream Directly From/To S3 (Minimize Egress & EBS Overhead)
- Read inputs from and write outputs directly to **S3** rather than maintaining persistent EBS volumes or manual file copies.
- Co-locate AWS Batch compute, ECR, CodeBuild, and our project S3 bucket in **`us-east-2`** (our quota-approved region) so all compute↔project-S3 traffic is free (`$0`) and high-bandwidth.
- Because `vesuvius-challenge-open-data` (`us-east-1`) is a public AWS Open Data bucket (not Requester Pays; unsigned reads work), streaming from it into `us-east-2` incurs `$0` transfer cost on our account—prefer direct streaming/local-NVMe caching during training rather than paying to duplicate terabytes into our own S3 bucket, only materializing compact shards into our `us-east-2` `tmp/` prefix if cross-region latency bottlenecks GPU utilization.
- *Judgment call:* When training repeatedly over chunks/shards, staging compressed shards onto the instance's free **ephemeral local NVMe SSD** (instead of paying for large EBS volumes or starving the GPU on repeated HTTP GETs) aligns with this goal—keep persistent state in S3.

### 3. Infrequent Access Tier for Permanent Artifacts
- Store permanently retained large artifacts (final model checkpoints, archived full-scroll ink maps, packaged reference datasets) in **S3 Standard-IA** (or Glacier Instant Retrieval for cold archives).
- *Judgment call:* S3 Standard-IA bills a **128 KB minimum object size**, a **30-day minimum duration**, and per-GB retrieval fees. Do **not** force tiny files (`< 128 KB`, like JSON logs/metrics) or hot shards read repeatedly across epochs into Standard-IA—keep those in S3 Standard (or pack small files into a larger archive) so we don't accidentally pay *more*.

### 4. Auto-Expiring Lifecycle Policies for Temporary & Build Artifacts
- Place all temporary artifacts (intermediate checkpoints, scratch shards, debug plots, intermediate eval dumps, CodeBuild source/build artifacts) under a dedicated S3 prefix (e.g., `tmp/`) configured with an **S3 Lifecycle expiration policy** (typically 14–21 days).
- Include a bucket lifecycle rule to **abort incomplete multipart uploads after ~2 days** so aborted uploads never silently accumulate storage charges.
- Configure an **ECR lifecycle policy** (e.g., keep only the last ~3 tagged images; expire untagged images after 1 day) and **CloudWatch Logs retention** (e.g., 14 days) so Docker layers and build/job logs don't bill indefinitely.

### 5. Verify Locally Before Spending Cloud Compute
- Before submitting any real AWS job, use local resources (DGX Spark GB10 / local Docker) to verify that code **compiles cleanly, runs end-to-end without crashes, and saturates the GPU** (e.g., multi-worker `DataLoader`, pinned memory, `bf16`, `torch.compile`, fast I/O—no CPU/data-loading bottlenecks idling an expensive cloud GPU).
- Note the architecture difference: the local DGX Spark is **ARM64 (`aarch64`)**, whereas standard AWS GPU instances (`g5`/`g6`/`g6e`/`p4d`) are **x86_64 (`amd64`)**. Validate Python/PyTorch training loops and utilization natively on GB10, and prefer **AWS CodeBuild (`x86_64`, in `us-east-2`)** to build and push the `linux/amd64` container to ECR cleanly without QEMU emulation.
- Start any new AWS pipeline with a **short, low-cost smoke test** (a few minutes on a single GPU) before launching a multi-hour or multi-GPU run.

### 6. Cost Estimate & Explicit Approval Before Spend
- **Always provide an itemized cost estimate and get explicit user approval** before creating resources or launching jobs that will incur nontrivial or ongoing AWS spend (include: instance type & count, On-Demand vs. Spot hourly rate, expected runtime + hard timeout ceiling, estimated S3 storage/request costs, and worst-case dollar cap).

---

## Local Compute & Experimental Hygiene Notes

- **Primary local workstation:** DGX Spark (NVIDIA GB10, ARM64, `121.7 GB` unified memory), Python environment `.venv/bin/python`.
  - **Triton + `torch.compile` on GB10:** The system Python lacks `Python.h`, which blocks Triton C-extension compilation unless you point `C_INCLUDE_PATH` at the `uv`-installed CPython 3.12 headers (`C_INCLUDE_PATH=/home/lucaswiman/.local/share/uv/python/cpython-3.12.16-linux-aarch64-gnu/include/python3.12 TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache`). This unlocks full native Triton + `torch.compile` with zero changes to `.venv`.
- **Package management (supply-chain hygiene):** Always use **`uv`** (`uv pip install ...`) with **`--exclude-newer "7 days"`** (both locally in `.venv` and in AWS Dockerfiles/builds) so newly published packages have a 7-day cooldown before installation.
- **Secondary remote GPU (`mcr.local`, RTX 4060 Ti 8 GB):** If used, always pin processes strictly to **E-cores `16–27`** (`taskset -c 16-27`) to avoid interfering with unrelated benchmarks on the P-cores.
- **Zero label-leakage evaluation:** Never include held-out test scroll **ink labels** (`PHerc0841`, `PHerc1447`, `PHerc1451`) in supervised fine-tuning or checkpoint selection. Using **unlabeled raw CT** from target/held-out scrolls for self-supervised pretraining or transductive adaptation is allowed (since a real target scroll's unlabeled CT is always available at read time) — just log clearly whether a run is *inductive* (no target raw CT) or *transductive* (uses target unlabeled raw CT, zero target labels).

---

## Interactive Ink-Overlay Viewer (PHerc. 1447 w058/w060)

- **Command:** `.venv/bin/python -I code/viz/overnight_viewer.py` regenerates everything (LetterSeg runs on the GPU, about 2 minutes). `--build-only` rebuilds the page from existing exports in seconds; `--letters-only` reruns just the LetterSeg letter export; `--serve` then serves it at `http://localhost:8765/`. Open it over HTTP, not `file://`: WebGL won't load images into a `file://` page.
- **What it shows:** the locked evaluation crops from `code/foundation/locked_eval.py`, with 16 CT layers, the ground-truth outline, every overlay listed in `code/viz/overnight_registry.py` with AP/AUC on the certainty-masked pixels, LetterSeg's named letters and letter centres, and the published tifxyz surface in scroll coordinates.
- **Adding a model:** add an entry to `OVERLAYS` (or `LETTER_RUNS`) in `code/viz/overnight_registry.py`, compute its map under the same id in `code/viz/export_overnight_viewer.py` (the export asserts the two lists match), then rerun the command.
- **Output** goes to `outputs/viz/overnight_viewer/`, which is git-ignored. It is derived from CC BY-NC CT data and evaluation-only labels, so keep it out of git.
