"""Review each proposed letter in a fresh OpenAI call. Optionally insert displaced controls.

Input is a review_frames.py reviews.json or a JSON file with a frames array in the
same format (frame and letters_frame_xy are required for external proposals).
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Literal

import numpy as np
from openai import OpenAIError
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_frames as rf


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["approve", "abstain", "reject"]
    reason: str


def drawing(letter):
    im = Image.new("L", (rf.SIZE, rf.SIZE))
    draw = ImageDraw.Draw(im)
    if not letter:
        raise ValueError("empty proposed letter")
    for line in letter:
        if len(line) < 2 or any(len(p) != 2 or any(type(v) is not int or not 0 <= v < rf.SIZE for v in p) for p in line):
            raise ValueError("expected polyline in 0..1023 frame coordinates")
        draw.line([tuple(p) for p in line], fill=255, width=5)
    return np.asarray(im)


def shifted(letter):
    points = np.array([p for line in letter for p in line])
    for dx, dy in ((0, 224), (0, -224), (224, 0), (-224, 0)):
        moved = points + (dx, dy)
        if moved.min() >= 0 and moved.max() < rf.SIZE:
            return [[[x + dx, y + dy] for x, y in line] for line in letter]
    raise ValueError("no 224px displacement fits the frame")


def control_overlap(frame, trace):
    # Evaluation only. These maps and metrics are never part of an API request.
    origins = {"Paris4 r1": (3584, 896, "pilot"), "Paris4 r2": (3072, 4608, "pilot_r2")}
    if frame.source not in origins or frame.transform != "intact":
        return None
    x0, y0, pilot = origins[frame.source]
    x, y = frame.x, frame.y
    proj = np.load(rf.ROOT / "outputs/scoring_eval/T1/ink3d_L0.npy", mmap_mode="r")
    projection_crop = proj[y0+y:y0+y+rf.SIZE, x0+x:x0+x+rf.SIZE]
    mask = trace > 0
    with np.load(rf.ROOT / f"outputs/scorer_loss/{pilot}/s1_ds4_lab.npz") as labels:
        crop = np.s_[y:y+rf.SIZE, x:x+rf.SIZE]
        supervised = labels["sup"][crop] & mask
        label_fraction = float(labels["ink"][crop][supervised].mean()) if supervised.any() else None
    return dict(projection_mean=float(projection_crop[mask].astype(np.float64).mean() / 255),
                supervised_ink_fraction=label_fraction, supervised_trace_pixels=int(supervised.sum()),
                trace_pixels=int(mask.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reviews", type=Path)
    p.add_argument("--displaced-controls", action="store_true", help="also check translated copies of each drawing")
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--prompt", type=Path, default=Path(__file__).with_name("prompts") / "letter_verification_v1.txt")
    p.add_argument("--out", type=Path, default=rf.DEFAULT_OUT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    config = dict(model=args.model, prompt=args.prompt.read_text(), schema=Verification.model_json_schema(),
                  max_output_tokens=2000, detail="high", endpoint="responses", schema_name="letter_verification",
                  format_version=2)
    source = args.reviews.read_bytes()
    jobs = []
    for row in json.loads(source)["frames"]:
        frame = rf.Frame(**row["frame"])
        for i, letter in enumerate(row["letters_frame_xy"]):
            jobs.append((frame, i, "proposed", letter, row.get("source_sha256")))
            if args.displaced_controls:
                jobs.append((frame, i, "displaced", shifted(letter), row.get("source_sha256")))
    out = args.out / "verifications" / rf.digest(rf.encode([rf.digest(source), config, args.displaced_controls]))[:16]
    out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "requests"
    cache.mkdir(parents=True, exist_ok=True)

    def verify(job):
        frame, index, kind, letter, source_hash = job
        a = rf.images(frame)
        if source_hash and rf.digest(a.tobytes()) != source_hash:
            raise ValueError("source maps changed since passage review")
        raw_display, _, flip = rf.canonical(a)
        trace = drawing(letter)
        # The two raw images must stay identical when testing alternative proposals.
        display = np.concatenate((raw_display, (trace[:, ::-1] if flip else trace)[None]))
        image_id = rf.digest(display.tobytes())
        record = rf.get_review(client, cache, config, display, image_id, Verification)
        return dict(frame=asdict(frame), letter_index=index, kind=kind, letter_frame_xy=letter,
                    request_key=record["request_key"], display_mirrored=flip, **record["review"],
                    control_overlap=control_overlap(frame, trace))

    with rf.openai_client() as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(verify, jobs))
    counts = {k: dict(Counter(r["verdict"] for r in rows if r["kind"] == k)) for k in ("proposed", "displaced")}
    rf.atomic_json(out / "checks.json", dict(config=config, input_sha256=rf.digest(source), counts=counts, letters=rows))
    print(out / "checks.json", counts)


if __name__ == "__main__":
    try:
        main()
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {type(error).__name__} (HTTP {getattr(error, 'status_code', None)}, "
                 f"code {getattr(error, 'code', None)}, request {getattr(error, 'request_id', None)})")
    except ValidationError as error:
        sys.exit(f"invalid structured review ({error.error_count()} validation errors)")
