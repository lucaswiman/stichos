"""Blind OpenAI passage review of fixed ranked frames or a pair of registered maps.

Run with --help. All source coordinates refer to pixels on the 9.6 µm map grid.
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import numpy as np
from openai import OpenAI, OpenAIError
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/depthscan/terra_review"
PROMPT = Path(__file__).with_name("prompts") / "passage_review_v1.txt"
RANKS = ROOT / "outputs/scorer_loss/rank_models.json"
METRICS = ("c_argus", "mean_argus", "hp_argus_ink9um128")
SIZE = 1024
Point = Annotated[list[Annotated[int, Field(ge=0, le=1000)]], Field(min_length=2, max_length=2)]
Stroke = Annotated[list[Point], Field(min_length=2)]


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["approve", "abstain", "reject"]
    reason: str
    letters: Annotated[list[list[Stroke]], Field(max_length=4)]

    @model_validator(mode="after")
    def check_drawing(self):
        if self.verdict == "approve":
            if len(self.letters) < 2 or any(not letter for letter in self.letters):
                raise ValueError("approval requires at least two drawn letters")
            for letter in self.letters:
                for stroke in letter:
                    if len({tuple(p) for p in stroke}) < 2:
                        raise ValueError("degenerate stroke")
            if len({json.dumps(letter) for letter in self.letters}) != len(self.letters):
                raise ValueError("duplicate letter drawing")
        elif self.letters:
            raise ValueError("drawings require approval")
        return self


@dataclass(frozen=True)
class Frame:
    source: str
    maps: tuple[str, str]
    x: int
    y: int
    transform: str = "intact"


def ranked_frames(limit):
    rows = json.loads(RANKS.read_text())
    frames = {}
    for metric in METRICS:
        chosen = []
        for row in sorted((r for r in rows if math.isfinite(r[metric])), key=lambda r: -r[metric]):
            seg, x, y = row["seg"], row["x"], row["y"]
            if any(s == seg and abs(x - xx) < SIZE and abs(y - yy) < SIZE for s, xx, yy in chosen):
                continue
            chosen.append((seg, x, y))
            scroll, segment = seg.split(" ", 1)
            prefix = f"data/unread_preds/maps96/{scroll}_{segment.split('-')[0]}"
            frame = Frame(seg, (prefix + "_argus.npy", prefix + "_ink9um128.npy"), x, y)
            frames.setdefault(frame, {})[metric] = len(chosen)
            if len(chosen) == limit:
                break
    return frames


def control_frames():
    result = {}
    for region, x, y in (("r1", 1120, 0), ("r2", 256, 128)):
        paths = tuple(f"outputs/letters_truth/s1maps/{name}_{region}.npy" for name in ("argus", "ink9um"))
        for variant in ("intact", "shuffle"):
            result[Frame("Paris4 " + region, paths, x, y, variant)] = {}
        if region == "r1":
            result[Frame("Paris4 " + region, paths, x, y, "blank")] = {}
    prefix = "data/pherc1447_ymn_w058/maps/"
    for detector in ("argus", "extend1_050"):
        result[Frame("w058 " + detector, (prefix + detector + ".npy", prefix + "ink9um.npy"), 2048, 2560)] = {}
    return result


def grayscale_crop(path, x, y):
    path = ROOT / path
    if path.suffix.lower() == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)[y:y + SIZE, x:x + SIZE]
        if a.shape != (SIZE, SIZE):
            raise ValueError(f"incomplete {SIZE}px frame in {path} at {(x, y)}")
        if a.dtype.kind == "f":
            if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise ValueError(f"expected finite probabilities in {path}")
            a = np.rint(a.astype(np.float32) * 255).astype(np.uint8)
        elif a.dtype != np.uint8:
            raise ValueError(f"expected probabilities or uint8 grayscale in {path}")
    else:
        with Image.open(path) as im:
            if im.mode != "L":
                raise ValueError(f"expected 8-bit grayscale image in {path}")
            a = np.asarray(im)[y:y + SIZE, x:x + SIZE]
    if a.shape != (SIZE, SIZE):
        raise ValueError(f"incomplete {SIZE}px frame in {path} at {(x, y)}")
    return a


def images(frame):
    a = np.stack([grayscale_crop(path, frame.x, frame.y) for path in frame.maps])
    if frame.transform == "blank":
        a.fill(0)
    if frame.transform == "shuffle":
        # Permute identical 32px blocks in both views. Local intensity and registration survive.
        n = SIZE // 32
        patches = a.reshape(2, n, 32, n, 32).transpose(0, 1, 3, 2, 4).reshape(2, n*n, 32, 32)
        perm = np.random.default_rng(7).permutation(n*n)
        a = patches[:, perm].reshape(2, n, n, 32, 32).transpose(0, 1, 3, 2, 4).reshape(2, SIZE, SIZE)
    return a


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def atomic_json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def canonical(a):
    # Mirroring either input pair yields the same two images and request key.
    original, reflected = digest(a.tobytes()), digest(a[:, :, ::-1].tobytes())
    flip = reflected < original
    return (a[:, :, ::-1] if flip else a), min(original, reflected), flip


def png_part(a):
    stream = io.BytesIO()
    Image.fromarray(a).save(stream, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": url, "detail": "high"}


def get_review(client, cache, config, a, image_id, result_type=Review):
    key = digest(encode([config, image_id]))
    path = cache / (key + ".json")
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            parts = [{"type": "input_text", "text": config["prompt"]}, *(png_part(im) for im in a)]
            r = client.responses.create(
                model=config["model"], input=[{"role": "user", "content": parts}],
                text={"format": {"type": "json_schema", "name": config.get("schema_name", "passage_review"), "strict": True,
                                 "schema": config["schema"]}}, store=False,
                prompt_cache_options={"mode": "explicit"}, max_output_tokens=config["max_output_tokens"])
            if r.status != "completed" or not r.output_text:
                raise RuntimeError(f"review incomplete ({r.status}, response {r.id})")
            decision = result_type.model_validate_json(r.output_text)
            atomic_json(path, dict(review=decision.model_dump(), request_key=key, image_sha256=image_id,
                                   response_id=r.id, model=r.model, usage=r.usage.model_dump() if r.usage else {}))
        record = json.loads(path.read_text())
        result_type.model_validate(record["review"])
    return record


def local_letters(review, flip):
    def pixel(v):
        return round(v * (SIZE - 1) / 1000)
    return [[[[SIZE - 1 - pixel(x) if flip else pixel(x), pixel(y)] for x, y in stroke]
             for stroke in letter] for letter in review["letters"]]


def overlay(path, a, letters):
    canvas = Image.new("RGB", (SIZE * 2, SIZE))
    for i, im in enumerate(a):
        canvas.paste(Image.fromarray(im), (i * SIZE, 0))
    draw = ImageDraw.Draw(canvas)
    for letter, color in zip(letters, ("#26e9dd", "#ffad36", "#f37dd9", "#78ff81")):
        for line in letter:
            for offset in (0, SIZE):
                draw.line([(x + offset, y) for x, y in line], fill=color, width=3)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
        canvas.save(tmp, format="PNG")
    Path(tmp.name).replace(path)


def openai_client():
    return OpenAI(api_key=(Path.home() / ".secrets/OPENAI_API_KEY").read_text().strip(),
                  base_url="https://api.openai.com/v1", timeout=180, max_retries=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--controls-only", action="store_true")
    group.add_argument("--ranked-only", action="store_true")
    group.add_argument("--pair", nargs=2, metavar=("MAP_A", "MAP_B"), help="registered .npy or grayscale image files")
    p.add_argument("--x", type=int, default=0, help="custom pair crop origin")
    p.add_argument("--y", type=int, default=0)
    p.add_argument("--top", type=int, default=10, help="non-overlapping frames per ranking across the archive")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default="gpt-6.1-terra")
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if min(args.top, args.workers) < 1 or min(args.x, args.y) < 0:
        p.error("top and workers must be positive and crop origins nonnegative")
    if not args.pair and (args.x or args.y):
        p.error("custom coordinates require --pair")
    if args.pair:
        frames = {Frame("custom", tuple(str(Path(p).resolve()) for p in args.pair), args.x, args.y): {}}
    else:
        frames = {} if args.ranked_only else control_frames()
        if not args.controls_only:
            frames.update(ranked_frames(args.top))
    config = dict(model=args.model, prompt=args.prompt.read_text(), schema=Review.model_json_schema(),
                  max_output_tokens=4000, detail="high", endpoint="responses", format_version=1)
    # Preserve the run if maps are regenerated under the same filenames and ranks.
    manifest = [{"frame": asdict(f), "ranks": ranks, "source_sha256": digest(images(f).tobytes())}
                for f, ranks in frames.items()]
    run = args.out / "runs" / digest(encode([config, manifest]))[:16]
    cache = args.out / "requests"
    run.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    def review_one(item):
        frame, entry = item
        a = images(frame)
        if digest(a.tobytes()) != entry["source_sha256"]:
            raise ValueError(f"source changed during review of {frame.source}")
        display, image_id, flip = canonical(a)
        record = get_review(client, cache, config, display, image_id)
        decision = record["review"]
        letters = local_letters(decision, flip)
        row = dict(**entry, image_sha256=image_id, request_key=record["request_key"],
                   display_mirrored=flip, verdict=decision["verdict"], reason=decision["reason"],
                   letters_frame_xy=letters)
        if letters:
            name = digest(encode([row["request_key"], asdict(frame), flip]))[:16] + ".png"
            overlay(run / name, a, letters)
            row["overlay"] = name
        print(frame.source, frame.x, frame.y, frame.transform, decision["verdict"], flush=True)
        return row

    atomic_json(run / "manifest.json", {"config": config, "frames": manifest})
    with openai_client() as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(review_one, zip(frames, manifest)))
    counts = {metric: dict(Counter(r["verdict"] for r in rows if metric in r["ranks"])) for metric in METRICS}
    atomic_json(run / "reviews.json", {"arms": counts, "frames": rows})
    print(run / "reviews.json", counts, flush=True)


if __name__ == "__main__":
    try:
        main()
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {type(error).__name__} (HTTP {getattr(error, 'status_code', None)}, "
                 f"code {getattr(error, 'code', None)}, request {getattr(error, 'request_id', None)})")
    except ValidationError as error:
        sys.exit(f"invalid structured review ({error.error_count()} validation errors)")
