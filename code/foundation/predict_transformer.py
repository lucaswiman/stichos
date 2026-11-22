"""Score measured surface CT stacks using an ink-fine-tuned cubic or thin ViT."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import OUT
from transformer_model import VolumeTransformer
from transformer_transfer import InkHead, ink_logits


@torch.inference_mode()
def predict(input_path, output_path, checkpoint, batch, device, probabilities=False):
    if input_path.resolve() == output_path.resolve() or output_path.exists():
        raise ValueError(f"Choose a new output file: {output_path}")
    source = np.load(input_path, mmap_mode="r", allow_pickle=False)
    single = source.ndim == 3
    stacks = source[None] if single else source
    if stacks.ndim != 4 or stacks.shape[1:] != (128, 128, 16) or len(stacks) == 0:
        raise ValueError("Expected [128,128,16] or [N,128,128,16] measured CT, ordered from first to last depth plane")
    if batch < 1 or not np.issubdtype(stacks.dtype, np.number):
        raise ValueError("Expected a positive batch size and numeric CT")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "encoder" not in weights or "head" not in weights or "embed.weight" not in weights["encoder"]:
        raise ValueError("Expected a fine-tuned flat-patch encoder and ordered-depth ink head")
    if probabilities:
        calibration = weights.get("calibration")
        if not calibration:
            raise ValueError("Probability output needs a checkpoint with donor-fitted calibration")
        slope, intercept = float(calibration["slope"]), float(calibration["intercept"])
        if slope <= 0 or not np.isfinite([slope, intercept]).all():
            raise ValueError("Invalid probability calibration in checkpoint")
    voxels_per_token = weights["encoder"]["embed.weight"].shape[1]
    if voxels_per_token not in (256, 512):
        raise ValueError("Expected 4×8×8 or 8×8×8 input patches")
    patch = (voxels_per_token // 64, 8, 8)
    encoder, head = VolumeTransformer(patch), InkHead(patch)
    encoder.load_state_dict(weights["encoder"], strict=True)
    head.load_state_dict(weights["head"], strict=True)
    encoder.to(device).eval()
    head.to(device).eval()
    shape = (len(stacks), 128, 128)
    result = np.empty(shape, dtype=np.float32)
    for first in range(0, len(stacks), batch):
        data = np.array(stacks[first:first+batch], dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError(f"Missing CT values in batch starting at {first}")
        ct = torch.from_numpy(data).to(device).permute(0, 3, 1, 2)[:, None]
        scores = ink_logits(encoder, head, ct)
        if probabilities:
            scores = torch.sigmoid(scores * slope + intercept)
        result[first:first+batch] = scores.cpu().numpy()
    output_path.parent.mkdir(exist_ok=True, parents=True)
    with output_path.open("xb") as output:
        np.save(output, result[0] if single else result, allow_pickle=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Measured grayscale surface CT array in height, width, depth order")
    p.add_argument("output", type=Path, help="New .npy file for dense ink scores")
    p.add_argument("--probabilities", action="store_true", help="Emit donor-calibrated ink probabilities")
    p.add_argument("--checkpoint", type=Path, help="Defaults to the seen-scroll head-only model for probabilities, or the original outpainting model for logits")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    default = "seen_scroll_run/both/head_0.pt" if args.probabilities else "transformer_run/outpaint_0_low_tune.pt"
    predict(args.input, args.output, args.checkpoint or OUT / default, args.batch, args.device, args.probabilities)
