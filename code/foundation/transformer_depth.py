"""Compare how a thin-token transformer projects ink through the sheet thickness."""
import argparse
from functools import partial
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import OUT, load_transfer, write_json
from transformer_model import DIM, VolumeTransformer
from transformer_transfer import fit_transfer, normalize_ct


PATCH = (4, 8, 8)
MODES = ("uniform", "attention", "skip")
FOLDER = OUT / "transformer_depth_run"


class RawProfile(nn.Module):
    """Per-pixel supervised baseline operating on the ordered sixteen CT samples."""
    def __init__(self):
        super().__init__()
        self.profile = nn.Sequential(nn.Conv2d(16, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        return self.profile(x[:, 0])[:, 0]


class DepthHead(nn.Module):
    def __init__(self, patch_shape, mode):
        super().__init__()
        self.planes = 16 // patch_shape[0]
        self.ink = nn.Linear(DIM, 64)
        self.weights = nn.Linear(DIM, 64) if mode in ("attention", "skip") else None
        if self.weights is not None:
            # Start at the uniform readout for a paired optimization comparison.
            nn.init.zeros_(self.weights.weight)
            nn.init.zeros_(self.weights.bias)
        self.skip = RawProfile() if mode == "skip" else None

    def forward(self, tokens, x):
        tokens = tokens.reshape(len(tokens), self.planes, 16, 16, DIM)
        ink = self.ink(tokens)
        if self.weights is None:
            pooled = ink.mean(1)
        else:
            weights = self.weights(tokens).float().softmax(1)
            pooled = (ink * weights).sum(1)
        scores = F.pixel_shuffle(pooled.permute(0, 3, 1, 2).contiguous(), 8)[:, 0]
        return scores if self.skip is None else scores + self.skip(x)


def depth_logits(encoder, head, ct):
    with torch.autocast(ct.device.type, dtype=torch.bfloat16, enabled=ct.is_cuda):
        x = normalize_ct(ct)
        if isinstance(head, RawProfile):
            return head(x).float()
        return head(encoder(x), x).float()


def main(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest, data = load_transfer()
    FOLDER.mkdir(exist_ok=True)
    write_json(FOLDER / "protocol.json", dict(patch_shape=list(PATCH), seeds=[0, 1, 2], ink_steps=400,
               budgets=["low", "full"], arms=["raw"] + [f"{arm}_{mode}" for mode in MODES
                   for arm in ("scratch", "outpaint")], primary="outpaint_skip minus scratch_skip",
               controls=["raw (per-pixel CT only)", "no skip", "uniform depth weights"],
               input="16 by 128 by 128 CT; four tokens across sheet thickness",
               pretraining_folder="transformer_thin_run", holdout=["PHerc0841", "PHerc1447"]))
    for seed in args.seeds:
        for low in (True, False):
            fit_transfer(nn.Identity(), "raw", seed, low, data, manifest, FOLDER,
                         head_factory=lambda _: RawProfile(), predict=depth_logits)
        for mode in MODES:
            for arm in ("scratch", "outpaint"):
                torch.manual_seed(seed)
                encoder = VolumeTransformer(PATCH).cuda()
                if arm == "outpaint":
                    file = OUT / "transformer_thin_run" / f"outpaint_{seed}_ssl.pt"
                    encoder.load_state_dict(torch.load(file, weights_only=True)["encoder"])
                for low in (True, False):
                    fit_transfer(encoder, f"{arm}_{mode}", seed, low, data, manifest, FOLDER,
                                 head_factory=partial(DepthHead, mode=mode), predict=depth_logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main(parser.parse_args())
