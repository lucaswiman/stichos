"""Plot the held-out frame with the largest score increase on reverse-order adaptation."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import letterseg_interpret as study


@torch.inference_mode()
def main():
    report = json.loads((study.OUT / "letterseg_interpret.json").read_text())
    raw, corrupt = study.BASE, "extend1_150_rev"
    pairs = report["frames"][study.HELDOUT]
    loc = max(pairs, key=lambda key: pairs[key][corrupt]["score"] - pairs[key][raw]["score"])
    y, x = map(int, loc.split(","))
    channels = report["patch_channels"]
    torch.set_num_threads(2)
    net = study.letterseg.LetterSeg(load=False).eval()
    net.load_state_dict(torch.load(study.OUT.parent / "letterseg/foldA.pt", map_location="cpu", weights_only=True))
    maps, _, _ = study.open_winding(study.HELDOUT)
    states = {arm: study.read_frame(net, maps[arm], y, x, "cpu", 4, 1)["d2"] for arm in (raw, corrupt)}

    def centres(state):
        p = net.ctr(state)[:, 0].sigmoid()
        return ((p[0] + p[1].flip(-1)) / 2).numpy()

    fig, axs = plt.subplots(2, 3, figsize=(10.8, 7.6), layout="constrained")
    for ax, title in zip(axs[0], ("Detector map", "Letter-centre probability", "Change after channel swap")):
        ax.set_title(title, fontsize=12)
    for i, (arm, donor, label) in enumerate(((raw, corrupt, "Raw Argus"), (corrupt, raw, "Adapted, reversed input"))):
        crop = maps[arm][y:y+study.SIZE, x:x+study.SIZE]
        base = centres(states[arm])
        swapped = states[arm].clone()
        swapped[:, channels] = states[donor][:, channels]
        delta = centres(swapped) - base
        axs[i, 0].imshow(crop.astype(np.float32), cmap="gray", vmin=0, vmax=1)
        p = axs[i, 1].imshow(base, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        d = axs[i, 2].imshow(delta, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        axs[i, 0].set_ylabel(label + "\ncontrast " + f'{pairs[loc][arm]["score"]:+.3f}', fontsize=10)
        for ax in axs[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(p, ax=axs[:, 1], orientation="horizontal", shrink=.8, label="Centre probability")
    fig.colorbar(d, ax=axs[:, 2], orientation="horizontal", shrink=.8, label="Change in probability")
    fig.suptitle(f"PHerc. 1447, w062   ·   x {x}, y {y}   ·   same 9.83 mm field", fontsize=14)
    fig.savefig(study.OUT / "letterseg_interpret_example.png", dpi=150)
    print(f"Selected w062 x={x}, y={y}; contrast raw={pairs[loc][raw]['score']:.3f}, "
          f"reversed adaptation={pairs[loc][corrupt]['score']:.3f}.")


if __name__ == "__main__":
    main()
