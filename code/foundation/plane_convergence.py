"""Resume the two main CT runs and test a per-target validation plateau."""

import argparse
import json

import numpy as np
import torch
from plane_depth_corpus import Bank
from plane_depth_train import losses, save
from plane_scale_train import BANK, BATCH, batch, init, model_for, write_json
from plane_scale_train import OUT as SCALE

OUT = SCALE.parent / "plane_convergence"
SOURCE = SCALE / "extended"
SIZES = ("medium", "large")
START = 76800
CHECK = 400
WINDOW = 1600
WARM = 6400
MIN_IMPROVEMENT = 0.005
PATIENCE = 3


def bank_and_fixed():
    bank = Bank(BANK)
    bank.fixed = torch.tensor([-19.2, 0.0, 19.2], device=bank.device)
    init(73917)
    rng = np.random.default_rng(73917)
    return bank, [batch(bank, True, rng, BATCH) for _ in range(24)]


@torch.inference_mode()
def evaluate(net, batches):
    return (
        torch.stack([losses(net, x, targets) for x, targets in batches])
        .mean(0)
        .tolist()
    )


def run(patient=False):
    folder = OUT / "patient" if patient else OUT
    folder.mkdir(exist_ok=True, parents=True)
    archive = torch.load(SOURCE / "resume.pt", map_location="cpu", weights_only=False)
    assert archive["step"] == START
    original = json.loads((SOURCE / "curve.json").read_text())
    bank, validation = bank_and_fixed()
    null = torch.tensor(original["null"], device="cuda")
    nets, opts = {}, {}
    for size in SIZES:
        policies = (
            (("decay", 1e-4),) if patient else (("constant", 4e-4), ("decay", 1e-4))
        )
        for policy, lr in policies:
            k = f"{size}_{policy}"
            net = model_for(size).cuda()
            net.load_state_dict(archive["nets"][size])
            opt = torch.optim.AdamW(
                net.parameters(), lr=lr, weight_decay=0.01, fused=True
            )
            # Loading an optimizer twice must give the two branches independent moment buffers.
            opt.load_state_dict(archive["opts"][size])
            opt.param_groups[0]["lr"] = lr
            nets[k], opts[k] = net, opt
        check = evaluate(net, validation)
        np.testing.assert_allclose(
            check, original["history"][-1]["validation"][size], rtol=5e-5, atol=1e-7
        )
    rng = np.random.default_rng()
    rng.bit_generator.state = archive["numpy"]
    torch.cuda.set_rng_state(archive["cuda"])
    del archive
    history, stops, anchor, quiet = [], {}, {}, dict.fromkeys(SIZES, 0)
    active = list(nets)
    training = {k: torch.zeros_like(null) for k in active}
    step = START
    while active:
        step += 1
        offset = step - START
        x, targets = batch(bank, False, rng, BATCH)
        for k in active:
            opt, model = opts[k], nets[k]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                value = losses(model, x, targets)
            (value / null).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            training[k] += value.detach()
        if offset % CHECK:
            continue
        val = {k: evaluate(nets[k], validation) for k in active}
        history.append(
            {
                "step": step,
                "validation": val,
                "train": {k: (training[k] / CHECK).tolist() for k in active},
                "lr": {k: opts[k].param_groups[0]["lr"] for k in active},
            }
        )
        for k in active:
            training[k].zero_()
        if offset % WINDOW == 0:
            for k in active.copy():
                size, policy = k.split("_")
                if offset == WARM:
                    save(folder / f"{k}_{step}.pt", nets[k].state_dict())
                    if policy == "constant":
                        active.remove(k)
                    elif not patient:
                        opts[k].param_groups[0]["lr"] = 2.5e-5
                if policy == "constant" or offset <= WARM:
                    continue
                means = np.mean(
                    [row["validation"][k] for row in history[-(WINDOW // CHECK) :]],
                    axis=0,
                )
                if k not in anchor:
                    anchor[k] = means
                    quiet[size] = 0
                else:
                    better = means < anchor[k] * (1 - MIN_IMPROVEMENT)
                    quiet[size] = 0 if better.any() else quiet[size] + 1
                    anchor[k] = np.where(better, means, anchor[k])
                save(folder / f"{k}_{step}.pt", nets[k].state_dict())
                if quiet[size] >= PATIENCE:
                    if patient and opts[k].param_groups[0]["lr"] == 1e-4:
                        opts[k].param_groups[0]["lr"] = 2.5e-5
                        del anchor[k]
                        quiet[size] = 0
                    else:
                        stops[size] = step
                        active.remove(k)
            print(step, "validation", val, "quiet", quiet, "stopped", stops, flush=True)
        write_json(
            folder / "continuation.json",
            {"history": history, "stops": stops, "start": START},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--patient",
        action="store_true",
        help="Wait for a plateau at both continuation learning rates.",
    )
    run(parser.parse_args().patient)
