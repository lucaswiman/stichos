"""Compare flat and nested 3-D tokenizers on alternating source-only CT tasks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cubes import DATA, OUT, atomic, sample_ids, write_json
from train_transformer import Completion, donor_permutation, surface_target
from transformer_hierarchy import GeometricDecoder, Neighbourhood, NestedVolumeTransformer
from transformer_model import DEPTH, DIM, HEADS, VolumeTransformer
from transformer_transfer import BATCH, STEPS as INK_STEPS, fit_transfer


SHAPES = {"cube": (48, 48, 48), "outpaint": (16, 128, 128)}
EXCLUDED = {"PHerc0841", "PHerc1447", "PHerc1451"}


def read_json(path):
    return json.loads(path.read_text())


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_array(path):
    # Copy-on-write mapping keeps the backing file immutable and avoids a RAM copy.
    return torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))


def surface_tensor(nhwd):
    if nhwd.ndim != 4 or tuple(nhwd.shape[1:]) != (128, 128, 16):
        raise ValueError(f"Expected [N,128,128,16], got {tuple(nhwd.shape)}")
    return nhwd.permute(0, 3, 1, 2).unsqueeze(1)


class BatchArray:
    """Index the CPU corpus first and transfer just the requested batch to CUDA."""
    def __init__(self, array, device):
        self.array, self.device = array, device

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.cpu()
        return self.array[index].to(self.device)

    def __len__(self):
        return len(self.array)

    def split(self, size):
        for batch in self.array.split(size):
            yield batch.to(self.device)


class SourceData:
    """Source-only train pools. Load surface validation only when scoring."""
    def __init__(self, root, manifest):
        self.root, self.manifest = root, manifest
        corpus = root / "corpus"
        if root.resolve() == OUT.resolve() and not corpus.exists():
            corpus = DATA / "corpus"
        cubes, owners, held = [], [], []
        cube_split_hash = hashlib.sha256()
        for name, count, _ in read_json(root / "cube_inventory.json"):
            if not count:
                continue
            if name in EXCLUDED:
                raise ValueError(f"Excluded specimen in cube training inventory: {name}")
            with np.load(corpus / (name + ".npz"), allow_pickle=False) as archive:
                keys = [tuple(k) for k in archive["keys"]]
                last_two = set(list(dict.fromkeys(keys))[-2:])
                if len(set(keys) - last_two) < 1:
                    continue
                values = archive["ct"]
                if len(values) != count or len(values) != len(keys) or values.shape[1:] != SHAPES["cube"]:
                    raise ValueError(f"Cube inventory does not match {name}")
                cubes.append(values)
                owners.extend([name] * len(keys))
                held.extend(k in last_two for k in keys)
                cube_split_hash.update(name.encode() + archive["keys"].tobytes())
        self.cubes = torch.from_numpy(np.concatenate(cubes)).unsqueeze(1)
        self.cube_owners = np.asarray(owners)
        self.held = np.asarray(held, dtype=bool)
        self.train = {"cube": self.cubes, "outpaint": surface_tensor(read_array(root / "ssl_ct.npy"))}
        self.groups = {"cube": [np.flatnonzero((self.cube_owners == o) & ~self.held)
                                for o in sorted(set(owners))]}
        surf_owners = np.asarray([r["object"] for r in manifest["ssl"]])
        if set(surf_owners) & EXCLUDED or len(surf_owners) != len(self.train["outpaint"]):
            raise ValueError("Invalid source-only surface manifest")
        self.groups["outpaint"] = [np.flatnonzero(surf_owners == o) for o in sorted(set(surf_owners))]
        self.cube_split_hash = cube_split_hash.hexdigest()
        self._surface_validation = None

    def validation(self, arm):
        if arm == "cube":
            return self.cubes[self.held], self.cube_owners[self.held]
        if self._surface_validation is None:
            val_path = self.root / "surface_val_ct.npy"
            if val_path.exists():
                val = read_array(val_path)
                coords = read_json(self.root / "surface_val_coords.json")
            elif self.root.resolve() == OUT.resolve():
                from context_checks import unseen
                val, coords = unseen(self.manifest)
                val = val.cpu()
            else:
                raise FileNotFoundError(f"Missing {val_path} or surface_val_coords.json")
            if tuple(val.shape[1:]) != (16, 128, 128) or len(val) != len(coords):
                raise ValueError("Invalid held-out surface stack shape or coordinate count")
            source = {(r["segment"], r["y"]//128, r["x"]//128) for r in self.manifest["ssl"]}
            for row in coords:
                if row["object"] in EXCLUDED or any(
                    (row["segment"], row["y"]//128 + dy, row["x"]//128 + dx) in source
                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                ):
                    raise ValueError("Surface validation overlaps training or uses an excluded object")
            self._surface_validation = val.unsqueeze(1), np.asarray([r["object"] for r in coords])
        return self._surface_validation


def transfer_data(root, device):
    return {f"{split}_{kind}": BatchArray(
        surface_tensor(read_array(root / f"{split}_ct.npy")) if kind == "ct"
        else read_array(root / f"{split}_label.npy"), device)
        for split in ("train", "eval") for kind in ("ct", "label")}


def fresh(family, seed, device):
    torch.manual_seed(seed)
    return (VolumeTransformer() if family == "plain" else NestedVolumeTransformer()).to(device)


def build_tasks(device):
    tasks = {arm: Completion(arm, (8, 8, 8), device) for arm in SHAPES}
    geometry = {arm: Neighbourhood(t, SHAPES[arm]).to(device) for arm, t in tasks.items()}
    return tasks, geometry


def predict(model, decoder, task, geometry, known):
    features = model.encode(known, task.encoder_pos)
    return decoder(features, geometry, task.arm)


@torch.inference_mode()
def validate(model, decoder, tasks, geometry, source, device, smoke):
    model.eval()
    decoder.eval()
    result = {}
    for arm, task in tasks.items():
        val, owners = source.validation(arm)
        shifted = donor_permutation(owners)
        n = min(len(val), BATCH) if smoke else len(val)
        errors = np.zeros(4)
        for start in range(0, n, BATCH):
            ix = np.arange(start, min(start + BATCH, n))
            known, target = task.values(val[ix].to(device))
            wrong, _ = task.values(val[shifted[ix]].to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = predict(model, decoder, task, geometry[arm], known)
                q = predict(model, decoder, task, geometry[arm], wrong)
            # Nearest measured token copied in its original within-token voxel order.
            copied = known[:, geometry[arm].index[:, 0]]
            if arm == "outpaint":
                copied = surface_target(copied, task.patch)
            losses = [task.loss(v, target) for v in (p, q, torch.zeros_like(p), copied)]
            errors += torch.stack(losses).cpu().numpy() * len(ix)
        result[arm] = dict(zip(("validation_loss","wrong_context_loss","zero_loss","nearest_loss"),
                               (errors/n).tolist()), examples=n)
    return result


def run_ssl(model, source, folder, seed, steps, smoke, device):
    output = folder / f"joint_{seed}_ssl.pt"
    record = output.with_suffix(".json")
    progress = folder / f"joint_{seed}_resume.pt"
    if not smoke and output.exists() and record.exists():
        model.load_state_dict(torch.load(output, map_location=device, weights_only=True)["encoder"])
        return read_json(record)["seconds"]
    tasks, geometry = build_tasks(device)
    torch.manual_seed(2100 + seed)
    decoder = GeometricDecoder({a:t.weight.shape[-1] for a,t in tasks.items()}).to(device)
    params = [*model.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=.05, fused=True)
    rng = {a: np.random.default_rng(721 + seed + 10000*i) for i,a in enumerate(SHAPES)}
    start_step, previous = 0, 0.
    history = []
    if not smoke and progress.exists():
        state = torch.load(progress, weights_only=True, map_location=device)
        model.load_state_dict(state["encoder"])
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, previous, history = state["step"],state["seconds"],state["history"]
        for arm, g in rng.items():
            g.bit_generator.state = state["rng"][arm]
        del state
    model.train()
    decoder.train()
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(start_step, steps):
        arm = "cube" if i%2 == 0 else "outpaint"
        g, task = rng[arm], tasks[arm]
        ids = sample_ids(source.groups[arm], g, BATCH)
        volume = source.train[arm][ids].to(device)
        if arm == "cube":
            volume = volume.permute(0, 1, *g.permutation([2, 3, 4]).tolist())
        elif (i//2)%2:
            volume = volume.flip((-1,))
        known, target = task.values(volume)
        warmup = min(80, max(1, steps//4))
        rate = min((i+1)/warmup, 1.)*(.1+.9*(1+math.cos(
            math.pi*max(0,i+1-warmup)/max(1,steps-warmup)))/2)
        optimizer.param_groups[0]["lr"] = 3e-4*rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            estimate = predict(model, decoder, task, geometry[arm], known)
            loss = task.loss(estimate, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if i%200 in (0,1) or i+1==steps:
            value = loss.detach().item()
            if not math.isfinite(value):
                raise FloatingPointError(f"{arm}: nonfinite loss {value}")
            history.append([i+1,arm,value])
            print("joint",folder.name,seed,arm,i+1,round(value,4),flush=True)
        if not smoke and (i+1)%400==0 and i+1<steps:
            torch.cuda.synchronize()
            state = dict(step=i+1, seconds=previous+time.monotonic()-start, history=history,
                         encoder=model.state_dict(),decoder=decoder.state_dict(),optimizer=optimizer.state_dict(),
                         rng={a:g.bit_generator.state for a,g in rng.items()})
            atomic(progress,lambda f:torch.save(state,f))
    torch.cuda.synchronize()
    seconds = previous+time.monotonic()-start
    metrics = validate(model,decoder,tasks,geometry,source,device,smoke)
    print("source validation",folder.name,seed,metrics,flush=True)
    result = dict(steps=steps, steps_per_task=steps//2,batch=BATCH,seconds=seconds,
                  validation=metrics, training_loss=history,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
    if smoke:
        write_json(folder/f"source_smoke_{seed}.json", result)
    else:
        atomic(output,lambda f:torch.save(dict(encoder=model.state_dict(),decoder=decoder.state_dict()),f))
        write_json(record,result)
        progress.unlink(missing_ok=True)
    return seconds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=OUT)
    p.add_argument("--output-root",type=Path,default=OUT)
    p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--models",nargs="+",choices=("plain","nested"),default=["plain","nested"])
    p.add_argument("--steps",type=int,default=3200)
    p.add_argument("--smoke-only",action="store_true",help="Four source-only updates plus bounded source validation")
    p.add_argument("--pretrain-only",action="store_true")
    p.add_argument("--time-matched",action="store_true",help="Also train scratch for the measured SSL duration")
    args=p.parse_args()
    if args.steps < 2 or args.steps%2:
        p.error("--steps must be even and at least 2")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 support is required.")
    device=torch.device("cuda")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    root, out = args.data_root, args.output_root
    manifest=read_json(root/"manifest.json")
    if {r["object"] for r in manifest["train"]} != {"PHerc0814","PHerc0009B"}:
        raise ValueError("Unexpected donor objects")
    source=SourceData(root,manifest)
    data=None
    for seed in args.seeds:
        for family in args.models:
            folder=out / f"joint_{family}_run"
            folder.mkdir(exist_ok=True,parents=True)
            model=fresh(family,seed,device)
            config=dict(model=family,global_patch=[8,8,8],subtoken=[4,4,4] if family=="nested" else None,
                        local_blocks=int(family=="nested"),local_width=48 if family=="nested" else None,
                        global_blocks=DEPTH,heads=HEADS,width=DIM,encoder_parameters=sum(p.numel() for p in model.parameters()),
                        decoder="shared 16-nearest observed parents, learned distance-biased cross-attention; two output heads",
                        pretrain_steps=args.steps,steps_per_task=args.steps//2,batch=BATCH,ink_steps=INK_STEPS,
                        objective_order=["cube","outpaint"],sampling="uniform object then uniform eligible source crop",
                        mask_normalization="visible parents only",cube_split_sha256=source.cube_split_hash,
                        manifest_sha256=file_digest(root/"manifest.json"),cube_train=int((~source.held).sum()),
                        cube_holdout=int(source.held.sum()),surface_train=len(source.train["outpaint"]),
                        code_sha256={n:file_digest(Path(__file__).with_name(n)) for n in
                                     ("train_joint_transformer.py","transformer_hierarchy.py","train_transformer.py",
                                      "transformer_model.py","transformer_transfer.py","train_surface.py","train_cubes.py")},
                        pytorch=str(torch.__version__),device=torch.cuda.get_device_name(device))
            protocol=folder/("smoke_protocol.json" if args.smoke_only else "protocol.json")
            if protocol.exists() and read_json(protocol)!=config:
                raise ValueError(f"Protocol changed in {folder}. Select a new --output-root.")
            write_json(protocol,config)
            torch.cuda.reset_peak_memory_stats()
            elapsed=run_ssl(model,source,folder,seed,4 if args.smoke_only else args.steps,args.smoke_only,device)
            if args.smoke_only or args.pretrain_only:
                continue
            if data is None:
                data=transfer_data(root,device)
            for arm in (["joint","scratch","matched"] if args.time_matched else ["joint","scratch"]):
                initial=model if arm=="joint" else fresh(family,seed,device)
                for low in (True,False):
                    fit_transfer(initial,arm,seed,low,data,manifest,folder,
                                 extra_seconds=elapsed if arm=="matched" else 0.)

if __name__=="__main__":
    main()
