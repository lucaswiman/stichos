"""Pretrain a six-block transformer using six scrolls and unlabeled Paris 4 CT."""
import json

import numpy as np
import torch

from crackle_probe import PILOTS
from train_cubes import OUT as FOUNDATION, sample_ids, write_json
from train_transformer import BATCH, STEPS, VolumeTransformer, pretrain

RUN = FOUNDATION / "crackle_transformer"
SEEDS = (0, 1, 2)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base = np.load(FOUNDATION/"ssl_ct.npy",mmap_mode="r")
    manifest = json.loads((FOUNDATION/"manifest.json").read_text())
    owners = np.array([v["object"] for v in manifest["ssl"]])
    groups = [np.flatnonzero(owners==v) for v in sorted(set(owners))]
    assert len(groups)==6 and "PHercParis4" not in owners
    # No trace or supervision files are opened. Leave 256 working pixels between
    # the training slabs and this crop's boundary, including its overlap with r8.
    vol = np.load(PILOTS/"pilot_r7/s1_ds4_16pl.npy",mmap_mode="r")
    coords = [(y,x) for y in range(256,len(vol)-383,128) for x in range(256,vol.shape[1]-383,128)
              if (vol[y:y+128,x:x+128,8]>0).mean()>.98]
    rng = np.random.default_rng(6319)
    sites = [coords[i] for i in rng.permutation(len(coords))[:192]]
    assert len(sites)==192
    paris = np.stack([vol[y:y+128,x:x+128] for y,x in sites])
    combined = torch.from_numpy(np.concatenate([base,paris])).permute(0,3,1,2)[:,None].cuda()
    groups.append(np.arange(len(base),len(combined)))
    val = torch.from_numpy(np.load(FOUNDATION/"surface_val_ct.npy")).cuda()[:,None]
    val_owners = np.array([r["object"] for r in json.loads((FOUNDATION/"surface_val_coords.json").read_text())])
    folder = RUN/"seven_scrolls"
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(721+seed)
        draw = np.array([sample_ids(groups,rng,BATCH) for _ in range(STEPS)])
        write_json(folder/f"exposure_{seed}.json",dict(sources=[*sorted(set(owners)),"PHercParis4"],
            draws_by_source=[int(np.isin(draw,g).sum()) for g in groups],r7_yx=sites,
            distinct_paris=len(np.unique(draw[draw>=len(base)])),steps=STEPS))
        pretrain(VolumeTransformer().cuda(),"outpaint",seed,folder,combined,groups,val,val_owners)


if __name__=="__main__":
    main()
