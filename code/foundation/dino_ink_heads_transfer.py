"""Apply preregistered head removals to the independent, unchanged native logistic reader."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino_ink_heads import DATA,OUT,ROOT,read,save,signed_regions
from dino_ink_heads_hooks import HeadHooks
from paris_transfer import open_encoder,sample_batch


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--reader",type=Path,default=ROOT/"outputs/foundation/paris_transfer/ps8_native.npz")
    p.add_argument("--batch",type=int,default=3)
    a=p.parse_args();torch.set_num_threads(2)
    reader=np.load(a.reader,allow_pickle=False)
    weights=reader["weights"];intercept=float(reader["intercept"])
    heads=read(a.out/"selection.json")
    ids=np.array(read(a.out/"target_indices.json"))
    coords,_=signed_regions(a.data)
    ct=np.load(a.data/"ct.npy",mmap_mode="r")
    model,_=open_encoder("ps8",ROOT/"models/dinovol_foundation/teacher.pt",
                         ROOT/"code/villa/dinovol",torch.device("cuda"))
    grid=tuple(s//8 for s in ct.shape[1:])
    results={}
    for key,head in [("intact",None),*zip(heads["roles"],heads["heads"])]:
        out=[]
        with nullcontext() if head is None else HeadHooks(model,grid,knockout=[tuple(head)]):
            for j in range(0,len(ids),a.batch):
                chosen=ids[j:j+a.batch]
                features=sample_batch(model,ct[chosen],coords[chosen],False,torch.device("cuda"))
                out.append(features@weights+intercept)
        results[key]=np.concatenate(out)
        print(key,results[key].shape,flush=True)
    # The source run can use a different GPU. Report rather than conceal rounding drift.
    official=reader["scores"][ids]
    residual=results["intact"]-official
    audit=dict(max_abs_difference=float(np.max(np.abs(residual))),
               rms_difference=float(np.sqrt(np.mean(residual**2))),
               correlation=float(np.corrcoef(results["intact"].ravel(),official.ravel())[0,1]))
    if audit["correlation"]<.995:
        raise ValueError(f"Control does not reproduce the registered logistic readout: {audit}")
    save(a.out/"transfer_reader_audit.json",audit)
    np.savez(a.out/"transfer_reader_scores.npz",index=ids,**results)

if __name__=="__main__":main()
