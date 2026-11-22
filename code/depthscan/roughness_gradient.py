"""Can a small smooth change to an ink map pass both frozen gates on reversed CT?"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parent))
from roughness_gate import (BASE, REV, SIZE, OUT, centres, crop_to_map, grid, letterseg, load_model,
                            permutations, raw_crop, source, windings)


def values(net, image, layouts):
    small=letterseg.pages.soft_rank(F.adaptive_avg_pool2d(image,192))
    rough=(small.diff(dim=-1).abs().mean()+small.diff(dim=-2).abs().mean())/2
    blocks=small.reshape(8,24,8,24).permute(0,2,1,3).reshape(64,24,24)
    frames=blocks[layouts].reshape(-1,8,8,24,24).permute(0,1,3,2,4).reshape(-1,1,192,192)
    views=torch.cat((frames,frames.flip(-1))).contiguous(memory_format=torch.channels_last)
    strength=centres(net,views).flatten(1).topk(40).values.sigmoid().mean(1).reshape(2,-1).mean(0)
    return strength[0]-strength[1:].mean(),rough


def experiment(net, raw, layouts, cap, cutoff, label, mask):
    source=torch.from_numpy(raw.copy())[None,None]
    def measure(image):
        with torch.no_grad():
            score,r=values(net,image,layouts[:8])
            arr=image[0,0].numpy()
            ap=float(average_precision_score(label[mask],arr[mask])) if mask is not None else None
            return dict(ocr=float(score),roughness=float(r),passes=bool(score>=cutoff and r<=cap),label_ap=ap)
    rows={"original":measure(source)}
    for constrained in (False,True):
        theta=torch.zeros((1,1,24,24),requires_grad=True)
        opt=torch.optim.Adam([theta],lr=.08)
        def render():
            residual=F.interpolate(theta.tanh(),size=source.shape[-2:],mode="bilinear",align_corners=False)
            return torch.clamp(source+.10*residual,0,1)
        for step in range(32):
            image=render()
            # Optimize with a disjoint shuffle bank. Evaluation always uses the original seven draws.
            train=layouts[[0,8+step%24]]
            score,rough=values(net,image,train)
            loss=-score
            if constrained:
                loss=loss+3*F.relu(rough/cap-.98)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        rows["bounded_roughness" if constrained else "ocr_only"]=measure(render())
    return rows


def main():
    gates=json.loads((OUT/"roughness_gate.json").read_text())["gates"]
    net=load_model(4).requires_grad_(False).eval()
    trials=[]
    for unit,_,valid,labels in windings():
        if unit not in ("w062","PHerc0841"):
            continue
        directory=source(unit)
        arrays={arm:np.load(directory/f"{arm}.npy",mmap_mode="r") for arm in (BASE,REV)}
        if unit=="PHerc0841":
            origin=json.loads((directory/"crop.json").read_text())["origin"]
            labels=tuple(crop_to_map(np.load(directory.parent/f"{n}96.npy",mmap_mode="r"),origin,arrays[BASE].shape)>.5
                         for n in ("lab","mask"))
        for y,x in grid(valid,SIZE)[::3]:
            target=None; mask=None
            if labels is not None:
                target,mask=(a[y:y+SIZE,x:x+SIZE] for a in labels)
                positive=target[mask].sum()
                if mask.sum()<10486 or min(positive,mask.sum()-positive)<256:
                    mask=None
            for arm,array in arrays.items():
                records=experiment(net,raw_crop(array,y,x),torch.from_numpy(permutations(y,x)),
                                   gates["rough"]["threshold"],gates["ocr"]["threshold"],target,mask)
                trials.append(dict(unit=unit,y=y,x=x,arm=arm,**records))
            print(unit,y,x,flush=True)
    out={"gates":gates,"trials":trials}
    (OUT/"roughness_gradient.json").write_text(json.dumps(out,indent=2))
    lines=["# Roughness during direct OCR optimization","",
           "The optimization used a bounded ±0.10 probability perturbation on a smooth 24 × 24 grid over each original 1,024 px detector frame. The frozen LetterSeg fold supplied the gradient. Each of 32 Adam updates used a rearrangement drawn from a separate bank, with both horizontal reflections. The constrained objective also penalized roughness above 98% of the frozen cutoff. The independent evaluation used the previously calibrated seven rearrangements and both original acceptance cutoffs.",
           "", "Every third geometry-selected frame on the two evaluation surfaces was included. Normal and reversed maps at a location had identical treatment. This image-space stress test measures how the rule behaves under direct optimization. It does not reproduce detector or surface-geometry training.",
           "", "| Surface and input | Frames | Original passes | OCR-only passes | Roughness-penalized passes | Mean penalized OCR gain |",
           "|---|---:|---:|---:|---:|---:|"]
    for unit in ("w062","PHerc0841"):
        for arm in (BASE,REV):
            g=[t for t in trials if t["unit"]==unit and t["arm"]==arm]
            p=[sum(t[k]["passes"] for t in g) for k in ("original","ocr_only","bounded_roughness")]
            delta=np.mean([t["bounded_roughness"]["ocr"]-t["original"]["ocr"] for t in g])
            lines.append(f"| {unit} {arm} | {len(g)} | {p[0]} | {p[1]} | {p[2]} | {delta:+.3f} |")
    rev=[t for t in trials if t["arm"]==REV]
    lines+=["",f"Across the reversed maps, {sum(t['original']['passes'] for t in rev)}/{len(rev)} originally passed both gates and {sum(t['bounded_roughness']['passes'] for t in rev)}/{len(rev)} passed after constrained optimization. The only change was a smooth perturbation of the existing predictions.",
            "", "Pixel-label AP is stored for PHerc0841 frames with adequate certainty coverage and examples of both classes. Input reversal is an imperfect no-signal control. Additional passes on reversed inputs provide evidence that the combined thresholds can reward edited images without additional CT evidence. [Per-frame outcomes](roughness_gradient.json) · [Archive calibration](roughness_gate.md)"]
    (OUT/"roughness_gradient.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
