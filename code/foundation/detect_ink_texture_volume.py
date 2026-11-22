"""Apply a trained local ink reader to an aligned 12-plane, 8 µm CT surface volume."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile
import torch
from ink_generalization_data import RUN
from ink_generalization_model import Model, norm


@torch.inference_mode()
def dense(model, vol, device, batch_size=32):
    if vol.ndim!=3 or vol.shape[0]!=12:
        raise ValueError("Expected a z,y,x array with 12 surface-normal CT planes")
    h,w=vol.shape[1:]
    # Centers lie at multiples of 32, matching the experimental lattice on its measured subset.
    a=np.pad(vol,((0,0),(32,64),(32,64)),mode="reflect")
    out=np.empty((h+64,w+64),dtype="float32")
    coords=[(y,x) for y in range(0,h+16,32) for x in range(0,w+16,32)]
    for j in range(0,len(coords),batch_size):
        group=coords[j:j+batch_size]
        xx=np.stack([a[:,y:y+64,x:x+64] for y,x in group]).astype("float32")
        xx=norm(torch.from_numpy(xx).to(device))
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            p=sum(model(xx.rot90(k,(-2,-1))).rot90(-k,(-2,-1)).float().sigmoid() for k in (0,2))*.5
        for (y,x),v in zip(group,p[:,16:48,16:48].cpu().numpy()):
            out[y:y+32,x:x+32]=v
    return out[16:16+h,16:16+w]


def read_plane(path):
    if path.suffix==".npy":
        return np.load(path,mmap_mode="r")
    if path.suffix.lower() in (".tif",".tiff"):
        return tifffile.imread(path)
    import cv2
    return cv2.imread(str(path),cv2.IMREAD_UNCHANGED)


def decision_mask(pmap,plane,mask,threshold,start_row=32):
    # Use the same CT-only reference lattice and threshold convention as the experiment.
    from ink_generalization_sites import interior
    from original_crackle_evaluate import baseline
    if pmap.shape!=plane.shape or plane.shape!=mask.shape:
        raise ValueError("Material mask, groove plane and CT surface must share the same pixel grid")
    valid=mask==np.max(mask)
    if not np.max(mask):
        raise ValueError("Empty material mask")
    eroded=interior(valid,12)
    grooves=baseline(plane)
    level=np.quantile(grooves[::4,::4][eroded[::4,::4]],.75)
    y=np.arange(start_row,pmap.shape[0]-32,64)[:,None]+np.arange(-14,16,4)
    x=np.arange(32,pmap.shape[1]-32,64)[:,None]+np.arange(-14,16,4)
    idx=np.ix_(y.ravel(),x.ravel())
    ref=pmap[idx][valid[idx]&(grooves[idx]>=level)]
    if not len(ref):
        raise ValueError("Reference lattice contains no grooved material sites")
    q=np.quantile(ref,np.linspace(0,1,4097))
    # Bound memory on full specimen maps.
    result=np.empty_like(valid,dtype="uint8")
    for y0 in range(0,len(result),256):
        section=np.s_[y0:y0+256,:]
        raw=pmap[section]
        rank=(np.searchsorted(q,raw,side="left")+np.searchsorted(q,raw,side="right"))/8194
        result[section]=255*(valid[section]&(rank>=threshold))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path,help="12-plane z,y,x TIFF or NumPy array")
    p.add_argument("output",type=Path,help="Float32 raw-score TIFF")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--groove-plane",type=Path,help="Registered grayscale plane 28 at the same pitch")
    p.add_argument("--material-mask",type=Path,help="Material support on the same grid")
    p.add_argument("--mask-output",type=Path,help="Also write a binary detection TIFF using the locked percentile rule")
    p.add_argument("--reference-start-row",type=int,default=32,help="First reference window center for CT-only calibration")
    args=p.parse_args()
    if any((args.groove_plane,args.material_mask,args.mask_output)) and not all((args.groove_plane,args.material_mask,args.mask_output)):
        p.error("Provide --groove-plane, --material-mask and --mask-output together")
    device=torch.device(args.device)
    ck=args.checkpoint or RUN/(json.loads((RUN/"locked.json").read_text())["primary"]+".pt")
    model=Model().to(device)
    model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
    vol=np.load(args.input,mmap_mode="r") if args.input.suffix==".npy" else tifffile.imread(args.input)
    pmap=dense(model.eval(),vol,device)
    tifffile.imwrite(args.output,pmap,compression="deflate")

    if args.mask_output:
        book=json.loads((RUN/"locked.json").read_text())
        if ck.stem not in book["thresholds"]:
            raise ValueError("Checkpoint has no locked operating threshold")
        binary=decision_mask(pmap,read_plane(args.groove_plane),read_plane(args.material_mask),
                             book["thresholds"][ck.stem],args.reference_start_row)
        tifffile.imwrite(args.mask_output,binary,compression="deflate")
