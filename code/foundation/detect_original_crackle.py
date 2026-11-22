"""Score a flattened scroll CT plane using only its grayscale pixels."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import tifffile
import torch
from original_crackle_model import Detector, load, scan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("output",type=Path,help="Float32 TIFF containing crackle scores")
    parser.add_argument("--pitch-um",type=float,default=8.)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--variant", choices=("original", "longer", "larger", "rotated", "extended"), default="original",
                        help="Select the original detector or a donor-validation checkpoint from the scale experiment")
    args=parser.parse_args()
    if not np.isfinite(args.pitch_um) or args.pitch_um<=0:parser.error("Pitch must be positive")
    if args.output.resolve()==args.image.resolve():parser.error("Choose a different output path")
    if args.image.suffix.lower() in (".tif",".tiff"):
        im=tifffile.imread(args.image)
    else:
        im=cv2.imread(str(args.image),cv2.IMREAD_UNCHANGED)
    if im is None:parser.error("Could not read the input image")
    if im.ndim==3 and im.shape[-1] in (3,4) and np.array_equal(im[...,0],im[...,1]) and np.array_equal(im[...,0],im[...,2]):
        im=im[...,0]
    if im.ndim!=2 or not np.isfinite(im).all():parser.error("Expected one finite grayscale plane")
    torch.set_num_threads(2);cv2.setNumThreads(2)
    scale=args.pitch_um/8
    working=im if scale==1 else cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    def detector(seed):
        if args.variant == "original":
            return load(seed, args.device)
        from simple_scale import RUN, enlarge
        model = Detector().to(args.device)
        if args.variant == "larger":
            enlarge(model.transformer)
        checkpoint = RUN / f"crackle_{args.variant}_{seed}.pt"
        if args.variant == "extended":
            from longer_texture import RUN as EXTENDED
            checkpoint = EXTENDED / f"crackle_{seed}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
        return model.eval()
    score=np.mean([scan(detector(s),working) for s in (0,1)],axis=0)
    if score.shape!=im.shape:
        score=cv2.resize(score,im.shape[::-1],interpolation=cv2.INTER_LINEAR)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tifffile.imwrite(args.output,score.astype("float32"),compression="deflate")


if __name__=="__main__":main()
