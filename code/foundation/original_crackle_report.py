"""Report localization in the author's original frame and the optical control."""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from original_crackle_data import OUT,CACHE
from original_crackle_raw import original
from train_cubes import write_json


def main():
    r=json.loads((OUT/"metrics.json").read_text());matched=json.loads((OUT/"matched_texture.json").read_text())
    full=tifffile.imread(OUT/"Monster1_7_scores.tif")
    threshold=float(np.quantile(full,.9))
    summary={}
    fig,ax=plt.subplots(3,3,figsize=(11.1,9.7),layout="constrained")
    for i,(tag,title) in enumerate((("pi_native","Scroll 1 · π region"),("sigma_native","Scroll 1 · σ region"),
                                     ("yk","Fragment 3 · Y/K"))):
        data=np.load(OUT/f"{tag}_map.npz");im=data["image"];p=data["score"];truth=data["reference"];keep=data["eligible"]
        lo,hi=np.percentile(im,[1,99])
        for j in (0,2):ax[i,j].imshow(im,cmap="gray",vmin=lo,vmax=hi)
        heat=ax[i,1].imshow(p,cmap="magma",vmin=0,vmax=1)
        ax[i,2].contour(truth,levels=[.5],colors=["#49ebef"],linewidths=1.1)
        above=keep&(p>=threshold)
        summary[tag]=dict(cutoff=threshold,selected=int(above.sum()),precision=float(truth[above].mean()),
                          recall=float(above[truth&keep].mean()),prevalence=float(truth[keep].mean()))
        ax[i,0].set_ylabel(title,fontsize=12)
        for a in ax[i]:
            a.set_xticks([]);a.set_yticks([])
    for a,s in zip(ax[0],("CT surface","Detector score","Independent scoring overlay*")):a.set_title(s)
    ax[0,2].set_title("Historical outline / IR tracing")
    fig.colorbar(heat,ax=ax[:,1],shrink=.66,label="Crackle score")
    fig.savefig(OUT/"original_detections.jpg",dpi=165,bbox_inches="tight");plt.close(fig)
    write_json(OUT/"whole_frame_cutoff.json",summary)
    raw=original();fig,ax=plt.subplots(2,1,figsize=(10,10),layout="constrained")
    lo,hi=np.percentile(raw,[1,99]);ax[0].imshow(raw,cmap="gray",vmin=lo,vmax=hi);ax[0].set_title("Handmer’s full 16-bit Monster1_7 image")
    ax[1].imshow(full,cmap="magma",vmin=0,vmax=1);ax[1].set_title("Full-plane crackle score")
    for a in ax:a.set_xticks([]);a.set_yticks([])
    fig.savefig(OUT/"full_frame.jpg",dpi=140);plt.close(fig)
    text=["# Detecting visible crackle in Handmer’s original scroll image","",
          "Two local texture transformers, trained on separate community annotations, produced a score for every pixel of the unmarked 3,001 × 1,701, 16-bit Monster1_7.png frame. Handmer’s historical outlines were registered and scored after inference. The score localizes visible patches of crackle inside the original π and σ regions. The optical check on Fragment 3 confirms transfer to some photographed ink. Its broader optical result limits the claim to visible crackle.","",
          "![Unmarked CT, learned crackle score and historical or infrared reference](original_detections.jpg)","",
          "| Region | AUROC [95% spatial interval] | Average precision | Marked fraction | Precision in highest-scoring 10% of evaluated pixels | AUROC with texture shuffled |",
          "|---|---:|---:|---:|---:|---:|"]
    for key,title in (("pi_native","Original π"),("sigma_native","Original σ")):
        a=r[key];m=a["detector"];l,h=a["auc95"]
        text.append(f"| {title} | {m['auc']:.3f} [{l:.3f}, {h:.3f}] | {m['ap']:.3f} | {m['prevalence']:.1%} | {a['precision_top_10pct']:.1%} | {a['shuffle']['auc']:.3f} |")
    o=r["optical"]
    for key,title in (("yk","Fragment 3, Y/K"),("outside","Fragment 3, outside Y/K and buffer")):
        m=o[key];l,h=m["auc95"]
        text.append(f"| {title} | {m['auc']:.3f} [{l:.3f}, {h:.3f}] | {m['ap']:.3f} | {m['prevalence']:.1%} | — | — |")
    text+=["","## What the detector found","",
           f"Defining the top tenth once on the **entire original frame**, without using any outlines, gives a cutoff of {threshold:.3f}. Among eligible pixels of the π crop, {summary['pi_native']['precision']:.1%} of detections fall inside the outline and they cover {summary['pi_native']['recall']:.1%} of its marked interior. The corresponding σ values are {summary['sigma_native']['precision']:.1%} and {summary['sigma_native']['recall']:.1%}. Pixels elsewhere on the full map generally lack a reference. The table’s top-tenth column is a separate, within-evaluation-region ranking measure.","",
           "A second cutoff, 0.882, came from the 95th percentile of unmarked validation pixels. All eligible π and σ pixels above this cutoff fell inside the respective outlines, but it retained only 1.2% and 0.3% of the interiors. Scores are ranking values. Their numerical magnitude varies between renderings.","",
           f"Restricting the historical comparison to pixels at least 24 published-image pixels from either side of the contour gave AUROC {r['pi_native']['interior24']['auc']:.3f} for π and {r['sigma_native']['interior24']['auc']:.3f} for σ. Shuffling within 16 × 16 tiles preserved each tile’s intensity distribution. It reduced AUROC to near chance. On a common central support, all eight lateral shifts gave lower AUROC than alignment. The simple dark-groove filter scored {r['pi_native']['grooves']['auc']:.3f} and {r['sigma_native']['grooves']['auc']:.3f} on the two native-image regions.","",
           "For a harder comparison, I paired marked sites with nearby unmarked sites on a 12-pixel grid, matching local brightness, contrast and a generic dark-groove statistic within half a standard deviation each. The trained score favored the marked site at the following rates, with spatial blocks weighted equally. Background sites may recur.","",
           "| Region | Pairs | Distinct background centers | Matched win rate [95% block interval] |","|---|---:|---:|---:|"]
    for name,title in (("pi_native","π"),("sigma_native","σ"),("yk","Y/K optical reference")):
        m=matched[name];l,h=m["block_interval"];text.append(f"| {title} | {m['pairs']} | {m['distinct_background']} | {m['equal_block_wins']:.1%} [{l:.1%}, {h:.1%}] |")
    hold=list(r["unseen_series"].values())
    text+=["",f"Across the seven reserved community crops, mean per-crop AUROC was {np.mean([v['auc'] for v in hold]):.3f}. Mean average precision was {np.mean([v['ap'] for v in hold]):.3f} against mean marked prevalence {np.mean([v['prevalence'] for v in hold]):.3f}. The earlier Y/K groove-enriched comparison gave 27 wins out of 38, or 71.4% with equal weighting across its five blocks. The corresponding fragment-wide win rate was 44.0%. Generic papyrus grooves remain a source of false positives.","",
           "## Evidence and procedure","",
           "- The 16-bit source is the file in the author’s public album. The original π crop registered at native column 1219 and row 128 with 884 geometric inliers. The published σ used a different display scale. Its 158 inliers gave a scale factor of 1.3004 from published pixels to source pixels. Reference outlines were filled from the separately marked images, then registered. The reported spatial intervals resample 80-pixel blocks within one image. They describe uncertainty within those images. Handmer's outlines are historical interpretations and do not independently establish ink chemistry. [Original 16-bit file in Handmer’s album](https://photos.app.goo.gl/SM1ukfRe6FGPx8g2A) · [Illustrated primary account](https://caseyhandmer.wordpress.com/2023/08/05/reading-ancient-scrolls/) · [Source transforms and hash](native_registration.json)",
           "- The training release contains 49 grayscale CT images and their paired crackle annotations. I used 39 training crops, two separate 5956 validation crops for checkpoint selection, and seven s5 crops for a final check. A feature-match screen identified a cross-split overlap and excluded 4424_Crop_15. No Handmer crop, historical outline, or Fragment 3 label entered training or checkpoint selection. The training groups may originate from the same acquisition family. The split is by named image series. [Community annotation release](https://dl.ash2txt.org/community-uploads/bruniss/labels/ink/crackle-annotated/) · [Overlap audit](overlap.json)",
           "- Each detector takes one CT plane. Three local contrast measurements feed a convolutional encoder, two attention blocks and a dense decoder. Training uses 64 × 64 pixel crops, 32 × 32 supervised centers, rotations and flips. A crop covers about 0.51 mm at 8 µm sampling, plus the surrounding pixels used for contrast normalization. The two seeds trained for 1,800 updates each. The saved checkpoints were selected by mean validation average precision. Four rotated predictions per seed were averaged. The full-frame model saw no reference mask, coordinates or OCR. The prior frozen 3D-transformer study used different data, supervision, architecture and objectives, so the gain cannot be attributed to any one change.",
           "- For the historical scoring region, the primary comparison removes a 12-pixel margin on both sides of the outline, keeps nearby comparison background within 120 pixels, and discards the 16-pixel crop border. Higher-scoring pixels can represent papyrus damage or coincident surface structure. For the independent optical evaluation, the detector used plane 28, resampled from 3.24 µm to approximately 8 µm. The scoring reference came from EduceLab’s registered infrared tracing. The outside region excludes the Y/K crop plus a 75-working-pixel buffer. [EduceLab Fragment 3](https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/working/54keV_exposed_surface/)",
           "","## Running it","",
           "From the project root, pass a single grayscale flattened CT plane and its in-plane sampling pitch. The command writes a float32 score TIFF on the input grid. CPU inference is available with the device option.","",
           "```sh",".venv/bin/python code/foundation/detect_original_crackle.py data/crackle/original/author_original.png /tmp/Monster1_7_scores.tif --pitch-um 8","```","",
           "To reproduce training and scoring, run original_crackle_data.py, original_crackle_overlap.py and original_crackle_raw.py in code/foundation. Run original_crackle_model.py with seeds 0 and 1, then original_crackle_evaluate.py, original_crackle_checks.py and original_crackle_report.py.","",
           "[Full-frame preview](full_frame.jpg) · [Full-resolution score TIFF](Monster1_7_scores.tif) · [Inference script](../../../code/foundation/detect_original_crackle.py) · [First checkpoint](texture_0.pt) · [Second checkpoint](texture_1.pt) · [Metrics](metrics.json) · [Matched controls](matched_texture.json)",""]
    (OUT/"report.md").write_text("\n".join(text))

if __name__=="__main__":main()
