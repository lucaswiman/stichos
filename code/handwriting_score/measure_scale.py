"""Step 1: measure letter height H and line pitch on official_ds8 (19.2 um/px)."""
import json, numpy as np
from scipy import ndimage as ndi
P="/home/lucaswiman/personal/scrollprize"
a=np.load(f"{P}/data/greek_htr/official_ds8.npy").astype(np.float32)/255
valid=ndi.binary_fill_holes(ndi.binary_closing(a>0,np.ones((15,15)),iterations=2))
# line pitch: rotate-free row-profile autocorrelation inside the text column (x 500..3300 ds8 px region w/ most text)
sub=a[:, 600:3400]; v=valid[:,600:3400]
r=(sub*v).sum(1)/np.maximum(v.sum(1),1); r[v.sum(1)<0.5*sub.shape[1]]=0
r=r-ndi.uniform_filter1d(r,800)
ac=np.correlate(r,r,'full')[len(r)-1:]; ac/=ac[0]
lo,hi=250,500; tau=lo+np.argmax(ac[lo:hi]); print("pitch ds8 px (autocorr peak):",tau, "=",tau*19.2e-3,"mm; ac",ac[tau])
# letter heights from the 40 annotated boxes
d=json.load(open(f"{P}/code/greek_htr/real_letters.json"))["official"]
hs=np.array([b[4]-b[2] for b in d]); ws=np.array([b[3]-b[1] for b in d])
print("box heights ds8: median",np.median(hs),"IQR",np.percentile(hs,[25,75]),"mean",hs.mean(),"-> mm",np.median(hs)*19.2e-3)
print("box widths median",np.median(ws),"mm",np.median(ws)*19.2e-3)
# per-line ink band thickness: FWHM of row profile peaks around each line (independent estimate)
print("pitch/H_box =",tau/np.median(hs))
