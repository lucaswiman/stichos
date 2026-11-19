"""What is the one direction? Structure of the mean label-fitted update inside the depth-fusion layer."""
import json, numpy as np, torch
R="/home/lucaswiman/personal/scrollprize"; out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
J=json.load(open(f"{out}/deltas.json")); keys=J["keys"]; sizes=J["sizes"]; off=np.cumsum([0]+sizes)
X=np.load(f"{out}/deltas2.npy"); rows=json.load(open(f"{out}/deltas2.json")); K=np.array([r["kind"] for r in rows]); reg=np.array([r["reg"] for r in rows]); dag=np.array([r["dag"] for r in rows])
b=torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt",map_location="cpu",weights_only=True)["model"]
L=K=="labels"; bad=dag<-0.10
print("part of the layer | weights | consistency of label-fitted updates (|mean|^2 / mean |update|^2; 1 = identical in every run, %.3f = unrelated) | same for collapsed runs (%.3f = unrelated) | same for label-free traces"%(1/L.sum(),1/bad.sum()))
T=np.isin(K,["traces","traces_online"])
for i,k in enumerate(keys):
    if not k.startswith("depth_fusion"): continue
    s=slice(off[i],off[i+1]); c=lambda m:(np.linalg.norm(X[m][:,s].mean(0))**2)/np.mean(np.linalg.norm(X[m][:,s],axis=1)**2)
    print(f"  {k.replace('depth_fusion.',''):26s} {sizes[i]:5d}   labels {c(L):.3f}   collapsed {c(bad):.3f}   traces {c(T):.3f}")
i0=keys.index("depth_fusion.features.0.weight"); w0=b["depth_fusion.features.0.weight"].float().numpy()[:,0]   # [16,3,3,3] (depth, y, x)
d0=X[L][:,off[i0]:off[i0+1]].mean(0).reshape(16,3,3,3)
print("\nfirst 3x3x3 filters: mean label update, as a share of its energy explained by simple physical changes of the filter:")
def comp(name,basis):
    num=0;den=0
    for f in range(16):
        B=np.stack([bb[f].ravel() for bb in basis],1); y=d0[f].ravel(); co=np.linalg.lstsq(B,y,rcond=None)[0]; num+=((B@co)**2).sum(); den+=(y**2).sum()
    print(f"  {name:60s} {num/den:.3f}")
gain=w0; dz=np.gradient(w0,axis=1); dy=np.gradient(w0,axis=2); dx=np.gradient(w0,axis=3)
lap=np.zeros_like(w0); lap[:,:,1:-1,1:-1]=0  # in-plane smoothing of the filter: w - blur(w)
import scipy.ndimage as ndi
blur_xy=np.stack([ndi.uniform_filter(w0[f],size=(1,3,3),mode="constant") for f in range(16)]); blur_z=np.stack([ndi.uniform_filter(w0[f],size=(3,1,1),mode="constant") for f in range(16)])
mean_f=w0.mean(axis=(1,2,3),keepdims=True)*np.ones_like(w0)
comp("gain (update proportional to the filter itself)",[gain])
comp("shift along depth (depth derivative of the filter)",[dz])
comp("in-plane shift",[dy,dx])
comp("in-plane smoothing / sharpening of the filter",[blur_xy-w0])
comp("smoothing / sharpening along depth",[blur_z-w0])
comp("constant added to all 27 taps (response to local mean)",[np.ones_like(w0)])
comp("all of the above together (7 numbers per filter, of 27)",[gain,dz,dy,dx,blur_xy-w0,blur_z-w0,np.ones_like(w0)])
print("  (chance level for k numbers per filter is k/27: 0.037 for one, 0.26 for seven)")
ia=keys.index("depth_fusion.attention_logits.weight"); print("\ndepth attention weights: mean label update / typical size per run:", np.round(X[L][:,off[ia]:off[ia+1]].mean(0)/np.abs(X[L][:,off[ia]:off[ia+1]]).mean(),2))
# per-filter energy of the mean update in the first conv, and in the second conv per output channel
print("first filters, share of the mean label update per filter:", np.round((d0.reshape(16,-1)**2).sum(1)/(d0**2).sum(),2))
i3=keys.index("depth_fusion.features.3.weight"); d3=X[L][:,off[i3]:off[i3+1]].mean(0).reshape(16,16,27); print("second filters, share per output channel:", np.round((d3**2).sum((1,2))/(d3**2).sum(),2)); print("second filters, share per input channel :", np.round((d3**2).sum((0,2))/(d3**2).sum(),2)); print("second filters, share per depth tap (3) :", np.round((d3.reshape(16,16,3,9)**2).sum((0,1,3))/(d3**2).sum(),2), " centre tap in-plane vs the 8 around:", np.round((d3.reshape(16,16,3,9)[...,4]**2).sum()/(d3**2).sum(),2))
# rank of the mean second-conv update as a 16x16 matrix per tap: how low-rank is it?
M=d3.reshape(16,16*27); s=np.linalg.svd(M,compute_uv=False); print("second filters: singular values of the mean update as [16 outputs] x [16 inputs x 27 taps], share of energy in top 1/2/4:", np.round(np.cumsum(s**2)[[0,1,3]]/(s**2).sum(),2))
