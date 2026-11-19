import sys, json, numpy as np, torch, time
R="/home/lucaswiman/personal/scrollprize"; S=f"{R}/outputs/scorer_loss"
sys.path.insert(0, f"{R}/code/llm_labels")
import teacher_model
FWD=list(range(16))+[15]
def load():
    d=torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt",map_location="cpu",weights_only=True); m=teacher_model.HybridInk(); m.load_state_dict(d["model"]); m.eval()
    tp=[(n,p) for n,p in m.named_parameters() if n.startswith("depth_fusion.") or ".norm." in n]; base={n:p.detach().clone() for n,p in tp}; return m,tp,base
def set_w(tp,base,sd=None,scale=1.0):
    for n,p in tp: p.data.copy_(base[n] if sd is None else base[n]+scale*(sd[n].float()-base[n]))
def set_delta(tp,base,delta):  # delta: dict name->tensor
    for n,p in tp: p.data.copy_(base[n]+delta[n])
@torch.no_grad()
def tiles_fwd(m, vol, pos, bs=16):
    """vol [17,H,W] uint8 tensor; pos list of (y,x); -> logits [N,128,128]"""
    out=[]
    for s in range(0,len(pos),bs):
        x=teacher_model.robust_mad(torch.stack([vol[:,y:y+128,x_:x_+128] for y,x_ in pos[s:s+bs]]).float()[:,None]); out.append(m(x)[:,0].float())
    return torch.cat(out)
@torch.no_grad()
def crop_map(m, ct_hw16, bs=16):
    """ct [H,W,16] uint8 (H,W multiples of 128) -> probability map [H,W], non-overlapping 128 px tiles"""
    H,W=ct_hw16.shape[:2]; vol=torch.from_numpy(np.ascontiguousarray(ct_hw16[:,:,FWD])).permute(2,0,1).contiguous(); pos=[(y,x) for y in range(0,H,128) for x in range(0,W,128)]
    z=tiles_fwd(m,vol,pos,bs); return torch.sigmoid(z).view(H//128,W//128,128,128).permute(0,2,1,3).reshape(H,W).numpy()
