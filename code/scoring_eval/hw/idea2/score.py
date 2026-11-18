import sys; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/idea2"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import torch, bench; from det import *
name = sys.argv[1]; dev = "cuda"; net = Det(load=False).to(dev); net.load_state_dict(torch.load(f"{OUT}/{name}.pt")); net.eval()
def view(x, v): x = torch.rot90(x, v % 4, (2, 3)); return x.flip(3) if v >= 4 else x
@torch.no_grad()
def feats(S, bs=64):  # S np [N,192,192] -> per-view stats [N,8,4]: sum conf(>=.1 peaks), top10 mean, sum cellmax, (unused)
    out = []
    for a in range(0, len(S), bs):
        x = torch.from_numpy(np.asarray(S[a:a + bs], dtype=np.float32)).to(dev)[:, None]; per = []
        for v in range(8):
            with torch.autocast("cuda", dtype=torch.bfloat16): pr = torch.sigmoid(net(view(x, v)).float())
            mx = F.max_pool2d(pr, 3, 1, 1); pk = ((pr == mx) & (pr >= 0.1)).float() * pr; flat = pk.flatten(1)
            top = flat.topk(10, dim=1).values.mean(1); per.append(torch.stack([flat.sum(1), top, pr.max(1).values.flatten(1).sum(1)], 1))
        out.append(torch.stack(per, 1).cpu().numpy())
    return np.concatenate(out)
def variants(f):  # f [N,8,3]
    s = f[..., 0]; V1 = s.max(1)
    return dict(V1=V1, V2=s.mean(1), V3=f[..., 1].max(1), V4=f[..., 2].max(1), V5=V1 - np.median(s, 1))
if __name__ == "__main__":
    S, y = bench.windows(); fw = variants(feats(S)); res = {}
    for k, v in fw.items(): res[k] = bench.window_auroc(v); print(k, "window AUROC", round(res[k], 4), flush=True)
    sc = {k: {} for k in fw}
    for g in ("s1", "o3"):
        Sg = bench.B(g)["S"]; n, fr = Sg.shape[:2]; f = feats(Sg.reshape(-1, 192, 192).astype(np.float32)); v = variants(f)
        for k in v: sc[k][g] = v[k].reshape(n, fr)
    import json
    for k in sc: bench.report("idea2_" + k + ("" if name == "det1" else "_" + name), sc[k], note=f"window AUROC {res[k]:.4f}")
    json.dump(res, open(f"{OUT}/window_auroc_{name}.json", "w"))
