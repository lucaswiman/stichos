"""Select held-out 2x2-tile frames and run ladder members on them (identical frames).
python l3_infer.py frames            -> L3/frames.json, L3/frame_lab.npy, L3/frame_valid.npy
python l3_infer.py run NAME CKPT...  -> L3/maps/NAME.npy float16 [F,1024,1024] (NAME,CKPT pairs: NAME=CKPT)
"""
import sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/llm_labels'); sys.path.insert(0, '/home/lucaswiman/personal/scrollprize/code/scoring_eval')
from common import load_dataset, tile_labels
import teacher_model
from l3_data import held_ids, pitch
R = Path('/home/lucaswiman/personal/scrollprize'); O = R / 'outputs/scoring_eval/L3'
FWD = list(range(16)) + [15]; PER = 8; CTX = 64; S = 1024

def select():
    frames, labs, vals = [], [], []
    for i in held_ids():
        tiles, ct, labels = load_dataset(i); L = tile_labels(tiles, labels)
        lk = {(int(y), int(x)): k for k, (y, x) in enumerate(tiles)}
        cands = []
        for (y, x) in lk:
            ks = [lk.get((y + dy, x + dx)) for dy in (0, 512) for dx in (0, 512)]
            if None in ks: continue
            ink = int(sum((L[k] == 2).sum() for k in ks)); bg = int(sum((L[k] == 1).sum() for k in ks))
            if ink >= 3000 and bg >= 3000: cands.append((min(ink, bg), y, x, ink, bg))
        cands.sort(reverse=True); used = set(); n = 0
        for _, y, x, ink, bg in cands:
            cells = {(y, x), (y + 512, x), (y, x + 512), (y + 512, x + 512)}
            if cells & used: continue
            used |= cells; n += 1
            frames.append(dict(seg=i, y=y, x=x, pitch=pitch(i), ink=ink, bg=bg))
            lab = np.zeros((S, S), np.uint8); val = np.zeros((S, S), bool)
            for dy in (0, 1):
                for dx in (0, 1):
                    k = lk[(y + 512 * dy, x + 512 * dx)]
                    lab[512 * dy:512 * dy + 512, 512 * dx:512 * dx + 512] = L[k]
                    val[512 * dy:512 * dy + 512, 512 * dx:512 * dx + 512] = np.asarray(ct[k][:, :, 8]) > 0
            labs.append(lab); vals.append(val)
            if n >= PER: break
        print(i[:50], n, flush=True)
    json.dump(frames, open(O / 'frames.json', 'w'), indent=1); np.save(O / 'frame_lab.npy', np.stack(labs)); np.save(O / 'frame_valid.npy', np.stack(vals))
    print(len(frames), 'frames')

def hann(n=128):
    w = np.hanning(n + 2)[1:-1]; return torch.from_numpy(np.outer(w, w).astype(np.float32)).cuda()

def regions():
    fr = json.load(open(O / 'frames.json')); cache = {}; out = []
    for f in fr:
        i = f['seg']
        if i not in cache:
            tiles, ct, _ = load_dataset(i); cache[i] = ({(int(y), int(x)): k for k, (y, x) in enumerate(tiles)}, ct)
        lk, ct = cache[i]; reg = np.zeros((S + 2 * CTX, S + 2 * CTX, 16), np.uint8)
        for ty in range(f['y'] - 512, f['y'] + 1024 + 512, 512):
            for tx in range(f['x'] - 512, f['x'] + 1024 + 512, 512):
                k = lk.get((ty, tx))
                if k is None: continue
                y0, x0 = ty - f['y'] + CTX, tx - f['x'] + CTX
                ys, ye, xs, xe = max(0, y0), min(S + 2 * CTX, y0 + 512), max(0, x0), min(S + 2 * CTX, x0 + 512)
                reg[ys:ye, xs:xe] = ct[k][ys - y0:ye - y0, xs - x0:xe - x0]
        out.append(reg)
    return out

@torch.inference_mode()
def predict(model, reg, pl, bs=96):
    W = hann(); v = torch.from_numpy(reg[:, :, pl]).cuda().permute(2, 0, 1).float(); n = v.shape[1]
    pos = [(a, b) for a in range(0, n - 128 + 1, 64) for b in range(0, n - 128 + 1, 64)]
    acc = torch.zeros(n, n, device='cuda'); ws = torch.zeros(n, n, device='cuda')
    for s in range(0, len(pos), bs):
        pp = pos[s:s + bs]; x = torch.stack([v[:, a:a + 128, b:b + 128] for a, b in pp])[:, None]
        x = teacher_model.robust_mad(x)
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model(x)[:, 0].float().sigmoid()
        for (a, b), p in zip(pp, z): acc[a:a + 128, b:b + 128] += p * W; ws[a:a + 128, b:b + 128] += W
    return (acc / ws.clamp_min(1e-6))[CTX:CTX + S, CTX:CTX + S].cpu().numpy().astype(np.float16)

def run(pairs):
    regs = regions(); (O / 'maps').mkdir(exist_ok=True)
    for pr in pairs:
        name, ck = pr.split('=', 1)
        if (O / 'maps' / f'{name}.npy').exists(): continue
        d = torch.load(ck, map_location='cpu', weights_only=True); m = teacher_model.HybridInk(); m.load_state_dict(d['model']); m = m.cuda().eval()
        pl = d.get('planes', FWD); P = np.stack([predict(m, r, pl) for r in regs]); np.save(O / 'maps' / f'{name}.npy', P); print('done', name, P.shape, float(P.mean()), flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'frames': select()
    else: run(sys.argv[2:])
