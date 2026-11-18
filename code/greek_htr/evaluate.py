"""Re-run real-image evaluation for a saved model: evaluate.py RUN_DIR [tag]"""
import sys, json, math, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/greek_htr")
from real_eval import real_eval
S = 128; dev = "cuda"; m = a = variant = None
def load(RUN):
  global m, a, variant
  ck = torch.load(f"{RUN}/model.pt", map_location="cuda", weights_only=False); a = ck.get("args", {}); arch = ck["arch"]; variant = ck["variant"]
  NC = len(ck["letters"]); S = 128; dev = "cuda"
  m = getattr(torchvision.models, arch)(weights=None)
  if arch.startswith("resnet"): m.fc = nn.Linear(m.fc.in_features, NC)
  else: m.classifier[2] = nn.Linear(768, NC)
  m.load_state_dict(ck["model"]); m = m.to(dev).eval()
  global unet; unet = None
  if ck.get("unet") is not None:
    from unet import UNet
    unet = UNet(16).to(dev); unet.load_state_dict(ck["unet"]); unet.eval()
  return ck
def gk(s):
    r = max(1, int(math.ceil(3 * s))); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); k = torch.exp(-x ** 2 / (2 * s * s)); return k / k.sum()
def blur(x, s):
    k = gk(s); r = (len(k) - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1)); return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
def to_shape(x):
    b = (blur(x, 1.0) > 0.45).float(); acc = b.clone(); cur = b
    for _ in range(12): cur = 1 - F.max_pool2d(1 - cur, 3, 1, 1); acc = acc + cur
    return (acc / 13).clamp(0, 1) ** 0.5
yy, xx = torch.meshgrid(torch.arange(S, device=dev) - S / 2 + 0.5, torch.arange(S, device=dev) - S / 2 + 0.5, indexing="ij")
CW = (0.2 + 0.8 * torch.exp(-(xx ** 2 + yy ** 2) / (2 * (0.28 * S) ** 2))).view(1, 1, S, S)
unet = None
def prep(x):
    if unet is not None:
        with torch.autocast("cuda", dtype=torch.bfloat16): x = torch.sigmoid(unet(x).float())
    if variant == "shape": x = to_shape(x)
    if a.get("center"): x = x * CW
    return (x.repeat(1, 3, 1, 1) - 0.45) / 0.25
@torch.no_grad()
def predict(x, tta=False):
    if not tta:
        with torch.autocast("cuda", dtype=torch.bfloat16): return F.softmax(m(prep(x)).float(), 1)
    ps = []
    for ang in (-40, -20, 0, 20, 40):
        for sc in (0.9, 1.0, 1.1):
            r = math.radians(ang); A = torch.tensor([[math.cos(r) / sc, -math.sin(r) / sc, 0], [math.sin(r) / sc, math.cos(r) / sc, 0]], device=dev).expand(len(x), 2, 3)
            x2 = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
            with torch.autocast("cuda", dtype=torch.bfloat16): ps.append(F.softmax(m(prep(x2)).float(), 1))
    return torch.stack(ps).mean(0)
if __name__ == "__main__":
  sys.argv += [""] * 2
  RUN, TAG = sys.argv[1], sys.argv[2]
  ck = load(RUN); res = {}
  res.update(real_eval(predict, ck["letters"], RUN, dev, tag=TAG))
  old = {}
  try: old = json.load(open(f"{RUN}/results.json"))
  except Exception: pass
  keep = {k: v for k, v in old.items() if k in ("variant", "arch", "epochs", "train_time_s") or k.startswith("val_")}
  keep.update(res); json.dump(keep, open(f"{RUN}/results{TAG}.json", "w"), indent=1, ensure_ascii=False)
  print(json.dumps(keep, ensure_ascii=False))
