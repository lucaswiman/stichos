"""ConvNeXt-V2 Tiny in plain PyTorch, laid out to load the Hell-Char checkpoint (keys 'model.stem.*', 'model.stages.*', 'model.head.*';
1 input channel, 24 classes). Written by hand because timm is not installed. CLASSES is the checkpoint's class order mapped to capitals."""
import torch, torch.nn as nn, torch.nn.functional as F
NAMES = ["Alpha", "Beta", "Chi", "Delta", "Epsilon", "Eta", "Gamma", "Iota", "Kappa", "Lambda", "Mu", "Nu", "Omega", "Omicron", "Phi", "Pi", "Psi", "Rho", "Sigma", "Tau", "Theta", "Upsilon", "Xi", "Zeta"]
CAP = dict(Alpha="Α", Beta="Β", Chi="Χ", Delta="Δ", Epsilon="Ε", Eta="Η", Gamma="Γ", Iota="Ι", Kappa="Κ", Lambda="Λ", Mu="Μ", Nu="Ν", Omega="Ω", Omicron="Ο", Phi="Φ", Pi="Π", Psi="Ψ", Rho="Ρ", Sigma="Ϲ", Tau="Τ", Theta="Θ", Upsilon="Υ", Xi="Ξ", Zeta="Ζ")
CLASSES = [CAP[n] for n in NAMES]
class LN2d(nn.LayerNorm):
    def __init__(s, c): super().__init__(c, eps=1e-6)
    def forward(s, x): return F.layer_norm(x.permute(0, 2, 3, 1), s.normalized_shape, s.weight, s.bias, s.eps).permute(0, 3, 1, 2)
class GRN(nn.Module):
    def __init__(s, c): super().__init__(); s.weight = nn.Parameter(torch.zeros(c)); s.bias = nn.Parameter(torch.zeros(c))
    def forward(s, x):   # x channels-last [B,H,W,C]
        g = x.norm(p=2, dim=(1, 2), keepdim=True); n = g / (g.mean(dim=-1, keepdim=True) + 1e-6); return x + torch.addcmul(s.bias.view(1, 1, 1, -1), s.weight.view(1, 1, 1, -1), x * n)
class Mlp(nn.Module):
    def __init__(s, c): super().__init__(); s.fc1 = nn.Linear(c, 4 * c); s.grn = GRN(4 * c); s.fc2 = nn.Linear(4 * c, c)
    def forward(s, x): return s.fc2(s.grn(F.gelu(s.fc1(x))))
class Block(nn.Module):
    def __init__(s, c): super().__init__(); s.conv_dw = nn.Conv2d(c, c, 7, padding=3, groups=c); s.norm = nn.LayerNorm(c, eps=1e-6); s.mlp = Mlp(c)
    def forward(s, x): return x + s.mlp(s.norm(s.conv_dw(x).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
class Stage(nn.Module):
    def __init__(s, cin, c, n, down):
        super().__init__()
        if down: s.downsample = nn.Sequential(LN2d(cin), nn.Conv2d(cin, c, 2, 2))
        s.blocks = nn.Sequential(*[Block(c) for _ in range(n)]); s.down = down
    def forward(s, x): return s.blocks(s.downsample(x) if s.down else x)
class Head(nn.Module):
    def __init__(s, c, nc): super().__init__(); s.norm = LN2d(c); s.fc = nn.Linear(c, nc)
    def forward(s, x): return s.fc(s.norm(x.mean((2, 3), keepdim=True)).flatten(1))
class Net(nn.Module):
    def __init__(s, nc=24, dims=(96, 192, 384, 768), depths=(3, 3, 9, 3)):
        super().__init__(); s.stem = nn.Sequential(nn.Conv2d(1, dims[0], 4, 4), LN2d(dims[0]))
        s.stages = nn.Sequential(*[Stage(dims[max(i - 1, 0)], dims[i], depths[i], i > 0) for i in range(4)]); s.head = Head(dims[3], nc)
    def features(s, x): return s.stages(s.stem(x))
    def forward(s, x): return s.head(s.features(x))
class Wrap(nn.Module):
    def __init__(s): super().__init__(); s.model = Net()
    def forward(s, x): return s.model(x)
def load(path="/home/lucaswiman/personal/scrollprize/data/hf_convnextv2_hellchar/best_convnextv2_tiny_lf_dscl.pth", dev="cuda"):
    w = Wrap(); print("load:", w.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)); return w.to(dev).eval()
