"""Tiled LetterSeg inference over a whole region map (shared by letterseg_eval.py and letterseg_label.py)."""
import numpy as np, torch, torch.nn.functional as F, pages
dev = "cuda"
@torch.no_grad()
def infer(net, P):
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(dev); H = P.shape[0]; h = H // 4; ink = torch.zeros(H, H, device=dev); n = torch.zeros(H, H, device=dev); cls = torch.zeros(25, h, h, device=dev); ctr = torch.zeros(h, h, device=dev); n4 = torch.zeros(h, h, device=dev)
    for y in range(0, H - 1023, 256):
        for x in range(0, H - 1023, 256):
            zi, zc, zh = net(pages.soft_rank(F.interpolate(Pt[y:y + 1024, x:x + 1024][None, None], size=192, mode="area")).view(1, 1, 192, 192))
            ink[y:y + 1024, x:x + 1024] += F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0]; n[y:y + 1024, x:x + 1024] += 1
            cls[:, y // 4:y // 4 + 256, x // 4:x // 4 + 256] += F.interpolate(F.softmax(zc.float(), 1), size=256, mode="bilinear", align_corners=False)[0]
            ctr[y // 4:y // 4 + 256, x // 4:x // 4 + 256] += F.interpolate(torch.sigmoid(zh.float()), size=256, mode="bilinear", align_corners=False)[0, 0]; n4[y // 4:y // 4 + 256, x // 4:x // 4 + 256] += 1
    return ink / n, cls / n4, ctr / n4
