"""Seconds per training update, mirroring train.py: effective batch 64 = 4 x 16 microbatches of [1,16,128,128],
bf16 autocast, fused AdamW, grad clip 1.0, masked 0.5 BCE + 0.5 Dice on the central 96 px. Synthetic data on GPU
(his loader keeps all tiles resident on the GPU, so data fetch + augmentation cost is added separately below).
python bench_train.py --model full|half|hybrid [--compile] [--steps N]
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))


def masked_terms(logits, categorical):  # copied from sparse_data.py
    z = logits[..., 16:112, 16:112].float(); state = categorical[..., 16:112, 16:112]
    y = (state == 2).float(); m = (state > 0).float(); axes = (1, 2, 3)
    count = m.sum(axes); active = count > 0
    bce = (m * F.binary_cross_entropy_with_logits(z, y, reduction='none')).sum(axes) / count.clamp_min(1)
    p = z.sigmoid(); dice = 1 - (2 * (m * p * y).sum(axes) + 1) / ((m * p).sum(axes) + (m * y).sum(axes) + 1)
    return ((bce + dice) * .5 * active).sum(), active.sum()


def build(name):
    if name == 'full':
        from resunet import DeepResidualUNet
        return DeepResidualUNet(deeper=False), 16
    if name == 'half':
        from resunet import DeepResidualUNet
        return DeepResidualUNet(widths=[24, 48, 96, 192, 320], counts=[1, 2, 2, 3, 3], decoder_counts=[2, 2, 1, 1]), 16
    if name == 'hybrid':
        import teacher_model
        return teacher_model.HybridInk(), 17
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='full'); ap.add_argument('--compile', action='store_true')
    ap.add_argument('--steps', type=int, default=30); ap.add_argument('--warmup', type=int, default=5)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True
    model, depth = build(a.model); model = model.cuda()
    params = sum(p.numel() for p in model.parameters())
    fn = torch.compile(model, dynamic=False) if a.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01, fused=True)
    x = torch.rand(64, 1, depth, 128, 128, device='cuda') * .78
    state = torch.randint(0, 3, (64, 1, 128, 128), device='cuda', dtype=torch.uint8)
    times = []
    for step in range(a.warmup + a.steps):
        torch.cuda.synchronize(); t = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for mb in range(0, 64, 16):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = fn(x[mb:mb + 16])
                if z.ndim == 4 and depth == 17:
                    z = z  # hybrid returns [B,1,H,W]
                num, cnt = masked_terms(z, state[mb:mb + 16]); loss = num / 64
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); torch.cuda.synchronize(); dt = time.monotonic() - t
        if step >= a.warmup:
            times.append(dt)
    times.sort()
    res = dict(model=a.model, compile=a.compile, params=params, steps=a.steps, median_s=times[len(times) // 2],
               mean_s=sum(times) / len(times), peak_gb=torch.cuda.max_memory_allocated() / 2**30)
    print(json.dumps(res))
    out = Path('/home/lucaswiman/personal/scrollprize/outputs/llm_labels/bench.jsonl')
    with out.open('a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
