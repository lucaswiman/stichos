"""Survey label clusters in candidate datasets (prepared/<id>/labels.npy, 0 unk/1 bg/2 ink)."""
import sys, json, numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from PIL import Image
DATA = Path('/home/lucaswiman/personal/scrollprize/data/studio-training-data/donor-studio-resunet-scratch-20260926')
OUT = Path('/home/lucaswiman/personal/scrollprize/outputs/llm_labels_hr/debug')
F = 8
for i in sys.argv[1:]:
    L = np.load(DATA / 'prepared' / i / 'labels.npy', mmap_mode='r')
    h, w = L.shape; H, W = h // F, w // F
    a = np.asarray(L[:H * F, :W * F]).reshape(H, F, W, F)
    ink = (a == 2).any((1, 3)); bg = (a == 1).any((1, 3))
    rgb = np.zeros((H, W, 3), np.uint8); rgb[bg] = (40, 60, 200); rgb[ink] = (255, 60, 60)
    Image.fromarray(rgb).save(OUT / f'lab8_{i[:70]}.png')
    lab, n = ndi.label(ndi.binary_dilation(ink | bg, iterations=12))
    print('==', i, L.shape, 'ink', int((np.asarray(L) == 2).sum()), 'bg', int((np.asarray(L) == 1).sum()), 'clusters', n)
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == k
        ni = int((ink[sl] & m).sum()); nb = int((bg[sl] & m).sum())
        if ni < 20: continue
        print('  box_xyxy', sl[1].start * F, sl[0].start * F, sl[1].stop * F, sl[0].stop * F, 'size', (sl[1].stop - sl[1].start) * F, (sl[0].stop - sl[0].start) * F, 'ink8', ni, 'bg8', nb)
