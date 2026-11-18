# Reproduce: Scroll 1 (PHerc. Paris 4) ink prediction, segment 20230702185753, ink_canonical_2um

Route: native aarch64 GPU (GB10, torch 2.14.1+cu130 from download.pytorch.org/whl/cu130). No docker/CPU fallback needed.

```bash
cd /home/lucaswiman/personal/scrollprize
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 .venv
uv pip install -p .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv/bin/python numpy pillow tifffile imagecodecs requests zarr pytorch-lightning timesformer-pytorch scipy tqdm opencv-python-headless huggingface_hub psutil
.venv/bin/python -c "import torch;print(torch.cuda.is_available())"   # True, GB10 sm_121

# code
git clone --depth 1 https://github.com/ScrollPrize/villa.git code/villa   # model code in ink-detection/optimized_inference
# (code/fetch_crop.py, code/infer_crop.py, code/compare*.py are the scripts written for this run)

# model (1.55 GB). If hf download stalls, resume with curl -C -
mkdir -p data/model_ink_canonical_2um
curl -L -C - -o data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt \
  https://huggingface.co/scrollprize/ink_canonical_2um/resolve/main/r152_3ddec_v2_l5_epoch13.ckpt

# official prediction for comparison (167 MB)
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
S=20230702185753
mkdir -p data/official_pred_$S && curl -o data/official_pred_$S/pred.tif \
 "$B/PHercParis4/segments/$S/ink-detection/PHercParis4-$S-2.4um-0.22m-78keV-volume-20260411134726-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"

# surface-volume crop (109 layers, 2.4um zarr, full segment is 109x50600x36400 = 200GB; fetch 12288x12288 = 16.5GB)
mkdir -p data/crop_${S}_big
.venv/bin/python -I code/fetch_crop.py $S 3584 14336 12288 12288 data/crop_${S}_big/vol_y3584_x14336_12288.npy

# inference (layers 23..85 = 62 centred on surface, tile 256 stride 128, fp16 autocast, hann blend)
.venv/bin/python code/infer_crop.py data/crop_${S}_big/vol_y3584_x14336_12288.npy \
  data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt outputs/pred_${S}_big_y3584_x14336_12288.png 23 85
.venv/bin/python -I code/compare_big.py   # edit glob in compare script if you named the tif pred.tif
```
Note: fetch_crop.py reads the zarr chunk files directly via HTTP (key `.../surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/0/0/<y>/<x>`, uncompressed uint8, chunk 109x128x128).
