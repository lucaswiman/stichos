#!/bin/sh
cd /home/lucaswiman/personal/scrollprize
for s in 0 -23 -12 12 24; do
 [ -f outputs/joint_unroll/S1/maps/R0_s$s.npy ] || .venv/bin/python -I code/joint_unroll/infer_window.py data/crop_20230702185753_big/vol_y3584_x14336_12288.npy data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt outputs/joint_unroll/S1/maps/R0_s$s.npy --y0 7680 --x0 1536 --size 2048 --zshift $s --attn > outputs/joint_unroll/S1/maps/R0_s$s.log 2>&1
done
