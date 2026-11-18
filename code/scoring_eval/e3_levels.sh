cd /home/lucaswiman/personal/scrollprize
V=data/crop_20230702185753_big/vol_y3584_x14336_12288.npy; CK=data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt; O=outputs/scoring_eval/E3
.venv/bin/python -I code/scoring_eval/infer_handicap.py $V $CK $O/pred_noise40.png 23 85 --noise 40 > $O/inf_noise40.log 2>&1
.venv/bin/python -I code/scoring_eval/infer_handicap.py $V $CK $O/pred_noise20.png 23 85 --noise 20 > $O/inf_noise20.log 2>&1
.venv/bin/python -I code/scoring_eval/infer_handicap.py $V $CK $O/pred_zshift12.png 23 85 --zshift 12 > $O/inf_zshift12.log 2>&1
