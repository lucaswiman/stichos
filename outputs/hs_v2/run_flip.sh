cd /home/lucaswiman/personal/scrollprize
(.venv/bin/python code/hs_v2/train_neg.py --variant plain --flipaug 0.5 --out outputs/hs_v2/runs/FA_plain > outputs/hs_v2/runs/FA_plain.log 2>&1; .venv/bin/python code/hs_v2/train_neg.py --variant realbg --flipaug 0.5 --out outputs/hs_v2/runs/FC_realbg > outputs/hs_v2/runs/FC_realbg.log 2>&1) &
(.venv/bin/python code/hs_v2/train_neg.py --variant curriculum --flipaug 0.5 --out outputs/hs_v2/runs/FB_curriculum > outputs/hs_v2/runs/FB_curriculum.log 2>&1; .venv/bin/python code/hs_v2/train_neg.py --variant curriculum --center 1 --flipaug 0.5 --out outputs/hs_v2/runs/FF_curriculum_center > outputs/hs_v2/runs/FF_curriculum_center.log 2>&1) &
(.venv/bin/python code/hs_v2/train_neg.py --variant curriculum --center 1 --flipaug 0.5 --hardneg 0.08 --hn_probs 0,1,0 --out outputs/hs_v2/runs/FK_center_shuf > outputs/hs_v2/runs/FK_center_shuf.log 2>&1; .venv/bin/python code/hs_v2/train_neg.py --variant realbg --flipaug 0.5 --hardneg 0.08 --hn_probs 0,1,0 --out outputs/hs_v2/runs/FL_realbg_shuf > outputs/hs_v2/runs/FL_realbg_shuf.log 2>&1) &
wait
echo ALLDONE
