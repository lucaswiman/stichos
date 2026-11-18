cd /home/lucaswiman/personal/scrollprize/code/hs_v2
PY=/home/lucaswiman/personal/scrollprize/.venv/bin/python
FLIP=1 $PY -I ens_eval.py FLIP6_flipscore FA_plain FB_curriculum FC_realbg FF_curriculum_center FK_center_shuf FL_realbg_shuf
FLIP=1 $PY -I ens_eval.py FLIPnoHN4_flipscore FA_plain FB_curriculum FC_realbg FF_curriculum_center
$PY -I ens_eval.py FLIP6_plain FA_plain FB_curriculum FC_realbg FF_curriculum_center FK_center_shuf FL_realbg_shuf
FLIP=1 $PY -I ens_eval.py OLD_flipscore A_plain B_curriculum C_realbg F_curriculum_center
$PY -I limegs_A1_flip.py
echo EVALDONE
