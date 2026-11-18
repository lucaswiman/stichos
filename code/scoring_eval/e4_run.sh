cd /home/lucaswiman/personal/scrollprize
P=".venv/bin/python -I code/scoring_eval/e4_infer.py"; L=outputs/scoring_eval/E4/log
mkdir -p $L
$P base256 base128 k3b_mirror k3c_rot90 > $L/j1.log 2>&1
$P k4_g0.6 k4_g0.8 k4_g1.25 k4_g1.6 k1_s0.5 k1_s0.71 k1_s0.84 > $L/j2.log 2>&1
$P k5__wsig=0.04__wseed=1 k5__wsig=0.1__wseed=1 k5__wsig=0.1__wseed=2 k5__wsig=0.15__wseed=1 k5__wsig=0.2__wseed=1 > $L/j3.log 2>&1
$P k3a_rev k2_d1.5 > $L/j4.log 2>&1
$P k2_d0.5 k2_d0.75 > $L/j5.log 2>&1
$P k1_s1.19 k1_s1.41 > $L/j6.log 2>&1
$P k1_s2.0 > $L/j7.log 2>&1
echo ALLDONE > $L/done
