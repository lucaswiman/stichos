#!/bin/bash
# Idea 7 scorers: uninked weave from other-scroll CT (idea7_weave), then weave-copying maps from one Scroll 1 region (idea7_maze_r1 / _r2), each
# followed by the dense-yardstick scorer check on both regions.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; O=outputs/scoring_eval/HW/idea5
[ -f $O/idea7_weave_head4.pt ] || $P code/scoring_eval/hw/idea7/idea7_weave.py 1000 > $O/idea7_weave.txt 2>&1
$P code/scoring_eval/hw/dense_holdout.py idea7_weave > outputs/scoring_eval/HW/dense_holdout_idea7.txt 2>&1
for t in r1 r2; do [ -f $O/idea7_maze_${t}_head4.pt ] || $P code/scoring_eval/hw/idea7/idea7_maze.py $t 1000 > $O/idea7_maze_$t.txt 2>&1; done
$P code/scoring_eval/hw/dense_holdout.py idea7_weave idea7_maze_r1 idea7_maze_r2 > outputs/scoring_eval/HW/dense_holdout_idea7.txt 2>&1
