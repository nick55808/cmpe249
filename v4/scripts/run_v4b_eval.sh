#!/bin/bash
# TeleopQ v4b: 50 rollouts (horizon 400, eval seed 101) for training seeds 3 and 4, same as run_v4_eval.sh.
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v4; RES=$OUT/eval.csv
for A in q smooth random all q_noV vl oracle; do for S in 3 4; do
  grep -q "^$A,$S," $RES && continue
  while [ ! -f $OUT/train_${A}_s$S.done ]; do sleep 60; done
  RUN=$(ls -td logs/v4/Isaac-PickPlace-GR1T2-Abs-v0/v4_${A}_s$S/*/ | head -1)
  MIN=$(grep -i '^min' "$RUN/logs/normalization_params.txt" | awk '{print $2}')
  MAX=$(grep -i '^max' "$RUN/logs/normalization_params.txt" | awk '{print $2}')
  CK="${RUN}models/model_epoch_2000.pth"; LOG=$OUT/logs/eval_${A}_s$S.log
  ./isaaclab.sh -p scripts/imitation_learning/robomimic/play.py --device cpu --headless --task Isaac-PickPlace-GR1T2-Abs-v0 \
    --num_rollouts 50 --horizon 400 --seed 101 --norm_factor_min "$MIN" --norm_factor_max "$MAX" --checkpoint "$CK" > $LOG 2>&1
  K=$(grep -a "Successful trials:" $LOG | tail -1 | awk '{print $3}' | tr -d ,)
  SR=$(grep -a "Success rate" $LOG | tail -1 | awk '{print $3}')
  echo "$A,$S,${K:-NA},50,${SR:-NA},$CK" >> $RES
  echo "$A s$S eval $(date +%T) SR=$SR" >> $OUT/progress.txt
done; done
echo EVAL_B_DONE >> $OUT/progress.txt
