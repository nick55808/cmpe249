#!/bin/bash
# TeleopQ v4 step 4: 50 closed-loop rollouts per trained policy (horizon 400, eval seed 101 for every policy).
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v4; D=datasets/v4
ARMS="q smooth random all q_noV vl oracle"
RES=$OUT/eval.csv; [ -f $RES ] || echo "arm,train_seed,successes,rollouts,success_rate,checkpoint" > $RES
while [ ! -f $D/GEN_ALL_DONE ]; do sleep 60; done   # one simulator at a time
for A in $ARMS; do for S in 1 2; do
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
echo EVAL_ALL_DONE >> $OUT/progress.txt
