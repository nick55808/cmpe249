#!/bin/bash
# TeleopQ v6 step 4: 50 rollouts per policy (horizon 400, eval seed 101), same as v4. Waits for all generation (one simulator at a time).
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v6; RES=$OUT/eval.csv; D=datasets/v6
[ -f $RES ] || echo "arm,train_seed,successes,rollouts,success_rate,checkpoint" > $RES
while [ ! -f $D/GEN_ALL_DONE ]; do sleep 60; done
for A in clean lat100 lat250 occP occH jit5 jit15; do for S in 1 2 3 4; do
  grep -q "^$A,$S," $RES && continue
  while [ ! -f $OUT/train_${A}_s$S.done ]; do sleep 60; done
  RUN=$(ls -td logs/v6/Isaac-PickPlace-GR1T2-Abs-v0/v6_${A}_s$S/*/ | head -1)
  MIN=$(grep -i '^min' "$RUN/logs/normalization_params.txt" | awk '{print $2}')
  MAX=$(grep -i '^max' "$RUN/logs/normalization_params.txt" | awk '{print $2}')
  CK="${RUN}models/model_epoch_2000.pth"; LOG=$OUT/logs/eval_${A}_s$S.log
  for TRY in 1 2 3; do   # hang guard (a test run froze at startup on Nov 28): 40-min timeout, keep the frozen log, retry
    timeout -k 30 2400 ./isaaclab.sh -p scripts/imitation_learning/robomimic/play.py --device cpu --headless --task Isaac-PickPlace-GR1T2-Abs-v0 \
      --num_rollouts 50 --horizon 400 --seed 101 --norm_factor_min "$MIN" --norm_factor_max "$MAX" --checkpoint "$CK" > $LOG 2>&1
    grep -qa "Successful trials:" $LOG && break
    mkdir -p $OUT/logs/discarded; mv $LOG $OUT/logs/discarded/eval_${A}_s${S}_try$TRY.log; echo "$A s$S eval try $TRY failed/hung, retry $(date +%T)" >> $OUT/progress.txt
  done
  K=$(grep -a "Successful trials:" $LOG | tail -1 | awk '{print $3}' | tr -d ,)
  SR=$(grep -a "Success rate" $LOG | tail -1 | awk '{print $3}')
  echo "$A,$S,${K:-NA},50,${SR:-NA},$CK" >> $RES
  echo "$A s$S eval $(date +%T) SR=$SR" >> $OUT/progress.txt
done; done
echo EVAL_ALL_DONE >> $OUT/progress.txt
