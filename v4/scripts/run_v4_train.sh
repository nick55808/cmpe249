#!/bin/bash
# TeleopQ v4 step 3: train BC-RNN twice per arm (training seeds 1 and 2), 2000 epochs, same config as v1.
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v4; D=datasets/v4
ARMS="q smooth random all q_noV vl oracle"
for A in $ARMS; do
  while [ ! -f $D/$A.done ]; do sleep 30; done
  for S in 1 2; do
    [ -f $OUT/train_${A}_s$S.done ] && continue
    TQ_SEED=$S ./isaaclab.sh -p $T/repo/v4/scripts/tq_train.py --task Isaac-PickPlace-GR1T2-Abs-v0 --algo bc \
      --normalize_training_actions --dataset ./$D/$A.hdf5 --log_dir v4 --name v4_${A}_s$S > $OUT/logs/train_${A}_s$S.log 2>&1 &
  done
  wait
  for S in 1 2; do touch $OUT/train_${A}_s$S.done; done
  echo "$A train done $(date +%T)" >> $OUT/progress.txt
done
touch $OUT/TRAIN_ALL_DONE; echo TRAIN_ALL_DONE >> $OUT/progress.txt
