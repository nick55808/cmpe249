#!/bin/bash
# TeleopQ v6 step 3: BC-RNN, 2000 epochs, training seeds 1-4 per arm (4 runs in parallel, each on its own dataset copy).
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v6; D=datasets/v6
for A in clean lat100 lat250 occP occH jit5 jit15; do
  while [ ! -f $D/$A.done ]; do sleep 60; done
  for S in 1 2 3 4; do
    [ -f $OUT/train_${A}_s$S.done ] && continue
    mkdir -p $D/train; cp $D/$A.hdf5 $D/train/${A}_s$S.hdf5
    TQ_SEED=$S ./isaaclab.sh -p $T/repo/v4/scripts/tq_train.py --task Isaac-PickPlace-GR1T2-Abs-v0 --algo bc \
      --normalize_training_actions --dataset ./$D/train/${A}_s$S.hdf5 --log_dir v6 --name v6_${A}_s$S > $OUT/logs/train_${A}_s$S.log 2>&1 &
  done
  wait; for S in 1 2 3 4; do touch $OUT/train_${A}_s$S.done; done
  echo "$A train s1-s4 done $(date +%T)" >> $OUT/progress.txt
done
touch $OUT/TRAIN_ALL_DONE; echo TRAIN_ALL_DONE >> $OUT/progress.txt
