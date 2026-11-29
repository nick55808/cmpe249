#!/bin/bash
# TeleopQ v4b: add training seeds 3 and 4 for EVERY arm (decided Nov 24 after v4 showed a 62-point seed spread;
# same datasets, same config; only the robomimic training seed changes). Two arms train at a time (4 runs).
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v4; D=datasets/v4
run_arm() { A=$1
  for S in 3 4; do
    [ -f $OUT/train_${A}_s$S.done ] && continue
    mkdir -p $D/train; cp $D/$A.hdf5 $D/train/${A}_s$S.hdf5
    TQ_SEED=$S ./isaaclab.sh -p $T/repo/v4/scripts/tq_train.py --task Isaac-PickPlace-GR1T2-Abs-v0 --algo bc \
      --normalize_training_actions --dataset ./$D/train/${A}_s$S.hdf5 --log_dir v4 --name v4_${A}_s$S > $OUT/logs/train_${A}_s$S.log 2>&1 &
  done
  wait; for S in 3 4; do touch $OUT/train_${A}_s$S.done; done
  echo "$A train s3+s4 done $(date +%T)" >> $OUT/progress.txt
}
for PAIR in "q smooth" "random all" "q_noV vl" "oracle"; do
  for A in $PAIR; do run_arm $A & done; wait
done
touch $OUT/TRAIN_B_DONE; echo TRAIN_B_DONE >> $OUT/progress.txt
