#!/bin/bash
# TeleopQ v4 step 2: for each arm, merge its seeds and let Isaac Lab Mimic generate 300 successful demos (same settings as v1).
export PYTHONUNBUFFERED=1
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v4; D=datasets/v4; mkdir -p $OUT/logs $D/src
ARMS="q smooth random all q_noV vl oracle"
for A in $ARMS; do
  [ -f $D/$A.done ] && continue
  SEEDS=$(./isaaclab.sh -p -c "import json;print(' '.join('datasets/v3/seeds/'+s+'.hdf5' for s in json.load(open('$OUT/arms.json'))['$A']))" 2>/dev/null | grep '^datasets/' | tail -1)
  ./isaaclab.sh -p $T/repo/v4/scripts/tq_merge.py $D/src/$A.hdf5 $SEEDS > $OUT/logs/merge_$A.log 2>&1
  echo "$A gen start $(date +%T)" >> $OUT/progress.txt
  ./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/generate_dataset.py --device cpu --headless --num_envs 20 \
    --generation_num_trials 300 --input_file $D/src/$A.hdf5 --output_file $D/$A.hdf5 > $OUT/logs/gen_$A.log 2>&1
  R=$(grep -ao "[0-9]*/[0-9]* ([0-9.]*%) successful" $OUT/logs/gen_$A.log | tail -1)
  echo "$A gen end $(date +%T) $R" >> $OUT/progress.txt
  touch $D/$A.done
done
touch $D/GEN_ALL_DONE; echo GEN_ALL_DONE >> $OUT/progress.txt
