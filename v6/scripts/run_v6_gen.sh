#!/bin/bash
# TeleopQ v6 step 2: per arm, merge its seeds and let Isaac Lab Mimic generate 300 demos (same settings as v1/v4).
# Built-in hang guard (v4 saw one startup hang): if a run shows no "successful demos" line and its log is silent
# for 20 min, kill it and retry (max 3 tries); hung logs are kept in logs/discarded/.
export PYTHONUNBUFFERED=1
cd /workspace/isaaclab
T=/workspace/teleopq; OUT=$T/out_v6; D=datasets/v6; mkdir -p $OUT/logs/discarded $D/src
for A in clean lat100 lat250 occP occH jit5 jit15; do
  [ -f $D/$A.done ] && continue
  SEEDS=$(./isaaclab.sh -p -c "import json;print(' '.join('datasets/v3/seeds/'+s+'.hdf5' for s in json.load(open('$OUT/arms_v6.json'))['$A']))" 2>/dev/null | grep '^datasets/' | tail -1)
  ./isaaclab.sh -p $T/repo/v4/scripts/tq_merge.py $D/src/$A.hdf5 $SEEDS > $OUT/logs/merge_$A.log 2>&1
  for TRY in 1 2 3; do
    LOG=$OUT/logs/gen_$A.log; rm -f $D/$A.hdf5
    echo "$A gen start $(date +%T) try $TRY" >> $OUT/progress.txt
    setsid ./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/generate_dataset.py --device cpu --headless --num_envs 20 \
      --generation_num_trials 300 --input_file $D/src/$A.hdf5 --output_file $D/$A.hdf5 > $LOG 2>&1 &
    PID=$!; HUNG=0
    while kill -0 $PID 2>/dev/null; do
      sleep 60
      if ! grep -qa "successful demos" $LOG && [ $(( $(date +%s) - $(stat -c %Y $LOG) )) -gt 1200 ]; then
        kill -9 -- -$PID 2>/dev/null; HUNG=1; break
      fi
    done
    wait $PID 2>/dev/null
    if [ $HUNG = 1 ]; then mv $LOG $OUT/logs/discarded/gen_${A}_hung_try$TRY.log; echo "$A gen hung, retry $(date +%T)" >> $OUT/progress.txt; continue; fi
    break
  done
  R=$(grep -ao "[0-9]*/[0-9]* ([0-9.]*%) successful" $OUT/logs/gen_$A.log | tail -1)
  echo "$A gen end $(date +%T) $R" >> $OUT/progress.txt
  touch $D/$A.done
done
touch $D/GEN_ALL_DONE; echo GEN_ALL_DONE >> $OUT/progress.txt
