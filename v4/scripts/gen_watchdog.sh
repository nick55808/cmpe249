#!/bin/bash
# TeleopQ v4: restart a Mimic generation that hangs at startup (seen once: 0% CPU, no progress for 57 min).
# Rule: if the current gen log has no "successful demos" line and has not been written for 8 minutes, kill and restart the gen driver.
T=/workspace/teleopq; OUT=$T/out_v4; D=/workspace/isaaclab/datasets/v4
while [ ! -f $D/GEN_ALL_DONE ]; do
  sleep 120
  A=$(grep "gen start" $OUT/progress.txt | tail -1 | awk '{print $1}'); [ -z "$A" ] && continue
  grep -q "^$A gen end" $OUT/progress.txt && continue
  LOG=$OUT/logs/gen_$A.log; [ -f $LOG ] || continue
  AGE=$(( $(date +%s) - $(stat -c %Y $LOG) ))   # seconds since the log was last written
  if [ $AGE -gt 480 ] && ! grep -qa "successful demos" $LOG; then
    for p in $(ps -eo pid,args | grep "[b]ash repo/v4/scripts/run_v4_gen.sh" | awk '{print $1}'); do kill -9 $p; done
    for p in $(ps -eo pid,args | grep "[g]enerate_dataset.py" | awk '{print $1}'); do kill -9 $p; done
    sleep 3; rm -f $D/$A.hdf5 $D/$A.done; mv $LOG $OUT/logs/discarded/gen_${A}_hung_$(date +%H%M).log
    echo "$A gen hung at startup, watchdog restart $(date +%T)" >> $OUT/progress.txt
    cd $T && PYTHONUNBUFFERED=1 setsid nohup bash repo/v4/scripts/run_v4_gen.sh > $OUT/gen_driver.log 2>&1 < /dev/null &
  fi
done
