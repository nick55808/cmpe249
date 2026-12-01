#!/bin/bash
# Launch the three v6 drivers inside the tq container (each in its own session; logs in out_v6/).
cd /workspace/teleopq && mkdir -p out_v6/logs
S=repo/v6/scripts
setsid nohup bash $S/run_v6_gen.sh   > out_v6/gen_driver.log   2>&1 < /dev/null &
setsid nohup bash $S/run_v6_train.sh > out_v6/train_driver.log 2>&1 < /dev/null &
setsid nohup bash $S/run_v6_eval.sh  > out_v6/eval_driver.log  2>&1 < /dev/null &
echo "v6 started $(date +%T)" >> out_v6/progress.txt
