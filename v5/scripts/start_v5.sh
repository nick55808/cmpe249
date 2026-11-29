#!/bin/bash
# Launch the three v5 drivers inside the tq container (each in its own session; logs in out_v5/).
cd /workspace/teleopq && mkdir -p out_v5/logs
S=repo/v5/scripts
setsid nohup bash $S/run_v5_gen.sh   > out_v5/gen_driver.log   2>&1 < /dev/null &
setsid nohup bash $S/run_v5_train.sh > out_v5/train_driver.log 2>&1 < /dev/null &
setsid nohup bash $S/run_v5_eval.sh  > out_v5/eval_driver.log  2>&1 < /dev/null &
echo "v5 started $(date +%T)" >> out_v5/progress.txt
