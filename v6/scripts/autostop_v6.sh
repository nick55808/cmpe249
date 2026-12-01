#!/bin/bash
# Stop (not terminate) this instance 60 min after v6 finishes (time to pack results), so it never idles if the
# AWS connector is signed out. Safety cap: stop after 22 h. Results stay on the disk.
START=$(date +%s)
while ! grep -q EVAL_ALL_DONE /home/ubuntu/tq/out_v6/progress.txt 2>/dev/null; do
  sleep 120
  [ $(( $(date +%s) - START )) -gt 79200 ] && { echo "autostop: 22h cap $(date -u +%T)" >> /home/ubuntu/tq/out_v6/progress.txt; break; }
done
sleep 3600
echo "autostop: shutting down $(date -u +%T)" >> /home/ubuntu/tq/out_v6/progress.txt
shutdown -h now
