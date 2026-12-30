for g in 1 2 4 8; do sudo docker exec nemo-lab bash -c "timeout 1500 bash /workspace/tut/labs/commands/train.sh $g > /workspace/runs/lab-${g}gpu.console 2>&1; echo g=$g rc=\$?"; done
for g in 1 2 4 8; do python3 /home/johnson/nemotron-training-manual/scaling-tutorial/scripts/collect_metrics.py /home/johnson/tut-runs/lab-${g}gpu.log --gpus $g; done
