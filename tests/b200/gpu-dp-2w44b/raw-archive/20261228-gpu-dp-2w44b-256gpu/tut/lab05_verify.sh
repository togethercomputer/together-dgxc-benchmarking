export KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip
M=$(kubectl get pod -n nemotron tut-lab-0 -o jsonpath='{.status.podIP}')
kubectl exec -n nemotron tut-lab-1 -- bash -c "setsid nohup bash /workspace/tut/labs/commands/train-2node.sh 1 $M > /workspace/runs/lab05-node1.console 2>&1 < /dev/null & sleep 1; echo node1 started"
kubectl exec -n nemotron tut-lab-0 -- bash -c "timeout 1200 bash /workspace/tut/labs/commands/train-2node.sh 0 $M > /workspace/runs/lab05-node0.console 2>&1; echo node0 rc=\$?"
sleep 20
for p in 0 1; do kubectl exec -n nemotron tut-lab-$p -- bash -c "head -1 /workspace/runs/lab05-node$p.console; grep -c 'iteration .*/ *30' /workspace/runs/lab05-node$p.log"; done
