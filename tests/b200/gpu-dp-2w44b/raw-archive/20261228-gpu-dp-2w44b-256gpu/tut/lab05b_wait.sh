export KUBECONFIG=<scratch>/scratchpad/kubeconfig-ip
S=<scratch>/scratchpad
kubectl wait -n nemotron job/tut-llama8b-2n --for=condition=Complete --timeout=1800s
{ echo '$ kubectl get job -n nemotron tut-llama8b-2n'; kubectl get job -n nemotron tut-llama8b-2n
  echo '$ kubectl logs -n nemotron tut-llama8b-2n-1-<suffix> | grep "iteration" | tail -3'
  p=$(kubectl get pods -n nemotron -l batch.kubernetes.io/job-name=tut-llama8b-2n,batch.kubernetes.io/job-completion-index=1 -o name)
  kubectl logs -n nemotron $p | grep -a "iteration" | tail -3; } >> $S/tut/lab05b-transcript.txt 2>&1
for i in 0 1; do p=$(kubectl get pods -n nemotron -l batch.kubernetes.io/job-name=tut-llama8b-2n,batch.kubernetes.io/job-completion-index=$i -o name); kubectl logs -n nemotron $p | grep -av "NCCL INFO" > $S/tut/lab05b-node$i.log; done
python3 /home/johnson/nemotron-training-manual/scaling-tutorial/scripts/collect_metrics.py $S/tut/lab05b-node0.log $S/tut/lab05b-node1.log --gpus 16
{ echo '$ kubectl delete -f /tmp/job-2n.yaml'; kubectl delete -f $S/tut/job-2n.yaml; } >> $S/tut/lab05b-transcript.txt 2>&1
