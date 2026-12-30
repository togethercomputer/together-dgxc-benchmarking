I=$JOB_COMPLETION_INDEX
phase(){ # tag nnodes noderank master port
 tag=$1 nn=$2 nr=$3 m=$4 port=$5
 until getent hosts a2a-$m.a2a >/dev/null; do sleep 1; done
 env TAG=$tag NCCL_DEBUG=WARN timeout -k 10 300 torchrun --nnodes=$nn --nproc_per_node=8 --node_rank=$nr --master_addr=a2a-$m.a2a --master_port=$port /w/a2a.py 2>&1 | grep -vE "OMP_NUM|^\*+$" | tail -20
 echo "PHASE $tag node=$NODE_NAME rc=${PIPESTATUS[0]}"
}
phase a2a_1n 1 0 $I 29601
phase a2a_8n 8 $((I%8)) $((I/8*8)) 29602
phase a2a_32n 32 $I 0 29603
phase a2a_32n_repeat 32 $I 0 29604
echo ALLPHASES
