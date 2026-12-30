dmesg | grep "NVRM: Xid" | grep "): 94" | sed -E 's/^\[[^]]*\] //; s/pid=[0-9]+/pid=N/; s/PCI:[0-9a-f:]+/PCI/; s/[0-9]+x?[0-9a-f]{6,}/X/g' | sort | uniq -c | sort -rn | head -3 | cut -c1-260
echo "gpus=$(nvidia-smi -L | wc -l) fabric_ok=$(nvidia-smi --query-gpu=fabric.status --format=csv,noheader | grep -c Success) nvlinks=$(nvidia-smi nvlink --status | grep -c 'GB/s')"
nvidia-smi --query-gpu=index,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total --format=csv,noheader | grep -v ", 0, 0, 0$"
nvidia-smi --query-remapped-rows=gpu_bus_id,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure --format=csv,noheader | grep -v ", 0, No, No"
nvidia-smi -q | grep -iE "GPU Recovery Action|Channel Repair Pending|TPC Repair Pending|Unrepairable" | sort | uniq -c
