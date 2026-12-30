MB=/opt/Megatron-Bridge; cd $MB/scripts/performance
sed -n 1,60p dump_perf_configs.py | grep -vE "^#|^$" | head -40
echo ---- parser; grep -oE "\"--[a-z_]+\"" argument_parser.py | tr '\n' ' ' | head -c 3000; echo
echo ---- env; grep -rnlE "NVTE_NORM_FWD_USE_CUDNN" $MB/src $MB/scripts | head; 
f=$(grep -rlE "NVTE_NORM_FWD_USE_CUDNN" $MB/src $MB/scripts | grep -v test | head -1); grep -nE "CUDNN|expandable|GRAPH_REGISTER|DEVICE_MAX_CONN|NVLINK_DOMAIN|lightning|qwen3|gpt_oss|super" $f | head -60
echo ---- configs; grep -rlE "LIGHTNING.*B200|nemotron_3_5_lightning" $MB/src $MB/scripts 2>/dev/null | grep -v test | head
