MB=/opt/Megatron-Bridge; cd $MB
ls scripts/performance; echo ----; find . -path ./3rdparty -prune -o -name "*workload_base_configs*" -print | head -20
echo ---- PP; grep -nE "CUDNN|cudnn|expandable|GRAPH_REGISTER|DEVICE_MAX_CONN|NVLINK_DOMAIN|def |model_recipe_name|model_family_name" scripts/performance/perf_plugins.py | head -80
echo ---- lightning; f=$(find . -name "*lightning*workload*" | head -1); echo $f; grep -nE "B200" $f | head; grep -nE -A25 "B200_BF16_V1 *=" $f | head -40
echo ---- run_script args; grep -nE "add_argument\(\"--(model_recipe_name|config_variant|compute_dtype|global_batch_size|micro_batch_size|gpu)\"" -A2 scripts/performance/argument_parser.py | head -30
