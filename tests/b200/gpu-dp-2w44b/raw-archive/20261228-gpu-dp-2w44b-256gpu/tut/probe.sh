cd /opt/Megatron-Bridge/scripts/performance
mkdir -p /tmp/cfg
for n in 1 8 256; do
  gbs=$((16*n))
  python3 run_script.py --model_family_name llama --model_recipe_name llama3_8b --gpu b200 --compute_dtype bf16 --num_gpus $n --gpus_per_node $(( n<8 ? n : 8 )) --global_batch_size $gbs --max_steps 30 --data mock --tokenizer_type NullTokenizer --vocab_size 128256 --dryrun --save_config_filepath /tmp/cfg/cfg_${n}.yaml > /tmp/cfg/log_$n.txt 2>&1
  echo "== n=$n rc=$?"; grep -iE "recipe|Error|Traceback" /tmp/cfg/log_$n.txt | grep -v Warning | head -5 | cut -c1-220
  [ -f /tmp/cfg/cfg_$n.yaml ] && grep -E "^\s*(tensor_model_parallel_size|pipeline_model_parallel_size|context_parallel_size|sequence_parallel|global_batch_size|micro_batch_size|seq_length|num_layers|hidden_size|ffn_hidden_size|num_attention_heads|num_query_groups|recompute_granularity|recompute_modules|cuda_graph_impl|cuda_graph_scope|use_distributed_optimizer|train_iters|vocab_size|bf16|fp8|data_parallel_size|manual_gc|manual_gc_interval):" /tmp/cfg/cfg_$n.yaml | sort | uniq | tr -s ' ' | tr '\n' ';'
  echo
done
cp /tmp/cfg/cfg_8.yaml /p2/ 2>/dev/null; true
echo "== full cfg 8"; cat /tmp/cfg/cfg_8.yaml | head -400
