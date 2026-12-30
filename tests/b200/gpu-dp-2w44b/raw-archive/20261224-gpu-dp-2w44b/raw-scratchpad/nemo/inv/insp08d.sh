P=/opt/Megatron-Bridge/src/megatron/bridge/perf_recipes
ls $P $P/*/b200 2>&1 | head -40
for f in $P/qwen/b200/*.py $P/gpt_oss/b200/*.py $P/nemotronh/b200/*.py; do echo "##### $f"; cat $f; done
