MB=/opt/Megatron-Bridge; cd $MB
echo "##### environment.py"; grep -vE "^#|^$" src/megatron/bridge/perf_recipes/environment.py | head -40
echo "##### run_recipe.py"; grep -vE "^#|^$" scripts/performance/run_recipe.py | head -120
echo "##### env_vars usage"; grep -rnE "env_vars" src/megatron/bridge scripts/performance --include=*.py | grep -v "perf_recipes/.*/(gb|b|vr|h)[0-9]" | grep -vE "cfg.env_vars = \{" | head -30
echo "##### bootstrap"; grep -vE "^#|^$" scripts/performance/bootstrap.py | head -60
