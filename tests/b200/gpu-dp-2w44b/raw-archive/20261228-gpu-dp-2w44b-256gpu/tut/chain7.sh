S=<scratch>/scratchpad
while pgrep -f "driver.sh (weak|recipe) 32" >/dev/null; do sleep 15; done
cd $S/tut && for f in mn/tut-l8b-recipe-32n.*; do cp "$f" "mn/repeat-weak-32n.${f##*.}"; done; cp mn/tut-l8b-recipe-32n.node0.log mn/repeat-weak-32n.node0.log; cp mn/tut-l8b-recipe-32n.node31.log mn/repeat-weak-32n.node31.log; bash driver.sh recipe 32 > mn_32_recipe_fixed.log 2>&1
sed -i 's/^while pgrep.*$/true/' $S/nemo/bench/fix6.sh
bash $S/nemo/bench/fix6.sh > $S/nemo/bench/fix6_chain.log 2>&1
