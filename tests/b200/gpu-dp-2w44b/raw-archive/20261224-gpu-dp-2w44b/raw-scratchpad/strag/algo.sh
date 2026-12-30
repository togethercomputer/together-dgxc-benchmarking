for i in $(seq 1 720); do grep -q "^CHAIN DONE" <scratch>/tasks/byanll05w.output && break; sleep 5; done
grep -q "^CHAIN DONE" <scratch>/tasks/byanll05w.output || { echo "earlier queue never finished; not starting"; exit 1; }
python3 -u <scratch>/scratchpad/strag/algo.py; echo "ALGO DONE $(date)"
