# gpu-dp-2w44b raw archive (Dec 24–30, 2026)

Everything that was saved on the cluster node under `~/nccl-stragglers/`, copied here before
the cluster was deleted. The curated reports and results are in `../benchmarks/`,
`../benchmarks-256gpu/` and `../../../../worklog/`; this folder holds the raw material behind them.

| Folder | What |
|---|---|
| `20261224-gpu-dp-2w44b/` | 8-node phase: NCCL tests, straggler sweeps, NVLS/SHARP, first Megatron-Bridge runs, raw scratch files |
| `20261227-gpu-dp-2w44b-32node/` | 32-node NCCL test (pairs, Ring, SHARP) |
| `20261228-gpu-dp-2w44b-256gpu/` | 256-GPU benchmark runs (logs, plans, runners, results), DMA-BUF HybridEP, tutorial runs |

Changes from the original copy:
- Private IPs replaced with `10.0.0.x`; local session paths replaced with `<scratch>/`.
- Python `__pycache__` removed; `20261224-gpu-dp-2w44b.tar.gz` left out (same files as the folder).
- `20261228-gpu-dp-2w44b-256gpu/tut/runs1.tgz` unpacked into `tut/runs1/`.
- About 140 files are empty (0 bytes) in the original too, mostly logs saved before a pod printed anything.
