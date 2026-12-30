#!/usr/bin/env python3
"""collect_metrics.py LOG [LOG...]: performance numbers from Megatron-Bridge training logs.

Reads the lines Megatron prints on the last pipeline rank:
  iteration  12/ 30 | ... | elapsed time per iteration (ms): 1234.5 | ... | global batch size: 16 | ...
  Step Time : 1.23s GPU utilization: 812.3MODEL_TFLOP/s/GPU
  [Rank 0] (after 1 iterations) memory (GB) | ... | mem-max-allocated-gigabytes: 95.1 | ...

Formulas (seq = 8192 for Llama 3.1 8B here):
  tokens/s         = GBS * seq / step_time
  tokens/s/GPU     = tokens/s / GPUs
  MFU              = TFLOP/s/GPU / peak TFLOP/s/GPU   (peak: B200 dense BF16, see --peak)
Steps 1..SKIP are warm-up (compilation, CUDA-graph capture) and are left out.
"""
import argparse, json, re, statistics, sys
ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--gpus", type=int, required=True, help="total GPUs of the run")
ap.add_argument("--seq", type=int, default=8192)
ap.add_argument("--skip", type=int, default=5, help="warm-up steps to ignore")
ap.add_argument("--peak", type=float, default=2250.0, help="peak dense BF16 TFLOP/s per GPU (B200 datasheet: 2.25 PFLOPS)")
a = ap.parse_args()
it = re.compile(r"iteration\s+(\d+)/\s*\d+ .*?elapsed time per iteration \(ms\): ([\d.]+).*?global batch size:\s+(\d+)")
tf = re.compile(r"Step Time : ([\d.]+)s GPU utilization: ([\d.]+)MODEL_TFLOP/s/GPU")
mem = re.compile(r"mem-max-allocated-gigabytes: ([\d.]+)")
steps, tflops, mems, gbs = {}, [], [], None
for f in a.logs:
    for line in open(f, errors="replace"):
        m = it.search(line)
        if m: steps[int(m[1])] = float(m[2]) / 1000; gbs = int(m[3])
        m = tf.search(line)
        if m: tflops.append(float(m[2]))
        m = mem.search(line)
        if m: mems.append(float(m[1]))
if not steps: sys.exit("no 'iteration' lines found: is this the log of the LAST rank?")
keep = [t for s, t in sorted(steps.items()) if s > a.skip]
tfk = tflops[a.skip:] if len(tflops) > a.skip else tflops
mean, med = statistics.mean(keep), statistics.median(keep)
tps = gbs * a.seq / mean
r = dict(gpus=a.gpus, gbs=gbs, steps_used=len(keep), step_mean_s=round(mean, 3), step_median_s=round(med, 3),
         tokens_per_s=round(tps), tokens_per_s_per_gpu=round(tps / a.gpus),
         tflops_per_gpu=round(statistics.mean(tfk), 1) if tfk else None,
         mfu_pct=round(100 * statistics.mean(tfk) / a.peak, 1) if tfk else None,
         max_mem_gb=max(mems) if mems else None)
print(json.dumps(r))
