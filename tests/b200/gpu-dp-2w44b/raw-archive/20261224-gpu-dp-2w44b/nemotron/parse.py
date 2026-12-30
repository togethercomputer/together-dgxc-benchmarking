import re,sys,statistics as S
for f in sys.argv[1:]:
    t={int(m[1]):float(m[2]) for m in re.finditer(r"iteration +(\d+)/ *\d+ .*?elapsed time per iteration \(ms\): ([\d.]+)",open(f).read())}
    s=[t[i]/1000 for i in sorted(t) if i>=5]
    if not s: print(f,"no steps"); continue
    med=S.median(s); mean=S.mean(s); fast=[x for x in s if x<med*1.05]; slow=[x for x in s if x>med*1.05]
    tok=4096*8192/mean/64
    print(f"{f.split('.')[0]}: steps={len(s)} (5-{max(t)}) median={med:.2f}s mean={mean:.2f}s min={min(s):.2f} max={max(s):.2f} slow(>5%)={len(slow)} tokens/s/GPU={tok:,.0f} vsNVIDIA={tok/32768*100:.1f}%")
    print("  steps:", " ".join(f"{x:.1f}" for x in s))
