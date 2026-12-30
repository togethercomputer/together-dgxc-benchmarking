echo "gpus: $(nvidia-smi -L | wc -l)"
nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total,ecc.errors.corrected.aggregate.total,pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active,fabric.state,fabric.status --format=csv,noheader
echo "remap:"; nvidia-smi --query-remapped-rows=remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure --format=csv,noheader | sort | uniq -c
echo "nvlink:"; nvidia-smi nvlink --status | grep -E "Link [0-9]+:" | sed 's/.*Link [0-9]*: //' | sort | uniq -c
echo "ib:"; for p in /sys/class/infiniband/*/ports/1; do d=${p#/sys/class/infiniband/}; echo "${d%%/*} $(cat $p/link_layer) $(cat $p/state) $(cat $p/rate) downed=$(cat $p/counters/link_downed 2>/dev/null) symerr=$(cat $p/counters/symbol_error 2>/dev/null)"; done
echo "governor:"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>&1 | sort | uniq -c | head -3
echo "uptime: $(cat /proc/uptime)"; grep -E "MemTotal|MemAvailable" /proc/meminfo
echo "dmesg lines: $(dmesg 2>&1 | wc -l)"
dmesg 2>&1 | grep -iE "NVRM: Xid|SXid|hardware error|machine check|AER:.*error|not permitted|fallen off|I/O error|out of memory" | tail -15
