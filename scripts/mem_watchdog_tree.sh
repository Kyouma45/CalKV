#!/bin/zsh
# Usage: mem_watchdog_tree.sh <parent pid>. LAST RESORT against a machine hang only (the user is fine with full memory
# use, 2026-11-25): attach to CPU side jobs, never to the GPU queue. Kills the tree only if free memory stays below 5%
# for 60 s, OR on heavy sustained swap-OUT pressure: swap-outs above 4000 pages/s (~64 MB/s) for 12 consecutive 10-s
# samples. Not signals: swap occupancy (a 16 GB job start pushes cold app pages out once) and swap-ins (apps paging
# back in after a big job frees memory); both fired falsely on 2026-11-25.
cd "$(dirname "$0")/.."
PID=$1
sw() { vm_stat | awk '/Swapouts/ {gsub("\\.","",$2); print $2}'; }
killtree() { local c; for c in $(pgrep -P $1); do killtree $c; done; kill $1 2>/dev/null; }
prev=$(sw); hot=0; low=0
while kill -0 $PID 2>/dev/null; do
  sleep 10
  free=$(memory_pressure | tail -1 | grep -oE '[0-9]+')
  cur=$(sw); rate=$(( (cur - prev) / 10 )); prev=$cur
  if [ "$rate" -gt 4000 ]; then hot=$((hot + 1)); else hot=0; fi
  if [ "$free" -lt 5 ]; then low=$((low + 1)); else low=0; fi
  if [ "$low" -ge 6 ] || [ "$hot" -ge 12 ]; then
    killtree $PID  # a killed lock owner's lock is reclaimed by heavy_lock (dead PID)
    echo "$(date +%H:%M:%S) watchdog killed tree $PID (free=${free}%, swap-outs ${rate} pages/s x${hot})" >> results/queue.log
  fi
done
