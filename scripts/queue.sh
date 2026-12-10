#!/bin/zsh
# Sequential GPU queue (one MPS job at a time). Every stage is resumable.
# MPS high-watermark: allocations beyond ~70% of the recommended working set raise OOM instead of swapping the
# machine (a 16K capture reached a 36 GB footprint on this 32 GB machine).
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
L=results/queue.log
run() { echo "$(date +%H:%M:%S) START $*" >> $L; "$@"; echo "$(date +%H:%M:%S) END rc=$? $2" >> $L; }
while pgrep -f "scripts/phase2_layer|scripts/phase1.py" >/dev/null; do sleep 20; done   # GPU jobs only (CPU-side eval chains run alongside)
G="--source pg19 --L 8192 --W 256 --n_train 16 --n_val 4 --steps 300 --eval_every 50 --lr_rest 2e-2 --group 1 --head_groups 2 --tag lc8k"
# GATE, layer-local, N/W = 32 at 8K / W = 256 (PG-19). Gate variants first (every bank variant at its own byte cost),
# then B3w (H2). Training-free B1m / B1 are evaluated in the same pass.
run python3 -u scripts/phase2_layer.py ${=G} --layers 12,26 --variants B5,B3,B5_M2,B1m_moment,B1_mean > results/phase2/log_lc8k.txt 2>&1
run python3 -u scripts/phase2_layer.py ${=G} --layers 25,24,14,8 --variants B5,B3,B5_M2,B1m_moment,B1_mean >> results/phase2/log_lc8k.txt 2>&1
run python3 -u scripts/phase2_layer.py ${=G} --layers 12,26,25,24,14,8 --variants B3w >> results/phase2/log_lc8k.txt 2>&1
echo "$(date +%H:%M:%S) QUEUE DONE" >> $L
