#!/bin/zsh
# Master GPU queue: one MPS job at a time; CPU work may overlap (the user is fine with full memory use, 2026-11-25).
# Every stage skips finished work, so the queue can be restarted at any time. Critical path first. Competitor tuning
# runs separately on CPU (scripts/cpu_tune.sh).
#   1. knapsack Stage 1 (17 new candidates)        2. sampler config        3. arm (c) joint      4. arm (a) joint
#   5. knapsack VAL check + one-pass r_l (STOP before any test eval; report)
#   6. F1 seed 2 joint + test eval                 7. competitor VAL tuning (resumes per config)
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
Q=results/queue.log
LV=results/eval/log_knapsack_val.txt
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
source scripts/heavy_lock.sh  # CPU evals share one slot with the blinded sweep runner
run() { log "START $*"; "$@"; local rc=$?; log "END rc=$rc $2"; return $rc; }
ev() { heavy_lock; run python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@"; local rc=$?; heavy_unlock; return $rc; }
evname() { [ -f "results/eval/Qwen3-0.6B-Base_$1.json" ]; }
plateau() {  # $1 joint JSON, $2 steps: exit 0 iff val KL changed by > -1% over the last 25 steps
  python3 - $1 $2 <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
}
joint() {  # $1 tag, $2 init seed, rest: selection args. 200 steps, +100 while not plateaued (max 600)
  local tag=$1 iseed=$2; shift 2
  local steps=200 J=results/phase2/joint_${tag}_B3.json
  [ -f results/phase2/joint_${tag}_B3.ckpt.json ] && steps=$(python3 -c "import json; print(max(200, (json.load(open('results/phase2/joint_${tag}_B3.ckpt.json'))['next_step'] + 99) // 100 * 100))")
  while true; do
    run python3 -u scripts/phase2_joint.py --variant B3 --init_tag lc8k --init_seed $iseed --seed $iseed --tag $tag \
      --steps $steps --eval_every 25 --resume "$@" >> results/phase2/log_master.txt 2>&1 || { log "$tag FAILED: STOP"; exit 1; }
    plateau $J $steps && return 0
    steps=$((steps + 100)); log "$tag not plateaued: extending to $steps steps"
    [ $steps -gt 600 ] && { log "$tag still not plateaued at 600: STOP, report"; exit 1; }
  done
}
while pgrep -f "scripts/phase2_layer|scripts/phase2_joint" >/dev/null; do sleep 60; done  # GPU jobs only (CPU evals overlap)
log "MASTER START"

# 1-2. knapsack Stage 1 + config
run python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W 256 --n_train 16 --n_val 4 --steps 300 --eval_every 50 \
  --lr_rest 2e-2 --group 1 --head_groups 2 --tag lc8k --layers 0,1,2,3,4,7,9,10,15,17,18,19,20,21,22,23,27 --variants B3 \
  >> results/phase2/log_master.txt 2>&1 || { log "knapsack Stage 1 FAILED: STOP"; exit 1; }
AMTR_DEVICE=cpu run python3 scripts/knapsack_tools.py config --tag lc8k >> results/phase2/log_master.txt 2>&1 || { log "config FAILED: STOP"; exit 1; }
# 3-4. joint arms
joint lc8k_c 0 --sampler_json results/phase2/knapsack_sampler_lc8k.json
joint lc8k_a15 0 --modes_json results/eval/knapsack_modes_lc8k_llr_f15.json
joint lc8k_a35 0 --modes_json results/eval/knapsack_modes_lc8k_llr_f35.json
# 5. VAL check (CPU) + r_l + OUR three-mode test sweep, in the background while the GPU moves on to F1 seed 2.
#    /tmp/amtr_priority makes the blinded competitor runner yield the CPU-eval slot to this critical path.
(
touch /tmp/amtr_priority
trap 'rm -f /tmp/amtr_priority' EXIT
export AMTR_DEVICE=cpu
M15=results/eval/knapsack_modes_lc8k_llr_f15.json
M35=results/eval/knapsack_modes_lc8k_llr_f35.json
evname kval_c_f1point || ev --method fold --variant B3 --params_tag lc8k_c --layers 12,26,25,24,14,8 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_c_f1point >> $LV 2>&1 || { log "eval kval_c_f1point FAILED: STOP"; exit 1; }
evname kval_c_f15 || ev --method fold --variant B3 --params_tag lc8k_c --heads $M15 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_c_f15 >> $LV 2>&1 || { log "eval kval_c_f15 FAILED: STOP"; exit 1; }
evname kval_a_f15 || ev --method fold --variant B3 --params_tag lc8k_a15 --heads $M15 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_a_f15 >> $LV 2>&1 || { log "eval kval_a_f15 FAILED: STOP"; exit 1; }
evname kval_c_f35 || ev --method fold --variant B3 --params_tag lc8k_c --heads $M35 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_c_f35 >> $LV 2>&1 || { log "eval kval_c_f35 FAILED: STOP"; exit 1; }
evname kval_a_f35 || ev --method fold --variant B3 --params_tag lc8k_a35 --heads $M35 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_a_f35 >> $LV 2>&1 || { log "eval kval_a_f35 FAILED: STOP"; exit 1; }
python3 - <<'PY' >> $LV 2>&1
import json
k = lambda n: json.load(open(f"results/eval/Qwen3-0.6B-Base_{n}.json"))["tasks"]["pg19_val"]["mean"]["nll_key"]
pts = {"f15": {"c": k("kval_c_f15"), "a": k("kval_a_f15"), "a_source": "lc8k_a15", "role": "deciding"},
       "f35": {"c": k("kval_c_f35"), "a": k("kval_a_f35"), "a_source": "lc8k_a35", "role": "deciding"},
       "F1_point": {"c": k("kval_c_f1point"), "a": k("f1_val_B3_joint_bf16_L8192"), "a_source": "lc8k_joint (F1)",
                    "role": "secondary generalization check (not deciding)"}}
for v in pts.values():
    v["c_minus_a"] = v["c"] - v["a"]
    v["within_0.03"] = v["c_minus_a"] <= 0.03
out = {"rule": "PLAN.md §4 as amended 2026-11-25 19:00 IST (before any val-check number): (c) ADOPTED iff val key-NLL "
               "within 0.03 nats of (a) at BOTH deciding points (15%, 35%); the F1 point is secondary", "points": pts,
       "adopted": "c" if all(v["within_0.03"] for v in pts.values() if v["role"] == "deciding") else "a",
       "status": "mechanical outcome of the pre-registered rule (VAL only)"}
json.dump(out, open("results/eval/knapsack_valcheck.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PY
[ $? -eq 0 ] || { log "val check FAILED: STOP"; exit 1; }
if python3 -c "import json,sys; sys.exit(0 if json.load(open('results/eval/knapsack_valcheck.json'))['adopted']=='c' else 1)"; then
  [ -f results/eval/knapsack_rl_lc8k_c.json ] || { heavy_lock; run python3 scripts/knapsack_tools.py rl --tag lc8k --params_tag lc8k_c >> $LV 2>&1 || { heavy_unlock; log "r_l FAILED: STOP"; exit 1; }; heavy_unlock; }
  log "KNAPSACK VAL + RL DONE (adopted c)"
  # our three-mode TEST sweep (PLAN §4 fixed spec; pre-registered, no decision in between), 8 threads like the runner
  for PCT in 15 5 10 25 35 50; do
    N=sweep_ours_f$PCT
    evname $N && continue
    heavy_lock
    run python3 -c "import torch; torch.set_num_threads(8); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
      --method fold --variant B3 --heads results/eval/knapsack_modes_lc8k_rllc8k_c_f$PCT.json --params_tag lc8k_c --bank_bytes 2 --extra 0 \
      --L 8192 --W 256 --n_sink 4 --key_W 256 --n 20 --seed 0 --tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19 \
      --name $N >> results/eval/log_sweep_ours.txt 2>&1
    rc=$?; heavy_unlock
    [ $rc -eq 0 ] || { log "$N FAILED: STOP"; exit 1; }
  done
  log "OURS SWEEP DONE"
else
  log "KNAPSACK VAL DONE: (c) NOT adopted -> (a) per budget; test sweep NOT started (report first)"
fi
) &
VALPID=$!
# 6. F1 seed 2 (GPU joint; then its CPU eval)
joint lc8k_joint_s2 2
export AMTR_DEVICE=cpu
if [ ! -f results/eval/f1_seedrep_s2.json ]; then
  python3 - results/phase2/joint_lc8k_joint_s2_B3.json results/eval/plateau_F1_seed2.json <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
a, b = c[175], c[max(c)]
json.dump({"val_kl_175": a, "val_kl_last": b, "last_step": max(c), "rel_change": (b - a) / a, "plateaued": (b - a) / a > -0.01},
          open(sys.argv[2], "w"), indent=1)
PY
  touch /tmp/amtr_priority
  evname f1_fold_B3joint_bf16_s2_L8192 || ev --method fold --variant B3 --params_tag lc8k_joint_s2 --layers 12,26,25,24,14,8 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --name f1_fold_B3joint_bf16_s2_L8192 >> results/eval/log_cpu_gate.txt 2>&1 || { log "seed 2 eval FAILED: STOP"; exit 1; }
  python3 scripts/gate_decide.py --single f1_fold_B3joint_bf16_s2_L8192:65 --out results/eval/f1_seedrep_s2.json >> results/eval/log_cpu_gate.txt 2>&1
  log "F1 SEED 2 DONE"
fi
wait $VALPID
rm -f /tmp/amtr_priority
log "MASTER DONE"
