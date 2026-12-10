# AMTR-KV — Execution Plan

Tracks [`idea.md`](../idea.md): a **fixed, calibrated three-mode** allocation (EXACT / FOLD / DROP; per-conversation
re-scoring is an optional refinement, H3) and a banded **GDN-2 state bank** for FOLD layers. Hypothesis IDs (H1–H6) and ladder IDs (B0–B5) follow idea.md §3 and §6.
The critique is in [`ANALYSIS.md`](ANALYSIS.md), reading notes in [`phase0_5_overlap.md`](phase0_5_overlap.md).

## Compute strategy (user decision, 2026-11-23)

* **Primary machine: M4 Pro, 48 GB.** Runs all development and tests, Phases 1–2 and ablations at 0.6B / 1.7B / 4B, 8B Phase 1 profiling at 8–16K, and 8B Stage 1 adapter development at 8–16K. This M1 Pro (32 GB) is used for 0.6B work meanwhile.
* **Mac rules:**
  * One MPS job at a time.
  * 0.6B / 1.7B in fp32. At 4B / 8B, bf16 weights with fp32 statistics math (the decomposition always casts to fp32).
  * Never N×N attention: the chunked path sizes chunks automatically (`auto_q_chunk`).
  * Cap Mac runs at ≤ 32–64K. The macOS GPU limit is ~70–75% of RAM (~36 GB); 8B at 128K does not fit.
* **First step on the M4 Pro:** run `python3 scripts/bench_mac.py` (Qwen3-4B / 8B bf16 forward at 8K and 32K, peak memory, one-doc headroom pass → `results/bench_<host>.json`). Its numbers replace the rough estimates (~50–100× slower than an H100 on compute, ~12× on bandwidth). Evaluate MLX only if the benchmark shows PyTorch MPS is the bottleneck for large inference / profiling runs; don't port core code otherwise.
* **Portability:** device auto-detect (cuda → mps → cpu). Model via `AMTR_MODEL`, dtype via `AMTR_DTYPE`. WikiText falls back to `datasets.load_dataset` when not cached. All result paths are repo-relative.
* **Rented GPU (Vast.ai) only at the end** (Phase 3.5): final 8B adapters at 32K, Stage 1b end-to-end backprop, 64K–128K evaluation, CUDA-only baselines, fused kernels and throughput. Lean ≈ 350–600 H100-h (≈ $500–1,500); full ≈ 1,200–1,800 H100-h.

Model: Qwen3-0.6B-Base (local, MPS, fp32). Data: WikiText-2 long docs and synthetic NIAH / aggregation / variable tracking.
GPU work runs **one job at a time** through `scripts/queue.sh` (resumable; log in `results/queue.log`). CPU-only work may run alongside, with `scripts/mem_watchdog.sh`.

Status: `[ ]` todo · `[~]` in progress · `[x]` done

## Phase 0: Infrastructure: DONE

- [x] RoPE inversion · exact X/E decomposition · chunkwise GDN (grouped queries) · per-layer attention patching · prefix-cached runner
- [x] GDN-2: `chunk_gdn2`, `chunk_gdn2_hooked` (chunk-lagged write hook). Form verified against arXiv 2605.22791 Eq. 10. The repo's erase guard (`erase_guard`) is reproduced and tested in fp64
- [x] State bank `amtr/bank.py`: M states in one batched pass; window-relative bands; per-state regimes; surprise-gated `S_long`; RMSNorm + c_m; router; LSE gate; base ∈ {window = drop at init, mean = B1 at init}
- [x] **36 tests passing** (`python3 -m pytest tests`)

## Phase 0.5: Overlap check: DONE → `docs/phase0_5_overlap.md`, `literature_check.md` §(d), §(e)

## Phase 1: Taxonomy and ground truth (decision gate; H3, H6)

- [x] Profiles at W ∈ {256, 512, 1024}: m_out, headroom (mean, p99), entropy, max-prob and exp(H_E) within E
- [x] Whole-layer eviction ground truth: entropy ρ = +0.03 vs ΔNLL, headroom ρ = +0.77
- [x] **Gate (`scripts/phase1_taxonomy.py` → `results/phase1/taxonomy_W512.json`): PASSED.**
  - KV heads (224): A / B / C = 75 / **133** / 16 at defaults (h ≥ 0.10, NIAH-time max-prob ≥ 0.3). Type B is 31–79% across the threshold grid.
  - Layers: 6 A (0, 4, 5, 7, 10, 27), 10 B, 8 B* (one concentrated head), 4 C (6, 11, 13, 16).
  - Type B / B* layers carry 0.13 of the 0.17 total single-layer ΔNLL.
- [x] Cross-task stability (`scripts/phase1_tasks.py` on CPU; `scripts/h3_report.py`). Prose, NIAH, aggregation, variable tracking. Layer-score ρ: prose–NIAH 0.98, prose–vartrack 0.99, **aggregation 0.76–0.81 vs the rest**. Bottom-k Jaccard 0.52–1.0. Static (prose-calibrated) mask proxy regret 0.5–1.7% mean, ≤ 7% max. → H3 is secondary; aggregation is the candidate for an end-to-end regret test. QA is still to be added.
- [x] Last-64-query scorer vs full sequence: ρ = 0.97–0.99
- [~] Per-KV-head eviction ground truth (224 runs, checkpointed) and proxy curves: queued (H6)
- [~] **Taxonomy recheck at larger windows** (8K docs; profiles done on CPU, ground truth queued in `scripts/queue2.sh`). Mean rel. headroom 0.194 / 0.145 / 0.100 and type-B KV-head share (defaults) **63% / 55% / 46%** (strict h ≥ 0.2: 44% / 32% / 17%) at W = 512 / 1024 / 2048. Type B/B* layers: 22 / 18 / 16 of 28. On 4K docs: W = 512: 59%; W = 1024: 50%. Threshold-robust (4K, W = 512): 82% of ΔNLL in above-median-headroom layers, but only 31% in high-headroom ∧ below-median-concentration layers. ΔNLL shares at W = 1024 / 2048 pending

## Phase 2: Fold-operator ladder on type-B layers, then three-mode vs two-mode (H1, H2, H4, H5)

| ID | Mechanism | Status |
|----|-----------|--------|
| B0 | drop; **equal-byte drop** (W + 385) is the bar for all claims | done |
| B1 / B1m | mean compensation token / MomentKV moments (training-free) | done |
| B3 / B3w | single GDN-2 state / 3× key width (same bytes as the bank) | B3w queued on all type-B layers |
| B4 | bank M = 3, unconstrained gates | todo |
| B5 | bank M = 3, window-relative bands, regimes, surprise `S_long` | 16 layers trained; 9 more type-B layers queued |

- [x] Layer-local trainer reports `recovered` (vs plain drop) and **`r_eq` (vs equal-byte drop)** per layer and per KV head; it reuses saved params (resumable, re-scoring)
- [x] B5, B3w, B1, B1m, zero readout on all 17 type-B layers, with type-A controls → `docs/RESULTS_phase2.md`. **H1(a) fails at W = 512** (B5 r_eq median −0.02; 1/17 layers ≥ 0.25), but 32% of type-B KV heads reach ≥ 0.25. **H2 weak** (B5 > B3w on 14/17, mean +0.02). Early-layer gate failure on layers 1–2
- [x] ~~H1(a) re-run at W = 2048, 8K docs~~ **cancelled**: N/W = 4 makes evicted mass sit at the window edge, which favors window extension by construction

### H1(a) corrected run plan (2026-11-23; supersedes the W = 512 / 4K-doc verdict)

The W = 512 / 4K-doc result (median r_eq ≈ 0) has five confounds, and none of it is used for the kill decision:
1. **N/W = 8**, vs ≈ 32 in deployment (W ≈ 4K at N ≈ 128K).
2. **The bands don't separate.** About 3.5K tokens are evicted, but `S_long` starts at 8W = 4096, so **H2 is untested**.
3. **Smoke-test training budget** (150 steps, 12 docs); equal-byte drop needs no training.
4. **One byte cost for every variant**, where each should be scored at its own.
5. **Layer-local MSE favors mass near the window.** End to end, B1m kept NIAH at 100% where equal-byte drop did not.

Corrected protocol:
- **Data:** PG-19 books (`data/pg19`, `emozilla/pg19`), with disjoint train shard / validation books 0–49 / test books 50–99.
- **Regime:** N = 16K at W = 512 (N/W = 32); later 32K, and W = 1024 at N/W ≥ 16–32. W = 2048 is a secondary point only.
- **Training to a plateau:** 600 steps on 20 books, with validation-loss learning curves stored per run. More books or steps if a curve hasn't plateaued.
- **Own-cost scoring:** r at each variant's own byte cost, fp32 and bf16 (`r_own_fp32 / r_own_bf16`). Drop is evaluated at +64 / 128 / 192 / 256 / 385 tokens: B3 = 129 / 65, B5_M2 = 257 / 129, B5 = 385 / 193, B1m = 130 / 65.
- **Variants:** B5, B3w, B3, B5_M2, B1m, B1.
- **Layers:** 12 and 26 first (queued now, `--tag lc16k`), then 25, 24, 14, 8. The full layer sweep and the 32K run go on the M4 Pro.
- **Then end-to-end at N/W ≥ 32:** multi-key NIAH, variable tracking, aggregation, and ΔNLL restricted to positions far from the window, with adapters on the allocated layers / KV heads. Layer-local MSE is a diagnostic only.

**Pre-registered kill rule for H1(a)**, fixed now before the long-context results: H1(a) is dead if, at N/W ≥ 32 with training plateaued, **every** bank variant (B3, B5_M2, B5; fp32 and bf16), at its own byte cost, fails to beat equal-byte drop on the end-to-end task metrics above, at **both** layer and KV-head granularity. "Beat" means a gain larger than the across-seed noise on the task average.

**H2 decision rule:** decided only at N ≥ 16–32·W, where the bands separate, by B5 vs B3w (same bytes) and B5 vs B5_M2 / B3 at their own costs.

- [ ] Layers 1–2 gate fix: until then they default to drop / exact in any allocation
- [x] Init choice: **base = mean wins on 4/4 layers** (12, 25, 1, 9) at equal training → the default (`BankConfig.base = "mean"`); base = window (exactly drop at init) stays an option
- [ ] **H1(b) headline:** knapsack allocation (idea.md §4.3) with and without FOLD, budget sweep, end-to-end NLL + NIAH vs total KV bytes
- [ ] H2 (B5 vs B3w vs B4), H4 (GDN-2 vs GDN: read as "does the channel-wise write help", since the guard makes erase ~scalar), H5 (LSE vs q-only gate), ablations

Results so far (layer-local, val docs, B5 vs plain drop): layer 7 +0.61 · 27 +0.77 · 5 +0.58 · 4 +0.36 · **0 −0.16** · **1 −0.02** (λ̂ miscalibrated, MAE 0.117). The mean token B1 gives +0.33 / +0.39 / +0.31 / +0.07 / 0.00 on the same layers. Zero readout (`W_o′ = 0`, no base) is worse than drop on 3 of 4 layers. The equal-byte numbers are pending.

End-to-end bottom-k sweep (superseded by the three-mode design, kept for reference: `results/phase2/h1_sweep_gt.json`): equal-byte drop halves plain drop's ΔNLL at every k. B1m keeps NIAH at 100% up to k = 14 where equal-byte drop falls to 88–94%.

## Phase 2b: Follow-up after the small-regime kill (pre-registered 2026-11-24, before any follow-up result)

Context: the H1(a) gate is **KILL** at W = 256 / N/W = 32 / Qwen3-0.6B / six type-B layers / layer-local adapters / n = 20 (`results/gate_decision.json`, confirmed by the user). The user chose three follow-ups. **Every Phase 0 rule carries over unless changed below:**
- splits: PG-19 train shard / validation books 0–49 / test books 50–99, and fixed-seed synthetic tasks;
- deciding tasks by the ceiling/floor rule, recomputed per regime from that regime's own full and plain-drop JSONs;
- the own-cost equal-byte comparator;
- the paired document-level bootstrap, requiring the primary metric's lower 95% bound > 0;
- non-inferiority on the other metric (δ = 0.05 EM / 0.01 nats);
- **exactly one val-selected deciding configuration per test**, with the others secondary.
Every F result goes into the paper, pass or fail. The small-regime kill is reported in full and never dropped.

### F1: joint calibration (Stage 1b), M1 Pro, now
- **Regime:** the gate's: Qwen3-0.6B, 8K PG-19, W = 256, the six gate layers (12, 26, 25, 24, 14, 8).
- **Training:**
  - Start from the lc8k layer-local adapters. With all six layers folded together, fine-tune **only the fold adapters** (base frozen) on KL(full-model logits ‖ folded-model logits), plus the layer-local loss as an optional regulariser, on PG-19 **train** books.
  - Gradient checkpointing and bf16 autocast as needed; report the memory footprint.
  - If 0.6B forward + backward at 8K does not fit, say so **before** reducing anything.
- **Variants:** **B3 bf16 = deciding** (fixed in advance); B5 bf16 = secondary (H2).
- **Test:** the gate procedure on test data (CPU, n = 20, the same full / drop JSONs), comparing the jointly calibrated B3 bf16 against drop_x65.
- **Convergence check (validation only):** validation KL is logged every 25 steps. If it still improves by more than 1% from step 175 to 199, the deciding test eval is NOT run; any training extension is decided on validation alone first. The 175 → 199 change is recorded in `results/decision_F1.json`.
- **Recipe selection for F3 (validation only):** F3 uses joint calibration **iff** F1's B3 bf16 *validation* key-token NLL (PG-19 validation books) improves over the layer-local B3 bf16 adapters.

- **Seed replicates (robustness; added 2026-11-25, after F1 / F2, before any replicate number; not re-deciding):** seeds 1 and 2 of the whole F1 pipeline: layer-local B3 with the lc8k recipe (`--seed S`), then joint B3 bf16 with the F1 recipe (`--init_seed S --seed S`, tag `lc8k_joint_sS`). Each seed gets the same CPU test eval vs drop+65 (n = 20). Reported: per-seed key-NLL gain with its bootstrap CI, and the 3-seed mean ± spread. F1's decision stays as recorded. The plateau rule is recorded per seed. Outputs: `results/eval/f1_seedrep_s{1,2}.json`.

### F2: window + bank as one mode, M1 Pro, after F1
- At a fixed extra budget E per KV head (bf16 token-equivalents), compare drop+E against fold with window W′ = 256 + E − 65 plus a B3 bf16 bank (65).
- Adapters are **retrained at W′** (layer-local, plus joint if F1 selects it), since a bank trained at W = 256 sees a different eviction stream.
- **Deciding: E = 385 only**; E = 129 is secondary. This decides whether splitting a fixed budget between window and bank beats spending it all on the window. It is secondary to F3 for the overall verdict.
- **Implementation (fixed 2026-11-24, before any F2 number):**
  - The six gate layers.
  - Adapters, both from the same recipes as F1, at W′ = 576 (E = 385), then W′ = 320 (E = 129):
    - layer-local Stage 1 with the lc8k recipe (16 train books, 300 steps), tag `f2w<W′>`;
    - joint calibration with the F1 recipe (200 steps, validation every 25, the 175 → 199 plateau rule), tag `f2w<W′>_joint`.
  - Test eval: the gate procedure on CPU, n = 20: fold at `--W <W′> --extra 0 --bank_bytes 2` vs the existing `gate_drop_x<E>`.
  - **Key and far-repeat tokens are defined at W = 256 for both arms** (`eval_suite.py --key_W 256`), i.e. the gate's token sets. Defining them at W′ would score the two arms on different tokens.
  - Output `results/decision_F2.json` (draft until confirmed by the user).

### F3: realistic absolute window, RTX 3070 Ti (8 GB, native Windows; bf16 weights and KV, fp32 statistics); the M4 Pro if the 3070 Ti can't fit it
- **Device plan (user, 2026-11-26):** if the user rents an RTX 5090 (decision after reviewing the M1 Pro results), F3 and then F4 run there (`docs/HANDOFF_RTX5090.md`). The F3 joint stage is probed on the 5090 with the same fit rule, with the A100 80 GB fallback for that stage only. The RTX 3070 Ti and M4 Pro hand-offs remain as fallbacks. Hardware is not part of the experimental spec.
- **Regime:** Qwen3-0.6B, W = 2048, **N = 32K (N/W = 16) primary**; N = 64K (N/W = 32) if memory allows. Bank cost: B3 bf16 = 65 (3% of W); B5 bf16 = 193 (9%).
- **Layers:** type-B layers re-selected at this regime with the Phase 1 taxonomy on **validation books only**. Fold 6 layers, the top-6 type-B by validation headroom.
- **Recipe:** training recipe from F1. Power: n = 50 per synthetic task and ≥ 40 PG-19 test documents.
- **Deciding: B3 bf16 vs drop+65.** Secondary: B5 bf16 vs drop+193 (H2 at the realistic regime), and the F2-style window + bank split if F2 passes.
- **Program decision:**
  - **F3 FAIL** with the selected recipe: the fold idea is declared dead. The paper pivots to the analysis (headroom bound, taxonomy, redundancy), with the fold reported as a negative result.
  - **F3 PASS:** the method is validated at a realistic window, and the small-regime kill is reported as "folding pays only when the bank's byte cost is small relative to the window".
- **Hand-off:** F3's taxonomy step (Phase 1 at W = 2048, N = 32K, validation books) is READY for the RTX 3070 Ti now. Its training and evaluation jobs become READY once F1's recipe decision is recorded.

**Order:** this pre-registration → F1 → F2 on the M1 Pro, with the F3 taxonomy on the RTX 3070 Ti in parallel.

### Added 2026-11-24 (user requests; pre-registered before any F2–F4 result)

**Multi-head bank memory (secondary arms only; deciding configurations above are unchanged).** Each bank state is split into H independent sub-heads, each with its own key / value channel group and gates; bytes = M·d_feat·d/H (`BankConfig.sub_heads`, variants in `phase2_layer.py`):
- **B3mh2:** half of B3's bytes (bf16 ≈ 33 tokens), compared with drop+33.
- **B3mh2w:** equal bytes to B3 (d_feat = 256, H = 2), compared with drop+65. This isolates "more heads at fixed memory".
- These are added as secondary arms to **F3** and **F4**. They never decide.

**Out-of-domain (OOD) key-token check (secondary; pre-registered 2026-11-24, after F1's PG-19 result but before ANY OOD number).** Rationale: joint adapters are distilled on PG-19 *train* books, and the deciding key-NLL is on PG-19 *test* books (same domain; drop needs no training). This tests whether the gain is more than in-domain adaptation. Not deciding; reported next to the PG-19 result.
- **F1-OOD:**
  - Corpus: WikiText-2 (Wikipedia; out of domain for book-trained adapters). Fixed set: **all 21 test + validation documents with ≥ 8192 tokens** (test first, then validation, in file order), truncated to 8192. Prompt = first 7168 tokens; score the last 1024. LongPPL key tokens are computed exactly as for PG-19 (base model, full vs window W = 256).
  - Comparison: joint B3 bf16 (`lc8k_joint`) vs drop_x65 on the six gate layers, with the paired document-level bootstrap on key-token NLL (also overall and far-token NLL). Layer-local B3 bf16 vs drop_x65 is reported as a reference.
- **F3-OOD / F4-OOD:** the same comparison for each test's deciding configuration vs its equal-byte drop, on **GovReport** (`ccdv/govreport-summarization`, test split): the first 40 documents in file order with ≥ N tokens. If fewer than 20 qualify, fall back to **arXiv** (`ccdv/arxiv-summarization`, test split), first 40 with ≥ N tokens.

**F3 joint-calibration stage (user decision 2026-11-24, before any F3 adapter is trained).** F1's recipe selection chose **joint** calibration (val key-NLL, layer-local 1.771 → joint 1.424; `results/decision_F1.json`). F3's joint stage runs **at the evaluation regime itself, N = 32K, W = 2048: no length reduction**:
1. **Probe on the M4 Pro:** run `scripts/phase2_joint.py --max_steps_probe 3 --probe_out results/f3_joint_feasibility.json` with the full F3 spec (the six F3.1 layers, B3, bf16 weights, initialized from the F3 layer-local adapters), with `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.9`. It **fits with margin** iff the 3 steps complete without OOM and peak ≤ 0.85 × (0.9 × `torch.mps.recommended_max_memory()`). Record this in `results/f3_joint_feasibility.json` before any F3 eval.
2. If it fits, F3's joint stage runs on the M4 Pro. Otherwise it runs on **one rented CUDA GPU** at 32K with the same spec, budget ≈ $10–25, following `docs/RENT_GPU_F3.md`. Everything else (taxonomy, layer-local Stage 1, evals) stays on the local machines.
   - **Rented device order (user decision 2026-11-24):** one **RTX 5090 (32 GB)** first: kernel sanity check, then the same 3-step probe and fit rule. If the probe doesn't fit, or any kernel fails on sm_120, one **A100 80 GB** with the identical spec. Hardware is not part of the experimental spec; the device is recorded in the probe JSON.
3. Same as F1: 200 steps, validation curve every 25 steps, and the 175 → 199 plateau rule (> 1% improvement means no deciding test eval until an extension is decided on validation).
4. **One joint secondary arm, B5_M2 bf16 joint (pre-registered 2026-11-24, before any F3 result).** Comparing a layer-local multi-state bank with the joint B3 would confound the recipe with the number of states, so B5_M2 also gets the joint recipe at F3:
   - **Spec:** identical to the B3 joint stage (same layers, N, W, steps, plateau rule), initialized from F3's layer-local B5_M2 adapters (tag `f3`). Output tag `f3_joint`, variant `B5_M2`.
   - **Comparison:** joint B5_M2 bf16 vs its own equal-byte drop+129 (same statistics, secondary). Reported **per byte** next to joint B3 vs drop+65; same recipe, so the per-byte comparison is clean.
   - **Scheduling condition:** it starts only **after** the deciding joint B3 run has finished **and** F3's deciding eval (joint B3 vs drop+65) exists. It runs on the M4 Pro if the F3 joint probe fit there. If the joint stage went to the rented GPU, it runs only if its estimated extra cost is **≤ $10**: the B3 run's measured s/step × 1.1 (B5_M2's larger bank) × 200 steps, plus probe and setup time, at the box's hourly rate. Otherwise it is not run and is reported as "not run (budget)".
   - Not deciding; the F3 program rule is unchanged.
   - **The formal H2 test stays layer-local at F3:** B5 bf16 vs B3w bf16 at equal bytes (each vs drop+193), both layer-local, labelled as such. The other secondary arms (B5, B3mh2, B3mh2w, layer-local B5_M2) are also layer-local and labelled.
5. **F2-style window + bank arm at F3 (pre-registered 2026-11-25, after F2's pass and before any F3 result; amtr-9b's default, the user may override).**
   - **Budget E = 385 absolute at W = 2048 (~19% of W):** fold = window W′ = 2048 + 385 − 65 = **2368** + B3 bf16 bank (65), vs drop = window 2048 + 385. The relative split (E ≈ 3080) would be a different, memory-heavy regime; E = 385 asks the deployment question: is a small window extension plus a bank better than the same bytes spent on window alone?
   - **Recipe: joint.** Layer-local Stage 1 at W′ = 2368, N = 32K (tag `f3w2368`), then the joint stage at 32K (tag `f3w2368_joint`) with the same spec and plateau rule as item 1–3. F1 and F2 showed that layer-local arms are uninformative.
   - **Key and far-repeat tokens are defined at W = 2048 for both arms** (`--key_W 2048`).
   - **Priority: last in F3,** after the deciding B3 eval and the joint B5_M2 secondary. It runs on the M4 Pro if the F3 joint probe fit there. On the rented route it runs only under its own ≤ $10 cap (same estimate rule as item 4); otherwise it is reported as "not run (budget)".
   - Not deciding.

**F3-H / F4-H: KV-head-level fold (secondary arm in F3 and F4; pre-registered 2026-11-24, before any F3 / F4 result).**
- **Provenance:** a hypothesis from the small-regime *secondary* KV-head fallback runs (2026-11-24; exploratory, not deciding):
  - `results/eval/Qwen3-0.6B-Base_gate_heads_fold_B5_M2_fp32_L8192.json` (37/48 heads folded): key-NLL 1.624 vs drop+257 1.596 (all-heads fold: 1.781); multiturn 0.963 vs 0.912;
  - `..._gate_heads_fold_B5_bf16_L8192.json` (45/48): key-NLL 1.724 vs the all-heads 1.774.
  Dropping the validation-negative heads closed most of the key-NLL gap.
- **Arm:** fold only the KV heads with `r_own_kv > 0` on **validation** books (`scripts/gate_heads.py` logic); drop the rest of the selected layers' heads with the same extra window, so total bytes equal drop+extra. Compare with equal-byte drop.
- **Variants:** B3 bf16 (vs drop+65) and B5_M2 bf16 (vs drop+129). Same statistics as Phase 0.
- **Not deciding:** the F3 program rule is unchanged. The budget sweep reports KV-head granularity as a first-class result, as already planned.

### F4: extreme long context, M4 Pro (48 GB), user request
- **Model:** Qwen3-0.6B-Base with **YaRN ×4** (32K → 128K, Qwen's recommended extension; `AMTR_ROPE_YARN=4`); bf16 weights, fp32 statistics. Llama-3.2-1B (native 128K) as a second family if time allows.
- **Regime:** W = 4096 (deployment). **N = 64K (N/W = 16) and N = 128K (N/W = 32).** Bank B3 bf16 = 65 tokens = 1.6% of W.
- **Step 0a, regime validity (before any fold or drop eval; `scripts/f4_validity.py` → `f4_feasibility.json`):** the full-attention YaRN model at the target N must have **(a)** PG-19 NLL on positions > 32K no worse than on positions 16–32K by more than **+0.05 nats** (PG-19 validation books with ≥ N tokens), **and (b)** single-key NIAH EM ≥ 0.8 at that N (n = 20). If 128K fails, fall back to 64K. If both fail, F4 is reported as **"invalid regime: YaRN-extended 0.6B does not use long context"** and no fold conclusions are drawn from it.
- **Step 0, ceilings:** full-attention and plain-drop runs at each N. The deciding tasks are re-derived per N by the ceiling/floor rule. If YaRN degrades full attention below the ceilings, that is reported and the rule simply leaves fewer deciding tasks.
- **Layers:** top-6 type-B by **validation** headroom, from a Phase 1 profile on PG-19 validation books at N = 64K, W = 4096.
- **Adapters:** **layer-local**, trained at N_train = 32K (W = 4096) on PG-19 train books, with the plateau check on validation. They are evaluated at 64K and 128K, which tests length extrapolation of the position-free bank. Joint calibration at ≥ 32K is not feasible on a Mac, so F4 uses layer-local adapters regardless of F1's recipe (stated limitation). **Limitation, stated:** adapters are trained at 32K (N/W = 8) and evaluated at N/W = 16–32 (64K / 128K).
- **Deciding: B3 bf16 vs drop+65 at N = 128K** if the M4 Pro benchmark shows a 128K forward fits (feasibility recorded in `results/f4_feasibility.json` before any F4 eval), otherwise at N = 64K. n = 30 per synthetic task; PG-19 test books with ≥ N tokens (up to 40; the count is reported).
- **Secondary:** B5 bf16 vs drop+193 (H2); B3mh2 vs drop+33; B3mh2w vs drop+65; the other N.
- **B3w bf16 vs drop+193 (added 2026-11-24, before any F4 number; lowest priority, after the deciding B3 and every other F4 arm).** With B5 it forms the formal equal-byte H2 test at the regime where the long band receives the largest share of evicted tokens (N = 64–128K, W = 4096). Both are layer-local and labelled as such. No budget condition (the M4 Pro time is free).
- **Interpretation:** F4 does **not** change the program rule tied to F3 (user-chosen). Its result is reported alongside. A pass means "the fold pays at extreme context"; a fail is reported as such.

## Small-scale paper package (user directive, 2026-11-23): complete on THIS M1 Pro first

Goal: paper-ready results at small scale, including reimplemented competitor baselines, before any M4 Pro or rented-GPU use. The final scaled run must be "change the model name and run". The paper itself (`paper/`, LaTeX) is owned by session amtr-9b. This session writes only `paper/figures/`, `docs/RESULTS_*.md` and the code / results. No number enters the paper without a JSON source.

**Order:** gate (lc16k + end-to-end check) → eval harness + tasks → cheap baselines → our full method → learned baselines → second scale and second family → ablations → figures.

### 0. Gate (unchanged; first)
- [x] ~~lc16k (16K, W = 512)~~ killed: the capture reached a 36 GB footprint on 32 GB (MPS allocator caching), with 22 GB swapped
- [~] **lc8k gate run** (8K PG-19, W = 256, N/W = 32; `--tag lc8k`). Gate variants B5 / B3 / B5_M2 plus B1m / B1 on layers 12 and 26, then 25 / 24 / 14 / 8, then B3w. 300 steps, 16 books, learning curves every 50 steps. Memory fixes:
  - capture guard; RoPE-rotated q/k not stored;
  - MPS high / low watermark 0.7 / 0.5 (OOM instead of swap);
  - **exact KV-head-group gradient accumulation** (`--head_groups 2`; tested equal to joint gradients). Single-segment checkpointing did not lower the backward peak;
  - ~6 s/step at 8K on the M1 Pro.
- [~] End-to-end gate check (pre-registered kill rule). The harness is built (`scripts/eval_suite.py`, `amtr/tasks.py`, `amtr/policies.py`). CPU baselines are running: full attention, and drop at own-cost extras 0 / 65 / 129 / 193 / 257 / 385 on the six gate layers (`results/eval/Qwen3-0.6B-Base_gate_*.json`). Fold runs follow once the lc8k banks exist
  - Task calibration fix: answers are now primed, and only value tokens are scored. The base model writes "**4031959" (markdown bold) and adds punctuation, which made teacher-forced EM measure formatting instead of recall. Full-attention EM at 4K: single / multi-key NIAH 1.00, multi-value 0.92, multi-turn 1.00, VT 0.42, CWE 0.00 (CWE and VT are scored by answer log-prob)
- **Pre-registered gate tasks and decision procedure** (fixed 2026-11-24, before any lc8k fold result exists):
  - **Ceilings and floors:** every task reports the full-attention ceiling (`results/eval/Qwen3-0.6B-Base_gate_full_L8192.json`) and the plain-drop floor (`..._gate_drop_x0_L8192.json`), so per-task headroom is visible.
  - **Deciding tasks:** only tasks where full-attention EM ≥ 0.8 **and** plain drop is below full by more than the noise threshold below. Candidates: single, multi-key and multi-value NIAH, and multi-turn. PG-19 **LongPPL key-token NLL** always decides; the distance-based far-token NLL is appendix only. VT and CWE (full EM 0.42 / 0.00 at 4K) are **secondary**: reported by answer log-prob, never deciding.
  - **Per-variant comparison:** each bank variant (B3, B5_M2, B5; fp32 and bf16 cost) vs drop with exactly its own extra tokens (`--extra` = own cost), on the same examples.
  - **"Beats" (with a non-inferiority margin):**
    - A primary metric must show a gain: the paired bootstrap lower 95% bound of (fold − equal-byte drop) > 0. Use 10k resamples, n = 20 examples per task, identical across methods. **The resampling unit is the example / document**, never individual tokens: key tokens cluster within documents, so token-level resampling would understate the interval.
    - The other metric must be **non-inferior**: its point estimate of (fold − equal-byte drop) ≥ −δ, with δ = 0.05 EM on the deciding-task average, or δ = 0.01 nats on key-token NLL (sign oriented so that higher is better).
    - Report the 95% interval for both metrics.
    - With ≥ 3 seeds, the across-seed spread replaces the bootstrap as the noise estimate.
    - **Power caveat:** with n = 20 binary EM near the ceiling, a null EM difference is **inconclusive, not "equal"**. Key-token NLL, with many tokens per document across 20 documents, carries most of the statistical power.
  - **No selection on deciding data:**
    - Every selection (which KV heads to fold in the fallback, i.e. r_own > 0; any threshold; the variant reported as "ours") uses only **validation** data: layer-local metrics on PG-19 validation books 0–49 (`pg19_books("validation")`), never the gate examples.
    - The gate is evaluated on held-out data: PG-19 **test** books 50–99 (`pg19_books("test")`) for LongPPL key-token NLL, and the synthetic tasks with fixed seeds (indices 0–19, WikiText filler), on which nothing is tuned.
    - Adapters are trained on the PG-19 train shard only.
    - `gate_decision.json` records the split for every number it cites.
  - **Granularity:** decided at layer granularity on the six gate layers first.
  - **KV-head fallback: one decisive test (option a, against multiple comparisons; fixed 2026-11-24 before any head-level test number existed).** Exactly one (variant, precision, head mask) decides: the one with the highest median layer-level `r_own` over the six gate layers on PG-19 validation books, with its head mask `r_own_kv > 0` on the same validation books. Recorded in `results/eval/fallback_selection.json`: **B3, bf16 bank** (median val r_own 0.518). The other five combinations are run and reported as secondary but do not decide. If that fails, also at KV-head granularity (fold only KV heads with layer-local `r_own` > 0, drop the rest at equal total bytes) before declaring a kill.
- [ ] **Gate decision file:** `results/gate_decision.json` with `{"decision": "pass" | "pass_kv_head_only" | "kill", "evidence": [JSON paths], "date"}`, written by this session and confirmed by amtr-9b. The RTX 3070 Ti manifest keys its GATE-BLOCKED jobs off it
- [ ] **If the kill rule fires: stop and report to the user before building the rest**

### 1. Models and regime
- [ ] Qwen3-0.6B-Base (main) · Qwen3-1.7B-Base (second scale, fp32 ≈ 7 GB) · second family: Llama-3.2-1B (unsloth mirror, llama3.2 licence, ungated; verify the weights are complete), fallback SmolLM2-1.7B (Apache-2.0)
- [ ] Contexts: N/W = 32. Main: 16K at W = 512 (and 32K for 0.6B where feasible). If compute forces it, the broad sweep uses 8K at W = 256 (same N/W) with 16K as confirmation; the choice is recorded in every JSON config

### 2. Unified eval harness (`scripts/eval_suite.py`; config-driven, device-agnostic, one JSON per run with full config)
- [ ] RULER-style synthetic suite, teacher-forced: single / multi-key / multi-value NIAH, variable tracking, common- and frequent-word extraction
- [ ] PG-19 perplexity: overall, and restricted to tokens far from the window
- [ ] Synthetic multi-turn shared context (SCBench-like): several queries over one long context in later turns, testing irreversibility and the per-turn re-allocation options O1 / O2
- [ ] KV-byte budget grid shared by every method (5–6 budgets, ~3–50% of full KV). Accuracy vs bytes
- [ ] ≥ 3 seeds for anything trained, with across-seed noise reported (the kill rule uses it)

### 3. Competitors: "our reimplementation", pure PyTorch, MPS-friendly, equal-byte budgets (docstrings cite the implemented sections and list simplifications)
- [x] a. StreamingLLM (sinks + window) = `--method drop`
- [x] b. SnapKV (prompt-time observation-window selection): `amtr/competitors.py`, `--method snapkv`
- [x] c. CAKE-style layer budget allocation on top of SnapKV: `--method cake`
- [ ] d. DuoAttention (per-head gates optimised on synthetic passkey data, frozen model, binarised by sparsity quantile)
- [x] e. RazorAttention (retrieval heads full; others sinks + window + compensation token): `--method razor`
- [x] f. LightTransfer-Test (lazy-layer ratio at prefill → streaming): `--method lighttransfer`
- [ ] g. Flux Attention (prompt-conditioned layer router, pooled prefix/suffix features, Gumbel-softmax + sparsity penalty; cheap layers drop)
- [ ] h. AHN-style (one GDN state per KV head folding out-of-window KV in every layer, self-distilled)
- [ ] i. Turnout-style at prompt time (one GDN state per head; switched layers chosen once at end of prefill by its per-layer-hybrid distillation-loss ranking; **RL router not reimplemented**, stated as a simplification; our own code and wording)
- [x] j. MomentKV (B1m)

**Competitor fairness and tuning rule (amtr-9b / user, 2026-11-25; pre-registered before any competitor number).**
- **Budgets:** every method is evaluated at the grid's budget fractions of each example's own full prompt KV (`--frac`):
  - SnapKV / CAKE: per-head budget = frac × P;
  - RazorAttention: the window of unprotected heads is set so that the total meets frac;
  - LightTransfer: W = 256 (the regime's window) and the smallest lazy-layer count that meets frac.
  - Every JSON records the measured fraction, and the Pareto plots use measured fractions.
  - A configuration that cannot meet a budget (RazorAttention when its protected heads alone exceed it) is **infeasible** there. It is skipped in tuning and reported as N/A at that grid point, never squeezed.
- **Tuning:** every method with free hyperparameters gets a comparable budget on PG-19 **validation** books at **one** budget, the 15% grid point.
  - Selection is by validation key-NLL; configurations within 0.005 nats of the best count as tied, and ties are broken by the mean EM of the deciding tasks on validation seeds (examples 1000–1019, disjoint from the test seeds), then by grid order (`scripts/tune_competitors.py`).
  - The chosen configuration is then **fixed for the whole test sweep**.
  - Grids:
    - CAKE: τ1 ∈ {0.2, 1, 2} × τ2 ∈ {0.4, 1.5, 3} (9 configurations, within the paper's ranges);
    - SnapKV: observation window {16, 32, 64} × pooling kernel {5, 7} (6);
    - RazorAttention: protected query-head fraction {10, 15, 20}%, i.e. induction {9, 14, 19}% + 1% echo (3);
    - LightTransfer: w_last ∈ {32, 64} (2); the lazy ratio is set by the budget.
  - **Ours:** the knapsack has **no free hyperparameters** beyond those already pre-registered in §4 (grid, sampler, r_l re-estimation). Nothing is tuned on its test sweep.
  - Every tried configuration and its validation score are recorded in `results/tuning/<method>.json`.
- **RazorAttention (budget-adapted), our extension, reported in its own clearly labelled row (amtr-9b, 2026-11-25, before any competitor number).** RazorAttention as published stays N/A where infeasible. The adapted variant is reported **only at grid points where every published configuration is infeasible**:
  - **Protected set:** the published protection set at the tuned protected fraction (paper default 15% if tuning found every configuration infeasible), as whole GQA groups, ranked by the group's maximum query-head induction score; echo-only groups follow, by echo score.
  - **Fitting:** keep the longest prefix of that ranking such that every unprotected head still keeps at least the regime's window (n_sink + 256 + compensation token). Spend any leftover budget on a wider window for the unprotected heads.
  - The window floor avoids a degenerate near-zero window that "largest protected fraction" alone would produce.
  - Everything else is as published. No tuning: it has no free hyperparameter.
- **Learned competitors not yet implemented** (d. DuoAttention gate training, g. Flux router, h. AHN-style, i. Turnout-style): same budget rule and the same tuning rule (the comparable grid is fixed in PLAN before their first number). They come after the knapsack validation check.

### 4. Ours
- [ ] Full method: three-mode knapsack (exact / bank-fold / drop) at layer and KV-head granularity; static allocation (main); per-conversation re-scoring (variant)
- **Knapsack adapters: allocation-agnostic joint calibration (idea.md §5 Stage 1b; user / amtr-9b decision 2026-11-25; pre-registered before any knapsack number).**
  - **Regime:** Qwen3-0.6B, 8K PG-19, W = 256, B3 bf16 bank (65), n_sink = 4.
  - **Budget grid:** total retained prompt KV of {5, 10, 15, 25, 35, 50}% of full (bf16 token-equivalents, `Allocation.kv_tokens`).
  - **Candidates for FOLD:** every layer typed B or B* by the Phase 1 taxonomy at L = 8192, W = 256 on PG-19 **validation** books (`phase1.py --L 8192 --Ws 256 --source pg19 --split validation --n_docs 8 --stages profile`, then `phase1_taxonomy.py`). Non-candidates may be EXACT or DROP only.
  - **Scores:** per-layer headroom h (mean, same profile). Knapsack per idea.md §4.3: options EXACT (cost P, loss 0), FOLD (cost n_s + W + 65, loss h·(1 − r_l)), DROP (cost n_s + W, loss h). r_l = the layer's validation r_own from layer-local Stage 1, clipped to [0, 1]. Solved greedily by loss reduction per token at each budget.
  - **Stage 1:** layer-local B3 adapters (lc8k recipe) for every candidate without one.
  - **Mask sampler (c):** each step, draw a budget b uniformly from the grid; perturb the scores multiplicatively, h·exp(0.5 ε), ε ~ N(0, 1) per layer; solve the knapsack at b; train on the resulting EXACT / FOLD / DROP assignment. So the fold-set sizes and the DROP / EXACT proportions follow the grid's knapsack solutions, plus nearby sets. Otherwise as F1: KL to the full model on PG-19 train books, only fold adapters updated, plateau rule on validation KL. The step count is fixed by the plateau rule (200 steps, extended in blocks of 100 while validation KL improves by > 1%).
  - **Validation check (c) vs (a), decided on VAL books before any test eval of the sweep:**
    - Budgets: (i) the F1 point (the six gate layers FOLD, all others EXACT; (a) = the existing `lc8k_joint` adapters); (ii) the 15% grid budget ((a) = joint calibration on exactly that budget's unperturbed knapsack set, F1 recipe).
    - **(c) is ADOPTED iff its validation key-NLL is within 0.03 nats of (a) at both budgets.** Otherwise the main budget points use (a), per-budget, and (c) is reported as a negative ablation.
    - **Amendment (2026-11-25, 19:00 IST; made before any val-check number existed; prompted by the note that the sampler's allocations lie far from the F1 point; amtr-07 / this session):**
      - The check asks whether one set of allocation-agnostic adapters matches per-budget adapters where the sweep actually uses them. The F1 point (6 FOLD / 22 EXACT) is never produced by the knapsack grid (minimum FOLD = 14), so it tests out-of-distribution generalization, not the sweep.
      - **Deciding points are now the 15% and 35% grid points.** At each, (a) = joint calibration (F1 recipe) on that point's unperturbed knapsack set (`lc8k_a15`, `lc8k_a35`).
      - **(c) is ADOPTED iff its validation key-NLL is within 0.03 nats of (a) at both deciding points.** Otherwise, as before, (a) per budget, with (c) as a negative ablation.
      - The F1 point becomes a **secondary, reported generalization check** ((a) = `lc8k_joint`). It does not decide.
  - **Re-estimating r_l for the test sweep (amtr-9b, 2026-11-25, before any knapsack number).** F1 showed that layer-local recovery does not predict end-to-end value, so the layer-local r_l is used **only by the mask sampler**. After the adopted adapters are trained, r_l is re-estimated **once on VAL books**, with those adapters inside the folded model:
    - all candidate layers FOLD, the non-candidates as in the unperturbed 15% knapsack solution;
    - per candidate layer l, r_l = 1 − E‖o_fold − o_full‖² / E‖o_drop+65 − o_full‖², from layer l's attention output in that forward (equal-byte drop: window W + 65), clipped to [0, 1].

    The knapsack is re-solved with this r_l for the test sweep. One pass only; no iteration and nothing on test. Both allocations' val key-NLL are reported (layer-local r_l vs re-estimated r_l); the test sweep uses the re-estimated one.
  - **Test sweep:** with the adopted adapters and the re-estimated r_l, one configuration per budget, vs the two-mode allocator (same knapsack without FOLD, h only) and the competitors at equal bytes.
  - **Val-check outcome and amendment (2026-11-26, 14:30 IST; user decision asked directly in this session, amtr-07 concurring; made before any test number of ours):**
    - **Outcome (mechanical; `results/eval/knapsack_valcheck.json`): (c) is NOT adopted.** Val key-NLL, (c) minus (a):
      - **+0.313 at 15%** (3.112 vs 2.800);
      - **+0.108 at 35%** (1.807 vs 1.699);
      - +0.229 at the secondary F1 point (1.653 vs 1.424).

      All runs plateaued at 200 steps. (c) is reported as a **negative ablation**: one set of allocation-agnostic adapters does not generalize across allocations at this scale. The main method uses **(a), per budget**.
    - **Test configuration under (a):** each budget uses the layer-local-r knapsack allocation its adapters were trained on (`knapsack_modes_lc8k_llr_f<pct>.json`, `--params_tag lc8k_a<pct>`). The r_l re-estimation was conditional on adopting (c). Re-solving with re-estimated r_l would change each fold set away from what its adapters were calibrated on (the mismatch that sank (c)), so it is not applied. It may be reported as a VAL-only diagnostic.
    - **Remaining budgets fixed now, with no discretionary choices left:**
      - For 5 / 10 / 25 / 50%, the allocation is the layer-local-r knapsack solution already in the grid mode files.
      - The recipe is joint calibration, F1 recipe, 200 steps plus the mechanical plateau rule (tags `lc8k_a5`, `lc8k_a10`, `lc8k_a25`, `lc8k_a50`), on the Mac after F1 seed 2, or on the rented 5090.
      - The eval spec is the fixed sweep spec above, with `--extra 0` and `--bank_bytes 2`.
      - So seeing the 15 / 35% competitor numbers cannot influence them.
    - **Partial unblinding:**
      - Our test evals at 15% and 35% run now (`sweep_ours_f15`, `sweep_ours_f35`) and are committed as soon as they finish.
      - **Only then** are the competitor / baseline JSONs at 15% and 35% unblinded.
      - The other budgets stay blind until ours finish.
  - **Sweep eval spec, fixed for ALL methods including ours (2026-11-25, 21:45 IST, before any sweep number):**
    - Qwen3-0.6B-Base, fp32 weights, CPU (`AMTR_DEVICE=cpu`), N = L = 8192, base window W = 256, n_sink = 4, key and far-repeat tokens at `--key_W 256`.
    - Budget grid frac ∈ {0.05, 0.10, 0.15, 0.25, 0.35, 0.50}.
    - Tasks: `niah_single, niah_multikey, niah_multivalue, vartrack, cwe, multiturn, pg19`, with n = 20 per task.
      - Synthetic examples are the test seeds 0–19 (`--seed 0`).
      - PG-19 uses test books 50–99, the first 20 with ≥ 8192 tokens.
      - Every method runs on byte-identical examples.
    - Methods and flags:
      - **ours (three-mode):** `--method fold --variant B3 --heads knapsack_modes_lc8k_rl<adopted>_f<pct>.json --params_tag <adopted> --bank_bytes 2 --extra 0`;
      - **two-mode knapsack (h only):** `--method drop --heads knapsack_modes_lc8k_twomode_f<pct>.json --extra 0`;
      - StreamingLLM / SnapKV / CAKE / LightTransfer: `--frac <f>` with their tuned settings;
      - RazorAttention: published (`razor_frac` 0.10, tuned) where feasible, else RazorAttention (budget-adapted).
    - Run names `sweep_<method>_f<pct>`.
    - The knapsack allocations are static (designed at the PG-19 prompt length P = 7168), so their measured fraction varies with each task's P. Every JSON records it, and the Pareto plots use measured fractions.
  - **Competitor / baseline test evals before the val check (user decision 2026-11-25, 21:50 IST, asked directly in this session; conditions from amtr-07):**
    - StreamingLLM, two-mode knapsack, SnapKV, CAKE, RazorAttention and LightTransfer may run their test sweep before the knapsack val check. Their configurations are frozen, the val check and the r_l re-estimation are mechanical on VAL, and nothing of ours is selected using them.
    - **All test evals of our three-mode method stay after the val check and the r_l re-estimation.**
    - **Auditable blinding:**
      - Each competitor / baseline test JSON is committed as soon as it finishes (message prefix `sweep-blind:`), so the timestamps prove it existed before our sweep.
      - The runner logs only completion and wall time.
      - No summaries, plots or printed metrics until our three-mode sweep is complete.
    - One CPU eval at a time, each with the last-resort watchdog. A crash or infeasibility gives an N/A JSON per the §3 rule; nothing is re-tuned.
  - **Later (not now):** a richer mode family with window-size options per layer (F2 shows window + bank helps), as a future ablation.
- [ ] Ablations: B3 / B3w / B5_M2 / B5 · bands vs free gates · surprise-gated vs uniform writes · mean vs window base · LSE vs query-only gate · M ∈ {1, 2, 3, 4}

### 5. Figures and tables (from JSON only; `scripts/figures/` → `paper/figures/*.pdf`)
- [ ] Main Pareto (accuracy vs KV bytes, all methods) · per-task table at 2–3 budgets · ablation tables
- [ ] Analysis: A/B/C taxonomy maps (layer / head), headroom-vs-concentration scatter, router usage per state, learning curves, three-mode allocation maps

### 5b. CUDA GPU hand-off (user directive; the machine is an RTX 3070 Ti on native Windows)
- [x] `docs/SETUP_CUDA.md` (Linux / WSL2 recommended, native Windows on the pure-PyTorch path; 8 GB VRAM budget table), `requirements-cuda.txt`
- [x] `docs/HANDOFF_RTX3070TI.md`: ordered jobs with commands, runtimes, outputs and done-checks; READY / GATE-BLOCKED / CODE-BLOCKED status; `rtx3070ti` branch protocol
- [x] Parity: `scripts/parity_check.py` against `results/parity/ref_cpu.json` (CPU fp32 reference; an MPS reference can be added)
- [x] Small-VRAM options: `--capture_store cpu`, `--offload_model`, `--head_groups`, `AMTR_PREFIX_STORE=cpu`; device-tagged results via `AMTR_RESULTS_DIR`
- [ ] Append job sections as code lands (knapsack allocator, competitor policies)

### 6. Process
- Commit on `main` at checkpoints; session amtr-9b pushes (user-authorised path). Send amtr-9b result summaries (key numbers + JSON paths) as they land.
- One MPS job at a time; CPU-side jobs only with the PID watchdog.

## Exploration after the 15% validation loss (2026-11-26). VALIDATION only; the v1 pre-registration, test spec and blinding are untouched
**Why.** At ~15% KV, VAL key-NLL on the same pg19_val 20 books: ours (a)@15 = 2.800 vs tuned CAKE 2.248, Razor 2.269, SnapKV 2.412. Diagnosis: v1's compressed layers keep only a 260-token recency window exactly. At 15% the knapsack spends ~76% of the bytes on three EXACT layers (11, 16, 24), while the selectors keep ~1,230 important tokens in every head.
**Running / queued (exploratory):**
- Step 0: residual headroom after CAKE / SnapKV selection at 15% / 35%; the pre-stated reading is in the JSON. Decides whether "selection + bank" can work.
- Step 1: selector + training-free compensation at equal bytes, on CAKE and SnapKV at 15% then 35%. Variants: ResKV; mean token (E1); diagonal key-variance mass (E2); full key-covariance mass (E3); MomentKV.
- D: query-shift benchmark. Per-turn EM on multiturn; mtq (4 facts, one per quarter, compression after Q1); mtq_agnostic (no question visible). All methods, incl. KVzip.
- Step 2 (code prepared; GPU only if the v1 test confirms the loss AND the user OKs the GPU switch): selector + jointly calibrated bank on the evicted tokens vs the selector alone at equal bytes. Includes the diagnostic cos(ô_E, o_E) for the LSE-gated bank vs a post-softmax linear state, answering arXiv 2611.07605.

**Approved (user, confirmed directly in this session on 2026-11-26; specs fixed here before any of their numbers). VALIDATION only, exploratory. GPU arms run only after the v1 decision AND the user's separate OK for the GPU switch:**
- **G1, does joint calibration generalize?** CAKE at 15%, equal bytes, one training-free compensator: ResKV centroid slots (`amtr/competitors.py` `ResKV`). Three arms:
  - (a) training-free, as published;
  - (b) layer-local learned: per (layer, KV head) a learnable additive bias on the compensation logits plus a d×d linear map on the compensation values (init identity), trained on layer-local output MSE;
  - (c) the same parameters trained JOINTLY (F1 recipe: KL to full logits with all layers compressed, 200 steps + plateau rule).

  Metric: val key-NLL + val EM. The question is whether (c) >> (b) ≈ (a), as with our bank.
- **G2, cross-layer transfer (the user's idea).** F1 setup at equal bytes, two donors only: layers 8 and 14 fold; their nearest EXACT recipients are 9 and 15. For each donor, its top-m evicted tokens by donor attention mass on the selector's observation queries (m = 64 per KV head):
  - (i) keep-in-place: those m tokens stay exact in the donor layer (plus the donor's bank);
  - (ii) transfer: the donor folds fully; the m tokens' donor (k, v) go through a learned per-head linear map (k and v separately) and are appended as m extra slots to the recipient's attention (one shared softmax with the recipient's own keys).

  The maps are trained jointly (F1 recipe); the bank is trained as usual. Metric: val key-NLL. amtr-07's prior: (i) ≥ (ii). Either outcome is reported.
- **G3, query-visibility diagnostic (CPU), a matched pair (instantiation revised on amtr-07's objection, before any G3 number).** SnapKV (tuned: obs 32, kernel 7) on PG-19 val key-NLL at 15%:
  - Both arms protect the sinks + the last 512 prompt tokens (budget-neutral) and select the rest from the same candidates [0, P − 512) by causal pooled votes.
  - Arm (i): votes from the last 32 prompt queries.
  - Arm (ii): votes from the 32 queries ending 512 tokens before the end of the prompt.
  - Plain tuned SnapKV (val 2.412) is the reference row.
  - Reading: (i) − (ii) = the effect of query visibility at fixed recency protection (`SnapKVVoteSource`, `--method snapkv_g3i / snapkv_g3ii`).
- **Priority:**
  - CPU: Step 0 → Step 1 → D → G3.
  - GPU (after the v1 decision and the user's separate OK): Step 2 → G1 (c) → G2. G1 (b) and the G2 map training run whenever the GPU is free under the same OK.

**v1 test result and GPU switch (user decision 2026-11-26, 18:00 IST, asked directly in this session).**
- Our v1 test at 15% (`sweep_ours_f15`, committed before unblinding) loses to the best tuned competitor:
  - key-NLL: ours 3.196 vs RazorAttention 2.613 (gain −0.58, 95% CI −0.95 to −0.26); statistically tied with CAKE 3.102, SnapKV 3.242 and StreamingLLM 3.165;
  - **EM 0.00 on every retrieval task** (single / multi-key / multi-value NIAH, VT, multi-turn) vs 0.8–1.0 single-NIAH for CAKE / SnapKV / Razor;
  - at 35% (`sweep_ours_f35`), EM is still ≈ 0.
- Reading: layer-level FOLD / DROP across most layers destroys token retrieval at low budgets. The bank still beats the same allocation without it (two-mode, key-NLL +1.31).
- Summary: `results/eval/unblinded_15_35_summary.json`. The competitors at 15% / 35% are unblinded per the amendment; the other budgets stay blind.
- **Decision:** v1's remaining per-budget joint runs (5 / 10 / 25 / 50%) are **paused** (resumable, specs unchanged). After F1 seed 2, the GPU runs Step 2 → G1 (c) → G2 (VALIDATION only).

**Step 2b, RazorAttention + bank (user approval confirmed directly in this session, 2026-11-26 ~20:15 IST; amtr-07 spec; pre-registered before any number). VALIDATION only, exploratory.**
- Rationale: at 15% (test), Razor dominated (key-NLL 2.61, retrieval ≈ 1.0) by keeping its retrieval heads exact, but its unprotected heads get only sinks + window + ONE mean compensation token. In F1 a jointly calibrated state beat a mean token by a wide margin.
- **Configuration (equal bytes to tuned Razor at 15%):**
  - Protected heads: exactly tuned Razor's (published rule, 10% query heads, whole GQA groups; 30 of 224 KV heads), full cache, unchanged.
  - Unprotected KV heads: sinks + window + a jointly calibrated single B3 bf16 state (65 token-equivalents) on that head's evicted tokens, **replacing** Razor's compensation token (1 token-equivalent).
  - The unprotected window shrinks by 64 tokens vs Razor's solved window: 128 → 64 at the PG-19 prompt length (P = 7168); 79–81 on the synthetic tasks.
  - **Infeasible (reported, never squeezed) if the window would fall below 64 tokens.**
- **Calibration:** F1 recipe (KL to full logits with the whole Razor + bank configuration active at 15%; banks only; 200 steps + plateau rule; fresh banks, mean base; PG-19 train books), under the prompt-compression protocol (`scripts/v2_step2_joint.py --selector razor`).
- **Val comparison vs tuned Razor at 15%:**
  - val key-NLL (pg19_val, tuning spec);
  - val EM on the deciding tasks (validation seeds);
  - per-task EM (retrieval must not regress);
  - paired bootstrap as usual.
- Secondary, only if cheap: the same at 35% (window ≈ 1,700). Also report cos(ô_E, o_E) for these banks.
- **GPU order:** Step 2 (running) → Step 2b (15%) → G1 (c) → G2.

**Step 2 result (VALIDATION, 2026-11-27).** CAKE (tuned) at 15% + a jointly calibrated B3 bank per layer on CAKE's evicted set (fresh init, F1 recipe under the prompt-compression protocol; val KL 0.0628 → 0.0555, plateaued), at equal bytes:
- val key-NLL **2.025** vs tuned CAKE 2.248: gain **+0.223** (95% CI +0.141 to +0.310), n = 18 docs with key tokens, paired bootstrap;
- vs CAKE + ResKV (2.182, the best training-free plug-in): **+0.157** (+0.058 to +0.253);
- vs CAKE + mean token (2.206): +0.181 (+0.109 to +0.261);
- multiturn val EM 0.550 vs 0.500 (CAKE) / 0.537 (ResKV).
- Sources: `results/eval/Qwen3-0.6B-Base_v2s2_cake_bank_f15_*.json`, `results/v2/step2_val_bootstrap.json`.

**User decisions (confirmed directly in this session, 2026-11-27):**
1. **Compute:** keep using the Mac for everything it can do. Rent the RTX 5090 only when strictly necessary (memory or feasibility, not speed), and only after the user decides so. The GPU queue stays on the M1: Step 2 → Step 2b @ 15% → G1 (c) → G2.
2. **Step 2b at 35%, pre-registered before any Step 2b number:** queue 2b @ 35% (same spec: tuned Razor's 15%-tuned settings with its window solved for 35%, plus the bank replacing the compensation token at equal bytes) **iff**, on validation at 15%:
   - (a) Razor + bank val key-NLL is no worse than tuned Razor by more than 0.05 nats, AND
   - (b) per-task val EM on multi-key NIAH, multi-value NIAH and multi-turn is no worse than tuned Razor by more than 0.05 each.

   Evaluated mechanically and written to `results/v2/step2b_decision.json`. If met, 35% runs after 2b @ 15% and before G1 (c).

**User decisions (confirmed directly in this session, 2026-11-27 ~10:30 IST), pre-registered before any number:**
1. **Step 2 TEST evaluation (the first v2 test).**
   - CAKE (tuned) + jointly calibrated bank (`v2s2_cake15`) at 15%, on the FIXED sweep spec: test books, n = 20 per task, all 7 tasks, key_W 256, seed 0; name `sweep_v2cakebank_f15`.
   - It is the only configuration, so no selection is involved.
   - **Deciding comparison: vs tuned CAKE** (`sweep_cake_f15`, already unblinded).
   - **Rule (as before):** pass iff (key-NLL gain lower 95% bound > 0, paired document bootstrap, AND deciding-task EM non-inferior: point ≥ −0.05) OR (EM gain lower bound > 0 AND key-NLL point ≥ −0.01). The deciding tasks come from the ceiling / floor rule on the full / plain-drop test runs.
   - Reported, not deciding: vs CAKE + ResKV and CAKE + mean token on test (run on the same spec), vs RazorAttention (`sweep_razor_f15`), and per-task EM.
   - Output `results/v2/decision_v2_test_f15.json` (draft until the user confirms).
2. **GPU order:** G1 (b) now (GPU idle) → Step 2 seed replicate (fresh banks, seed 2, same recipe; robustness) → Step 2b @ 35% iff its pre-registered rule is met → G1 (c) → G2.
3. **D extension (VALIDATION):** CAKE + bank (15%) is added to the D query-shift runs (multiturn, mtq, mtq_agnostic, per-turn EM).

**Step 2b audits and TEST evaluation (user decision confirmed directly in this session, 2026-11-27 ~15:35 IST; pre-registered before any 2b test number).**
- Audits (amtr-07's list) ALL PASS (`results/v2/step2b_audit_summary.json`):
  - causality exact;
  - Razor + bank above full attention on every validation doc;
  - identical key tokens;
  - out-of-domain WikiText gain +0.99 (CI +0.78 to +1.27);
  - the gain comes from the bank (window 64 without the compensation token 2.878, with it 2.411, with the bank 1.340; Razor 2.269).
- **Step 2b TEST:**
  - Configuration: Razor (tuned, 10% query heads) + jointly calibrated bank (`v2s2b_razor15`) at 15%, on the FIXED sweep spec; name `sweep_v2razorbank_f15`.
  - It is the only configuration, so no selection is involved. **Deciding: vs tuned RazorAttention** (`sweep_razor_f15`, unblinded).
  - Same rule as the v2a test: deciding tasks by ceiling / floor (full = `gate_full_L8192`, floor = StreamingLLM 15%); pass iff (key-NLL gain lower 95% bound > 0 AND deciding EM gain ≥ −0.05) OR (EM gain lower bound > 0 AND key-NLL gain ≥ −0.01). Per-task EM reported.
  - Output `results/v2/decision_v2b_test_f15.json` (draft until the user confirms).

**No-state control for Razor + bank (user approval confirmed directly in this session, 2026-11-27 ~19:45 IST; amtr-07 spec; pre-registered before any number). VALIDATION only.**
- Question: is Razor + bank's gain due to the recurrent STATE (memory of evicted content), or to jointly calibrating extra adapter capacity?
- **Configuration (bytes ≤ Razor + bank's; the kv fraction is reported):**
  - Protected heads: identical to tuned Razor.
  - Unprotected heads: Razor's solved window (128 at P = 7168, which favours the control) + its compensation statistics (mean key / value over the evicted set, count n; ≈ 1 token-equivalent).
  - A jointly calibrated, capacity-matched correction with NO state: ô_E = v̄_E + MLP([q̃; v̄_E; k̄_E]) per KV head, hidden size chosen so its trainable parameter count ≈ the bank adapter's (both counts reported).
  - The same LSE-aware gate MLP f as the bank gives λ̂.
  - Fresh init = Razor's compensation token at step 0 (MLP output zero, ζ = log n + s̄).
- **Training:** identical recipe (F1 joint: KL to full logits with the whole configuration active, 200 steps + plateau rule, PG-19 train books).
- **Evaluation (VALIDATION):** pg19_val key-NLL; val-seed EM per task; D (multiturn, mtq, mtq_agnostic, per-turn EM).
- **Pre-stated reading:** let G = Razor + bank's val key-NLL gain over Razor (0.929). If the control recovers ≥ 50% of G (val key-NLL ≤ 1.80) OR comes within 0.10 of Razor + bank's mtq_agnostic overall EM (0.69), we report that a large part of the gain comes from joint calibration of compensation rather than the state, and the headline claim is reworded. Otherwise the state is credited.
- **GPU order:** Step 2 seed replicate (running) → **no-state control** → Step 2b @ 35% → G1 (c) → G2.

**No-state control result and re-plan (2026-11-28).**
- **Result (VALIDATION, pre-registered reading applies):**
  - The stateless, jointly calibrated correction of Razor's compensation reaches val key-NLL **1.354** vs Razor + bank 1.340 (bank − control +0.014, 95% CI −0.051 to +0.080) and Razor 2.269.
  - It recovers 98% of G (threshold ≥ 50%), so **the pre-stated reading is met**: the gain comes from joint calibration of the compensation, not from the recurrent state. The headline is reworded accordingly.
  - Retrieval is similar: val-seed multiturn 0.812 vs 0.863, mkey 0.95 vs 0.90.
- **Re-plan (user decision, confirmed directly in this session, ~08:30 IST).** The bank arms stay as reported. Bank 2b @35% had already finished before the decision; its evals are kept. The bank seed replicate and the first G1 (c) start are stopped.
- **GPU order:** no-state control @ 35% → control seed replicate @ 15% (seed 2) → CAKE no-state control @ 15% (the same capacity-matched stateless correction on CAKE's evicted set; budget charged at 1 token per head) → G1 (c).
- **Pre-registered TEST evaluation of the no-state control at 15%** (before any control test number):
  - name `sweep_v2razornostate_f15`, fixed sweep spec;
  - **deciding vs tuned RazorAttention** (`sweep_razor_f15`), same rule as the v2a / v2b tests;
  - reported: vs Razor + bank (`sweep_v2razorbank_f15`), per-task EM;
  - output `results/v2/decision_v2ctl_test_f15.json` (draft until the user confirms).
  - OOD WikiText (21 docs) for the control as a VALIDATION diagnostic.

**Control TEST result and mechanism ablations (user decisions confirmed directly in this session, 2026-11-28 ~10:50 IST).**
- **Control TEST (FINAL, user-confirmed):** the no-state control at 15% passes vs tuned RazorAttention (key-NLL +1.037, CI +0.833 to +1.241; deciding EM +0.056, CI +0.016 to +0.091). Reported: vs Razor + bank, key −0.041 (CI −0.098 to +0.009), EM +0.006. OOD WikiText: control 1.647 vs Razor + bank 1.683 vs Razor 2.673.
- **Mechanism ablations (VALIDATION; pre-registered before any number; after the CAKE no-state control, before G1 (c)):** the same configuration, recipe and bytes as the Razor no-state control at 15%, with one part frozen at its init:
  - (a) **gate only:** the value MLP is frozen at zero (ô_E = v̄_E); only the LSE gate f trains (the evicted-mass estimate);
  - (b) **value only:** the gate f is frozen at zero (the mean-field ζ = log n + s̄); only the value MLP trains.
  - Evaluation: pg19_val key-NLL + val-seed EM per task, vs the full control (1.354) and Razor (2.269).
  - Reported descriptively: the share of the control's gain each arm recovers. It tests the "mass and value together" explanation (E1 underestimates LSE_E by ~3 nats).

**Blinded competitor TEST sweep, additions (user decision confirmed directly in this session, 2026-11-28 ~11:00 IST; pre-registered before any number).**
- CAKE + ResKV, SnapKV + ResKV and KVzip join the blinded test sweep at all 6 budgets {5, 10, 15, 25, 35, 50}%, on the fixed sweep spec.
  - ResKV uses its own construction-time proxy; tuned CAKE / SnapKV settings; KVzip has no free settings. Nothing is tuned.
  - Names `sweep_cakereskv_f<pct>`, `sweep_snapkvreskv_f<pct>`, `sweep_kvzip_f<pct>`; CAKE + ResKV at 15% reuses `sweep_v2cakereskv_f15`.
- Blinding as before:
  - metrics are not printed (stdout to /dev/null);
  - each JSON is committed on completion ("sweep-blind:");
  - budgets other than 15% / 35% stay unread until our method has runs at those budgets.
- Lowest CPU priority on the scheduler.

**Per-budget control calibrations, control seed 3, budget TESTs and G2 (user approval confirmed directly in this session, 2026-11-28 ~16:35 IST; pre-registered before any of their numbers).**
- **Per-budget calibrations:** the Razor no-state control with the identical recipe (F1 joint, fresh init, 200 steps + plateau rule) at 25% and 50% (`v2nostate_razor25`, `v2nostate_razor50`).
  - At 5% and 10%, tuned RazorAttention is infeasible: its protected heads alone (30 of 224 KV heads at full cache, ≈ 13.4%) exceed the budget. The Razor-based control is therefore infeasible there too: **reported as infeasible, never squeezed**.
  - A CAKE-based control at 5 / 10% would need a separate decision, taken after the CAKE no-state control's VALIDATION result. The competitors at 5 / 10% stay blinded until that decision.
- **Control seed 3:** Razor no-state control at 15%, seed 3 (`v2nostate_razor15_s3`), same recipe. Reported as the 3-seed mean ± sd.
- **VALIDATION evals for each run:** pg19_val key-NLL + val-seed EM per task (same commands as the 35% control).
- **TEST at 25 / 35 / 50%:** `sweep_v2razornostate_f<pct>`, the fixed sweep spec (the `sweep_v2razornostate_f15` command with the budget changed).
  - Each JSON is committed on completion, before any competitor number at that budget is read.
  - Per budget, a secondary decision with the same rule vs tuned RazorAttention at that budget (`sweep_razor_f<pct>`); floor = StreamingLLM at the same budget (`sweep_streaming_f<pct>`, `v2_test_decide.py --floor`). Output `results/v2/decision_v2ctl_test_f<pct>.json`, DRAFT until the user confirms. The headline decision stays at 15%.
  - Reported (not deciding): every competitor of the sweep at that budget (the budget–quality figure). The competitors at 25 / 50% are unblinded once our TEST JSON at that budget is committed.
- **Control TEST @35% (FINAL, user-confirmed 2026-11-28 ~19:00 IST):** pass vs tuned RazorAttention: key-NLL +0.169 (CI +0.089 to +0.260), deciding EM +0.016 (CI −0.016 to +0.041); test key-NLL 0.931 vs 1.100. Reported: vs CAKE +0.92, SnapKV +1.05, StreamingLLM +1.17, LightTransfer +2.34 key-NLL.
- **Control TEST @25% (FINAL, user-confirmed 2026-11-29 ~15:25 IST):** pass vs tuned RazorAttention: key-NLL +0.354 (CI +0.244 to +0.477), deciding EM +0.019 (CI −0.022 to +0.053); test key-NLL 1.133 vs 1.487. Reported: vs CAKE +1.22, SnapKV +1.32, StreamingLLM +1.35, LightTransfer +3.24 key-NLL. The gain over Razor shrinks with budget: +1.04 (15%), +0.35 (25%), +0.17 (35%).
- **G2:** as specified above (VALIDATION, key-NLL; donors 8 and 14, recipients 9 and 15, m = 64). Code is smoke-tested before it is queued. Implementation details, fixed before any G2 number (`amtr/g2.py`, `scripts/g2_train.py`, `eval_suite.py --method g2`):
  - **Protocol:** the F1 training recipe under the prompt-compression protocol used by every v2 result (P = L − 1024, compression at P, KL at decode positions). The observation queries exist only there.
  - **Donor layers 8 and 14:** sinks + the last W = 256 prompt tokens exact, plus a fresh B3 bf16 bank on the rest. All other layers are exact.
  - **Top-m selection:** per donor KV head, the top m = 64 candidates in [n_sink, P − 256), ranked by the donor's softmax attention mass from the last 32 prompt queries (causal, summed over the GQA group). The same set is used in both arms.
  - **Arm (ii) maps:** per-head d×d linear maps, zero-initialised. Keys are mapped pre-RoPE and re-rotated at the token's original position. The m slots join the recipient's decode-query softmax.
  - **Bytes:** equal across the arms (m tokens per donor KV head in (i), m slots per recipient KV head in (ii)).
  - **Amendment (amtr-07 proposal; user decision confirmed directly in this session, 2026-11-29 ~00:05 IST; before any G2 number):**
    - Problem: with zero maps, the slots took 2–4% of the recipient's decode softmax mass at step 0, with zero values. KL(full‖·) at init on 2 VAL books was 0.0101, vs 0.0067 for "donors folded, recipients unchanged", so arm (ii) started handicapped.
    - Fix: each recipient KV head gets a learnable slot logit bias inside the shared softmax, initialised at **−6**. amtr-07 proposed −20, but at −20 the gradients of the bias and maps (∝ slot mass ∝ e^b) fall below Adam's eps and arm (ii) would stay frozen.
    - Smoke-tested (VAL): init KL 0.00666, identical to folded-only; slot mass 7e-5 (layer 9) and 2.7e-4 (layer 15). All map parameters get nonzero gradients (max |grad| 3e-6 to 4e-5, ≫ eps).
    - Slot mass per recipient layer, averaged over the VAL books, is stored in the training curve at every eval step. It is reported to show whether arm (ii) learned to use the slots.
  - **Evaluation:** pg19_val key-NLL (20 docs), one run per arm.
- **GPU order:** control seed 2 @15% → CAKE no-state control → gate-only → value-only → G1 (c) → control @25% → control @50% → control seed 3 @15% → G2.

**CAKE-based control at 5 / 10% (user decision confirmed directly in this session, 2026-11-29 ~00:20 IST; pre-registered before any of their numbers).**
- **Rationale:** the Razor-based method is infeasible at 5 / 10%. The CAKE no-state control at 15% (VALIDATION) reaches key-NLL 1.966, vs CAKE 2.248 and CAKE + bank 2.025 / 2.037 (2 seeds); multiturn EM 0.55 for all three.
- **Calibration:** `v2_step2_joint.py --arm nostate --selector cake --frac 0.05 / 0.10` (`v2nostate_cake5`, `v2nostate_cake10`), the identical recipe. Budget: CAKE at (frac − 1/P) + the stateless correction (1 token-equivalent per head), as at 15%.
- **VALIDATION evals:** pg19_val key-NLL + val-seed EM per task.
- **TEST:** `sweep_v2cakenostate_f5` / `_f10`, the fixed sweep spec, with tuned CAKE (τ1 2, τ2 1.5, obs 32, kernel 5).
  - Each JSON is committed on completion, before any competitor number at that budget is read.
  - Per budget, a secondary decision with the same rule vs tuned CAKE at that budget (`sweep_cake_f<pct>`); floor StreamingLLM at the same budget. Output `results/v2/decision_v2cakectl_test_f<pct>.json`, DRAFT until the user confirms.
  - Reported (not deciding): SnapKV, StreamingLLM, LightTransfer and the blinded additions at that budget. RazorAttention is infeasible there (N/A).
  - The competitors at 5 / 10% are unblinded once our TEST JSON at that budget is committed.
- **GPU order:** … → control @50% → CAKE control @5% → CAKE control @10% → control seed 3 @15% → G2.

**8B pilot on Modal (user decision confirmed directly in this session, 2026-11-29 ~19:50 IST; spec relayed by amtr-07; pre-registered before any 8B number).**
- **Model:** Qwen3-8B-Base, bf16 weights, fp32 statistics. The masked attention, the compensation and the softmax statistics run in fp32.
- **Protocol:** that of the 0.6B main result. N = 8192 (P = 7168), 4 sinks, W 256, key_W 256 (key tokens defined with the 8B full model), budget 15%. PG-19 test books (20); synthetic tasks n = 20 at the test seed (0). Fixed sweep spec.
- **Methods:**
  - full attention (ceiling, `8b_full`);
  - StreamingLLM 15% (floor, `8b_streaming_f15`);
  - RazorAttention 15% (`8b_razor_f15`): the published head identification is run on the 8B model, but the protected query-head fraction is **fixed at 0.6B's tuned 10%** (induction 9% + echo 1%), with no re-tuning. This is a stated deviation. The protected KV-head share is reported; the method is infeasible if it reaches 15%.
  - RazorAttention + CalKV 15% (`8b_calkv_f15`): the no-state control arm with the F1 recipe (fresh init, 200 steps, plateau rule extending by 100 up to a **cap of 300** for budget; PG-19 train books; `v2_step2_joint.py --arm nostate --selector razor`).
- **Deciding:** CalKV vs RazorAttention, same rule as the 0.6B tests (`v2_test_decide.py`; ceiling = `8b_full`, floor = `8b_streaming_f15`). Everything else is reported.
- **Execution:** Modal, preemptible RTX PRO 6000, **hard cap 7.5 GPU-hours**. The user said to use all remaining credit, $23.88 on the dashboard (2026-11-29 ~20:00 IST); 7.5 h at ~$3.03/h leaves a margin for image builds, the CPU download and storage. This replaces the initial 6 GPU-h. Uploaded: `amtr/`, `scripts/`, `data/pg19` only. Stages:
  1. model download (CPU);
  2. GPU sanity: `cuda_sanity.py`; 1-doc VAL parity of the patched / masked-attention path vs the native forward; Razor heads + feasibility on 1 VAL doc; a 5-step training probe giving a projected GPU-h total, with a stop if the projection exceeds the cap;
  3. calibration: checkpoints every 25 steps, resume on preemption;
  4. TEST evals in one container.
- **Blinding:** the competitor TEST JSONs are not read until CalKV's TEST JSON is committed locally.
- **Device:** all four 8B methods run on the same device (CUDA). The 0.6B results are CPU fp32; hardware is not part of the spec.
- **Amendment (user decision confirmed directly in this session, 2026-11-29 ~20:50 IST; before any 8B TEST number):**
  - The sanity stage found that RazorAttention's fixed 10% protected query heads cover **59 of 288 KV heads (20.5%)** on Qwen3-8B, because whole GQA groups are protected. So RazorAttention, and hence Razor + CalKV, is **infeasible at 15%** (reported, never squeezed).
  - The pilot moves to **25%**, the lowest budget where both are feasible (unprotected heads get ~400-token windows) and where the 0.6B has a FINAL pass (+0.354). All methods are at 25%: `8b_streaming_f25` (floor), `8b_razor_f25`, `8b_calkv_f25` (tag `8b_calkv25`), plus `8b_full`. The protected fraction stays fixed at 10% (no re-tuning). Everything else is unchanged.
  - **Parity (accepted by the user):** RTX PRO 6000, torch 2.14.0+cu130, bf16. The patched path is identical to native (NLL 1.97904, max |Δlogit| 0). The masked-attention keep-all path gives NLL 1.97985 (Δ 0.0008), max |Δlogit| 1.6, argmax agreement 98.3%, below the 99% threshold I had set. This is read as the fp32 masked attention vs bf16 SDPA numerics. Razor and CalKV use the same masked path. `cuda_sanity`: passed.

- **8B pilot TEST @25% (FINAL, user-confirmed 2026-11-29 ~23:00 IST):** pass. Razor + CalKV vs RazorAttention: key-NLL +0.256 (CI +0.198 to +0.315), deciding EM +0.000 (identical). Test key-NLL: full 0.684, CalKV 1.103, Razor 1.359, StreamingLLM 2.010. CalKV closes 38% of Razor's gap to full. Calibration plateaued at 200 steps (~35 GPU-min).

**8B extra runs on the remaining Modal credit (user decision confirmed directly in this session, 2026-11-29 ~21:00 IST; pre-registered before any of their numbers).** Same model, protocol, recipe (F1, plateau cap 300), TEST spec, blinding and device as the 8B pilot. Fixed settings carried over from 0.6B, with no re-tuning: CAKE τ1 2, τ2 1.5, obs 32, kernel 5; Razor protected fraction 10%. Each is under the overall 7.5 GPU-h cap, with priority in the order listed; seed 2 is launched only if the measured usage leaves room.
- **CAKE + CalKV vs CAKE at 15%:**
  - calibration `--arm nostate --selector cake --frac 0.15` (`8b_cakecalkv15`);
  - TEST `8b_cakecalkv_f15`, `8b_cake_f15`, floor `8b_streaming_f15`, ceiling `8b_full`;
  - deciding: CAKE + CalKV vs CAKE, same rule.
- **Razor + CalKV vs Razor at 35% and at 50%:**
  - calibrations `8b_calkv35`, `8b_calkv50`;
  - TEST `8b_calkv_f<pct>`, `8b_razor_f<pct>`, floor `8b_streaming_f<pct>`;
  - deciding per budget: Razor + CalKV vs Razor, same rule.
- **Seed 2 of the 8B 25% run:**
  - calibration `8b_calkv25_s2` (`--seed 2`); TEST `8b_calkv_s2_f25`;
  - reported, not re-deciding: the key-NLL / EM gain vs `8b_razor_f25` with its CI, and the 2-seed mean ± spread.
- **Results (FINAL, user-confirmed 2026-11-29 ~23:10 IST), all pass:**
  - CAKE + CalKV vs CAKE @15%: key-NLL +0.117 (CI +0.015 to +0.210); deciding EM +0.019 (CI +0.006 to +0.031), so both criteria hold. Key-NLL 1.969 vs 2.086.
  - Razor + CalKV vs Razor @35%: +0.099 (CI +0.057 to +0.145); EM +0.006. Key-NLL 0.911 vs 1.010.
  - Razor + CalKV vs Razor @50%: +0.039 (CI +0.005 to +0.077); EM +0.006. Key-NLL 0.809 vs 0.848.
  - All calibrations plateaued at 200 steps.
- **More 8B runs (user decision confirmed directly in this session, 2026-11-29 ~23:10 IST; pre-registered before any of their numbers):** CAKE + CalKV vs CAKE at **10%** and **5%** (`8b_cakecalkv10` / `8b_cakecalkv5`; TEST `8b_cakecalkv_f<pct>`, `8b_cake_f<pct>`, floor `8b_streaming_f<pct>`; deciding as at 15%), and **seed 3** of the 25% run (`8b_calkv25_s3`, TEST `8b_calkv_s3_f25`; reported with seeds 0 and 2, not re-deciding). Same recipe, spec, blinding and cap.
- **More 8B results (FINAL, user-confirmed 2026-11-30 ~00:20 IST):**
  - CAKE + CalKV vs CAKE @10%: pass, key-NLL +0.212 (CI +0.127 to +0.317), EM +0.025 (CI +0.006 to +0.047), so both criteria hold. Key-NLL 2.402 vs 2.614.
  - CAKE + CalKV vs CAKE @5%: pass, +0.221 (CI +0.137 to +0.312), EM +0.013 (CI 0 to +0.028). Key-NLL 3.269 vs 3.490.
  - Seeds @25% (reported): +0.256 / +0.288 / +0.295; 3-seed mean +0.279 (sd 0.021).
  - All calibrations plateaued at 200 steps.
  - Total Modal cost: $31.76 metered this month, $1.75 beyond the free credit (user-approved).
- **Credit (user decision 2026-11-29 ~23:50 IST):** the month's metered Modal cost reached $27.21. My budget had counted GPU-hours only and missed the CPU / RAM charge (+$0.89/h per container). At 23:39 a Mac network drop stopped the CalKV 10% / 5% and seed-3 runs (checkpoints at steps 125 / 100 / 125). The user chose to finish all three, accepting ~$1.8 beyond the free credit. They resume from their checkpoints with 4 CPUs / 40 GiB per container, launched via a deployed app (`pipeline`, spawned).
- **Synthetic-task filler:** the WikiText-2 parquet files are the identical local copies used on the Mac (public data, 7 MB). They are uploaded into the image because the HF hub is offline in the containers.

**LC32: 8B long-context verification (amtr-07 proposal; user decision confirmed directly in this session, 2026-11-30 ~00:35 IST; pre-registered before any of its numbers).**
- **Model and regime:** Qwen3-8B-Base at N = 32,768 (native, no YaRN), W = 2048 (N/W = 16), 4 sinks, key_W = W.
  - Key tokens come from the 8B full model at 32K; the last 1024 positions are scored (P = N − 1024).
  - Data: the first 20 PG-19 test books with ≥ 32K tokens, and the synthetic tasks regenerated at 32K by the same generators (n = 20, test seed 0).
  - Deciding tasks are re-derived at 32K by the ceiling / floor rule. Same decision rule, recipe, blinding and device as the 8B runs; no re-tuning (Razor protected fraction 10%; CAKE τ1 2, τ2 1.5).
- **Deciding tests:**
  1. Razor + CalKV vs Razor @25%: calibration at the test length (200 steps + plateau rule, cap 300, PG-19 train books). Evals: ours first (committed), then Razor, StreamingLLM @25% and full (the shared ceiling).
  2. CAKE + CalKV vs CAKE @10%: calibrated likewise. Evals: ours first, then CAKE and StreamingLLM @10%.
  The two calibrations run in parallel containers.
- **Reported, not deciding (only if budget remains):** the existing 8K calibrations (`8b_calkv25`, `8b_cakecalkv10`) evaluated unchanged at the test length (length transfer).
- **Smoke test first:** s/step and peak memory of a calibration step at the test length, and 1-doc VAL feasibility + timing for Razor @25% and CAKE @10%.
  - **Fixed fallback rule:** if 32K does not fit in memory, or priorities 1–2 project above ~7.5 GPU-h, switch to N = 16,384, W = 1024, with everything else unchanged.
  - **Fallback triggered (32K smoke on VAL, 2026-11-30 ~01:00 IST):** Razor @25% and CAKE @10% are feasible at 32K (measured budgets 0.2500 / 0.1000), and the calibration fits (peak 49 GB). But a step takes ~116 s, so one calibration needs ~6.3 GPU-h and one TEST eval ~42 min. Priorities 1–2 project to **~17.5 GPU-h > 7.5**, so by the fixed rule **N = 16,384, W = 1024** (result prefix `lc16_`), everything else unchanged. A 16K smoke confirms the projection before launch.
- **Execution:** a new Modal account (profile `kyouma3362`; the token stays in ~/.modal.toml, never in git). **Hard cap $30 total** (user), enforced in dollars with `modal billing summary` (GPU + CPU + RAM).
  - A deployed app with spawned pipelines, preemptible RTX PRO 6000, 4 CPU / 40 GiB.
  - Uploads: `amtr/`, `scripts/`, `data/pg19`, the WikiText-2 filler, and the two 8K param sets only for the transfer arms.

**TEST decisions confirmed 2026-11-30 10:07 IST (FINAL, user):**
- decision_lc16_f25.json: pass, key-NLL +0.344 (CI +0.254 to +0.447), deciding EM +0.013 (CI -0.003 to +0.034)
- decision_lc16_cake_f10.json: pass, key-NLL +0.263 (CI +0.154 to +0.392), deciding EM +0.013 (CI +0.000 to +0.025)
- decision_v2cakectl_test_f5.json: pass, key-NLL +0.261 (CI +0.178 to +0.348), deciding EM +0.166 (CI +0.084 to +0.244)
- decision_v2cakectl_test_f10.json: pass, key-NLL +0.324 (CI +0.220 to +0.436), deciding EM +0.122 (CI +0.066 to +0.181)
- decision_v2ctl_test_f50.json: pass, key-NLL +0.073 (CI +0.022 to +0.136), deciding EM +0.016 (CI +0.003 to +0.028)

**KVzip + CalKV vs KVzip @15% (0.6B; amtr-07 proposal after the blinded sweep showed KVzip below CalKV's key-NLL at 5–35%; user decision confirmed directly in this session, 2026-11-30 ~10:30 IST; pre-registered before any of its numbers).**
- **Method:** KVzip (our reimplementation, query-agnostic reconstruction scoring, global top-k, no settings) at (frac − 1/P) plus the same stateless jointly calibrated correction (CalKV, the no-state control arm; 1 token-equivalent per evicting head), exactly as the CAKE-based control.
- **Calibration:** `v2_step2_joint.py --arm nostate --selector kvzip --frac 0.15` (`v2nostate_kvzip15`). Same recipe (F1 joint, fresh init, 200 steps + plateau rule, cap 600 as for the 0.6B runs), on the Mac GPU. KVzip's scoring runs on every training / validation book.
- **VALIDATION:** pg19_val key-NLL + val-seed EM per task.
- **TEST:** `sweep_v2kvzipnostate_f15`, fixed sweep spec.
  - Committed on completion, before the decision is computed.
  - Deciding vs KVzip @15% (`sweep_kvzip_f15`), same rule; floor StreamingLLM 15%; ceiling `gate_full_L8192`. Output `results/v2/decision_v2kvzipctl_test_f15.json`, DRAFT until the user confirms.
  - Reported: the other 15% competitors (CAKE, SnapKV, RazorAttention, Razor + CalKV).
- **Device:** evals on CPU fp32 (`AMTR_DEVICE=cpu`), as all canonical 0.6B results.
- **GPU order:** after G1 (c), before G2 (G2 is VALIDATION-only and exploratory; this test bears on a paper claim).
- **Result (2026-12-01 03:07 IST): PASS, FINAL** (confirmed by the user directly in this session, 2026-12-01 ~10:09 IST). Key-NLL +0.484 [0.319, 0.680], EM +0.1875 [0.147, 0.228] (commit 8b7666b). Per the pre-registered conditional (item 3), the 8B KVzip + CalKV group `kvzcal8b` launches on account A at the December reset; the user asked (2026-12-01 ~01:00 IST) not to wait on confirmations overnight. If the user rejects the draft, its 8B numbers are reported as exploratory only.
- **8B result (account A, 2026-12-01 07:11 IST): PASS, FINAL** (user-confirmed ~10:09 IST). Calibration `8b_kvzipcalkv15` not plateaued at 200 → 300 (plateaued; 0.39 h for the last 100). TEST `8b_kvzipcalkv_f15` vs `8b_kvzip_f15`: key-NLL +0.071 [0.038, 0.105], EM +0.006 [0.0, 0.016] (decision `results/v2/decision_8b_kvzipctl_f15.json`). Reported: vs CAKE @15% +1.26 [0.90, 1.63]; vs CAKE + CalKV @15% +1.14 [0.75, 1.58]. Commit order: KVzip 8B blinded (63cc92a) → ours (90390fe) → decision (5dca7b2). A first launch was lost to a stale deployment (KeyError); it was cancelled, the app redeployed, and the group re-spawned. The re-spawned calibration resumed from the step-0 checkpoint the cancelled attempt had written.

**December Modal plan (amtr-07 proposal). Items 1, 3 and 4 REGISTERED: user decision confirmed directly in this session, 2026-11-30 ~12:50 IST, before any of their numbers. Item 2 CONFIRMED by the user (2026-12-01, release plan below; spec as written); it runs after its layout is built and parity-tested.** Credits reset Dec 1: ~$30 per account, hard cap $30 per account in dollars (GPU + CPU + RAM, `modal billing summary`). Deployed apps + spawned functions; per-stage deadlines; watchers that wake on the first error / stall / result.
- **Real decode path (built, verified):** `amtr/decode.py` (exact prefill → one-shot prompt compression → decode over the compressed prompt + generated tokens; greedy generation).
  - Parity vs the simulation: 0.6B CPU fp32 exact (ΔNLL ≤ 5e-7, argmax 100%); 8B at 16K on the RTX PRO 6000 in fp32 exact (ΔNLL ≤ 7e-6, argmax 100%).
  - In bf16, prefill and decode run as separate forwards, so the GEMM shapes differ: ΔNLL ~1e-3 and argmax ~98%, the same size for full attention.
- **1. RULER @16K (account A).**
  - Setup: Qwen3-8B-Base; the official RULER v1 generators and metrics (NVIDIA/RULER @ 92663ff); 13 tasks; **n = 100 per task** (n = 50 as the fallback if the measured price is higher; seed 42, base template; max_seq_length 16,384 incl. generation).
  - Inference: greedy decoding with RULER's tokens_to_generate, stop at EOS; RULER postprocessing; string_match_all (qa: string_match_part).
  - Arms: full; Razor @25% ± CalKV (`lc16_calkv25`); CAKE @10% ± CalKV (`lc16_cakecalkv10`). No new calibration.
  - Rule (confirmed by the user, 2026-11-30 ~12:50 IST): per pair, RULER-average difference (the mean of the 13 task scores; paired bootstrap over examples within tasks). Non-inferior if the lower 95% bound > −2 points; superior if > 0. Per-task results reported.
  - Smoke (seed-7 data): all arms 100%, ~2–3 s per example. Cost ≈ 4.8 GPU-h ≈ $17 at n = 100 (≈ $8.5 at n = 50).
  - Results (account A, 2026-12-01; both pairs FINAL, user-confirmed ~10:09 IST): Razor pair superior, +1.21 [+0.77, +1.65] (88.81 vs 87.61; full 92.30). Commit order: Razor arm blinded (63cc92a) → ours (b4faab0) → decision (8a6be21).
  - CAKE pair superior, +1.34 [+0.59, +2.07] (69.93 vs 68.59). The first CAKE + CalKV call hit its 1.6 h deadline at 11/13 tasks; a resumed call ran qa_1 / qa_2. Account A's December spend for all groups ≈ $26.
  - **Blinding note, CAKE pair:** the CAKE arm's average was seen by the paper session at ~06:50 IST, 1 Dec, before our arm was committed. It saw no per-task numbers, and no settings changed: `lc16_cakecalkv10` and the CAKE + CalKV eval spec were fixed and running before then. From then on, blinded arms are kept under `results/ruler/blinded/` and `results/eval/blinded/` until their pair is decided; the paper session opens only files of decided pairs.
- **2. Speed / memory (account A; reported):** a bucketed compressed-cache decode path (heads grouped by kept length), parity-tested before timing. Prefill / compression / per-token latency and peak memory at 16K and 32K, batch 1 (8 if cheap), for full / Razor 25% ± CalKV / CAKE 10% ± CalKV. Cost ≈ $2–4 (after the implementation + smoke).
  - **Implementation and measurement plan (fixed 2026-12-01 ~11:25 IST, before any timing):**
    - `amtr/decode.py layout="packed"`: KV heads grouped into buckets of identical kept length; no padding or mask. Under Razor the protected heads keep the whole prompt and the others keep sinks + window.
    - Unit test (tiny random Qwen3, CPU fp32): packed = padded = simulation within 1e-6 for full / Razor ± CalKV / CAKE ± CalKV.
    - Gate on Modal before any timing: packed vs simulation at 16K in fp32 on Qwen3-8B. Requires |dNLL| < 1e-4, argmax agreement ≥ 0.999, max |dlogit| < 0.05 and the kept fraction equal to the simulation's (the padded layout gave |dNLL| ≤ 7e-6 and max |dlogit| ≤ 0.02).
    - Then `scripts/speed_mem.py`, bf16, batch 1, on one PG-19 VAL doc at 16K and 32K, for full / Razor 25% ± CalKV / CAKE 10% ± CalKV (CalKV `lc16_*`; timing does not depend on the parameter values).
    - Measures: prefill split into the selector's own passes and the exact prefill + selection; compression overhead vs full; cache bytes held; per-token decode latency (median of 120 greedy steps after 8 warm-up); peak memory above the weights. The padded layout at 16K is reported for comparison.
  - **Optimized re-measurement (user decision, confirmed directly in this session, 2026-12-01 ~12:20 IST; plan fixed ~12:19 IST, before any v2 timing; reported, < ~$2 on B).** The first (unfused) timings stay reported as an implementation upper bound.
    - Compiled CalKV readout (`amtr/fused.py FusedCalKV`, the same math). torch.compile with CUDA graphs, or Inductor fusion if graphs fail.
    - M3a LoRA (rank 41, `8b_lora25`) in the real decode engine:
      - unmerged: decode-step switch, since every token of a decode step is a decode position and the prompt prefill stays exact;
      - merged: W + BA held as a second q / k / v / o weight copy, swapped in for decode steps only; the extra memory is reported.
    - Unit tests (tiny model, CPU fp32): fused = unfused within 4.5e-7; LoRA real decode = simulation within 7e-7 (unmerged and merged); prefill exact.
    - Gate on Modal: the same fp32 parity thresholds at 16K for fused Razor / CAKE + CalKV and for both LoRA modes.
    - Then `scripts/speed_mem2.py` at 16K and 32K, packed, batch 1, bf16, arms full, Razor, Razor + CalKV (fused), CAKE, CAKE + CalKV (fused), Razor-window + LoRA (unmerged / merged).
      - Per method: a full warm-up; prefill median of 3 fresh engines; decode median over 128 steps after 8 warm-up steps.
      - Reported: cache bytes; peak memory above the weights; analytic MACs per token (dense model, attention per kept token, CalKV readout, LoRA).
- **3. KVzip at 8B (account B).** KVzip baseline at 15% and 25% (8K protocol, reported, blinded); ≈ $2. If the 0.6B KVzip + CalKV test passes: KVzip + CalKV vs KVzip @15% at 8B (calibration + evals, same rule as the 8B tests); ≈ $4.
- **Account split (user decision, confirmed directly in this session, 2026-11-30 ~13:05 IST):**
  - Account A runs items 1, 3 (KVzip at 8B, incl. the conditional KVzip + CalKV) and 2 (when confirmed); ≈ $26–27 of $30.
  - Account B runs only 32K: item 4 plus the two deciding 32K tests below. Overage beyond B's $30 is paid by the user, after A's and B's credits are used.
- **Execution update (user decision, confirmed directly in this session, 2026-11-30 ~18:20 IST; a third account was not possible):** A's December credit is used first, then B's; overage on B is paid by the user. Scientific specs unchanged.
  - **Account A:** the 4 remaining RULER arms; KVzip 8B; the conditional KVzip + CalKV 8B; the 32K competitor evals `lc32_full`, `lc32_razor_f25`, `lc32_streaming_f25` (blinded until our 32K TEST JSONs are committed); item 2 when confirmed. ≈ $30.
  - **Account B:** both 32K calibrations, the 32K CalKV TEST evals, the CAKE 32K evals and the transfer arms. ≈ $56 (≈ $26 over B's credit; up to ≈ $78 if both calibrations extend). Stop and ask the user before B exceeds ~$75.
- **5. 32K deciding tests (account B; user decision 2026-11-30 ~13:05 IST; REGISTERED AFTER the 16K results, which the paper states; before any 32K number).**
  - Regime: N 32,768 (native), W 2048, 4 sinks, key_W 2048. Data: the first 20 PG-19 test books ≥ 32K; synthetic tasks at 32K (n 20, seed 0).
  - (a) Razor + CalKV vs Razor @25%, calibrated at 32K (`lc32_calkv25`: 200 steps + plateau rule, cap 300). TEST `lc32_calkv_f25` vs `lc32_razor_f25`; floor `lc32_streaming_f25`; ceiling `lc32_full`.
  - (b) CAKE + CalKV vs CAKE @10%, calibrated at 32K (`lc32_cakecalkv10`). TEST `lc32_cakecalkv_f10` vs `lc32_cake_f10`; floor `lc32_streaming_f10`.
  - **(b) DEFERRED for budget (user decision confirmed directly in this session, 2026-11-30 ~23:15 IST; decided before any 32K result; not started).** Only (a) plus item 4 run.
  - **Completion on Vast.ai (user decision, directly in this session, 2026-12-01 ~15:48 IST; B could not raise its spend limit).** Fixed before any further 32K number:
    - The user runs `docs/HANDOFF_VAST_32K.md` from a personal laptop: bundle `handoff/vast32k/amtr_vast32k_bundle.tar.gz`, sha256 in the doc.
    - Calibration: `lc32_calkv25` resumes from B's step-100 checkpoint (backed up in `results/modalB_vol`; Adam restarts as for every resume); 200 + the plateau rule, cap 300.
    - Then OUR arm `lc32_calkv_f25`, then the comparator re-run on the SAME GPU, `lc32_razor_f25_vast`, which replaces Modal's `lc32_razor_f25` as the deciding comparator (same-device pair).
    - Modal's `lc32_full` / `lc32_streaming_f25` stay the ceiling / floor (EM task selection only).
    - Same key-token masks (from B) and the same data / package versions as Modal.
    - **Environment parity gate (fixed ~15:53 IST, before any Vast number; amtr-07's request):**
      - Before the calibration resumes, the Vast environment re-runs Razor @25% at 8K on the 20 PG-19 TEST docs, with the original key-token masks.
      - It must match Modal's `8b_razor_f25` (key NLL 1.3593): |Δ mean key NLL| ≤ 0.01 and identical n_key per doc. Otherwise the script stops and nothing 32K runs.
      - The GPU model, driver, CUDA runtime and torch version are recorded in every eval JSON (`eval_suite` config).
    - **Blinding:** Modal's `lc32_razor_f25` has not been read by anyone (only sanity flags, row counts and return codes were printed; the file sits in `results/eval/blinded/`). After the decision, both comparators (Modal and Vast) are reported, with the switch disclosed as a device amendment made before our arm existed.
    - Ours are committed before the comparator is read.
    - **Result (2026-12-01 ~20:30 IST; FINAL: confirmed by the user directly in this session, ~20:35 IST):** results archive sha256 3202108506c7d690b6d6c51b2af599ce3119a269a5d4dae2257b5f7498888d89 (Vast RTX PRO 6000 Blackwell, driver 580.196.07, CUDA 13.0, torch 2.14.0+cu130).
      - Environment parity OK: key NLL 1.3593 vs 1.3593, diff +0.0000, n_key identical.
      - Calibration resumed at step 101 (288/288 grads); plateaued at 200 (val KL 0.03476 -> 0.03471, -0.14%).
      - Our arm committed first (ef7bdb5); unblinded after it (16871c6).
      - Decision by the common TEST rule: **PASS**. Key-NLL gain +0.321 [+0.203, +0.445] on 18 docs (docs 2 and 6 have no key token in every arm); deciding EM gain +0.016 [-0.006, +0.038]; deciding tasks niah_single / multikey / multivalue / multiturn + PG-19 key NLL.
      - The Vast and Modal Razor comparators are identical (max |d key NLL| 0.0, every EM row equal), so the device amendment changes nothing.
      - Item 4 transfer at 32K (reported): 16K -> 32K +0.338 [+0.240, +0.440] vs Razor, +0.017 [-0.028, +0.064] vs the 32K calibration (retained 1.05); 8K -> 32K +0.296 [+0.214, +0.382] vs Razor, -0.025 [-0.070, +0.026] vs the 32K calibration (retained 0.92). `xfer_report.py` now skips documents without key tokens, as `v2_test_decide.py` does (the 16K report is reproduced exactly).
  - Same rule as all TEST decisions. Blinding: no 32K competitor number (Razor / CAKE / StreamingLLM / full, shared with item 4) is read until the corresponding CalKV TEST JSON is committed; item 4's transfer report waits too.
  - Cost: calibrations ≈ 2 × 6.4 GPU-h, evals ≈ 9 × 0.7 GPU-h ≈ $66 expected; ≈ $90 if both calibrations extend to 300. Alert at $70; stop and ask the user before B exceeds ~$75.
- **4. 32K length transfer (account B; reported; registered after the 16K results, as the paper states).** `lc16_calkv25` unchanged at N 32,768, W 2048 vs Razor @25%, with full at 32K (key tokens) and StreamingLLM 25% as the floor. If budget remains: `8b_calkv25` at 32K (8K → 16K → 32K). ≈ $10 (+ $2.5).

**D on the TEST set (query shift; user decision confirmed directly in this session, 2026-11-30 ~16:10 IST; pre-registered before any of its numbers; reported, not deciding).**
- Tasks: multiturn, mtq (4 facts, compression after Q1), mtq_agnostic (no question visible at compression); per-turn EM; n = 20 at the TEST seed (0); L 8192, budget 15%; CPU fp32.
- Methods (each command = the VALIDATION D config with only seed and name changed): StreamingLLM, SnapKV, CAKE, CAKE + bank, Razor, Razor + bank, Razor + CalKV (`v2nostate_razor15`), KVzip, LightTransfer. Added: full attention (ceiling) and CAKE + CalKV (`v2nostate_cake15`). Names `testD_<method>_f15`.
- Primary contrasts (reported with paired bootstrap CIs over examples, 10k): Razor + CalKV vs Razor, and Razor + CalKV vs KVzip (the query-agnostic selector), on mtq_agnostic and mtq overall EM. Per-turn EM is reported for all methods.
- Runs on the idle main CPU lane; the KVzip + CalKV VAL evals keep priority when their calibration finishes.

**Registration 2 (FILED on OSF by the user, 2026-11-30 ~23:58 IST; the b6e5c61 text). ALL GROUPS CONFIRMED by the user directly in this session (2026-11-30 ~23:40 IST), incl. M4 = a fixed 600 steps; amtr-07 files them as OSF registration 2 BEFORE anything runs.** Naming: the paper's f = the SHARE net (the gate: 32-wide, per query head; `z_*` in the code); g = the CONTRIBUTION net (the value correction: 233-wide, per KV head; `w1`/`w2` in the code). Common to all: 0.6B VALIDATION on the Mac unless noted; same recipe (F1 joint, 200 + plateau rule); paired bootstraps (10k).
- **Idea 1, mechanism controls (Razor + CalKV @15%; top priority).**
  - M1 shuffled statistics (eval-only): each head's (n, k̄, v̄) from another VAL document (a cyclic-shift derangement within the task; same layer / head / budget). The own pass reproduces the existing VAL rows (parity).
  - M2a constant statistics (eval-only): per-head means over 16 PG-19 train books.
  - M2b learned constants: n, k̄, v̄ replaced by learned per-head vectors; the share net (gate) and the contribution net (value) trained jointly (no document information).
  - M3a equal-parameter adapter: LoRA on q / k / v / o of all layers, rank 100 (≈ 1.02M / layer), same KL objective on the evicted model, no statistics.
  - M3b stat-free CalKV: the same share / contribution architecture with query-only inputs; the share from a learned per-head constant.
  - M4 training budget: Razor + bank and Razor + CalKV continued from their 200-step checkpoints to a FIXED 600 steps (user-confirmed; resuming restarts Adam, as for every resume).
  - Reading (pre-stated): a variant keeping ≥ 75% of CalKV's VAL key-NLL gain over Razor → scenario B (distribution-shift repair); ≤ 25% → A (the discarded content matters); otherwise mixed. If B or mixed after M1: one calibration trained with shuffled statistics.
  - Then 8B @25% on Modal: M1 eval-only (~$1.5) and M3a (LoRA rank 41; ~$5).
  - Cost: Mac GPU ≈ 3.7 (M2b) + 4.5 (M3a) + 3.7 (M3b) + 16.4 (M4) h; CPU ≈ 12 h.
- **Contribution-net width ablation** (moved up, right after M1–M3): the contribution net's (value) hidden width 233 → 32 (per-layer params 1,024,856 → 199,952 at 0.6B); Razor @15%, VAL. 3.7 GPU-h + 1.5 CPU-h.
- **Idea 2, layer-local vs joint.**
  - (i) LESS (Dong et al. 2024), OUR REIMPLEMENTATION from the paper (the public repo has no license and covers other models), as published (layer-local) vs jointly calibrated (our recipe), equal memory, on our selector; VAL, then the fresh holdout.
  - (ii) A sequential layer-local arm in the six-layer setting (each layer fit on inputs from the already-compressed earlier layers).
  - **(i) VAL results (reported; `scripts/reg2_less_report.py` → `results/v2/reg2_less_report.json`; 18 docs with key tokens; paired bootstrap 10k).** Key-NLL: Razor 2.269, CalKV 1.354, LESS joint 2.638, LESS layer-local 1.730. Gain over Razor: CalKV +0.915 [+0.675, +1.169]; LESS layer-local +0.540 [+0.359, +0.731]; LESS joint −0.369 [−0.525, −0.247] (worse than Razor). LESS joint − layer-local +0.909 [+0.701, +1.123]. LESS layer-local resumed at epoch 39 after the Mac freeze of 2026-12-04 (Adam restarts). The fresh-holdout LESS evals are not queued.
  - **LESS joint did not train (diagnosis 2026-12-05 from existing artifacts; no new run).** val KL 0.1054 → 0.1034 in 200 steps (−2%), starting above CalKV's step 0 (Razor + comp token, 0.0888): the LESS arm drops the comp token and shrinks the window by 4, and at the paper's 1e-4 scalar init its evicted share r ∝ s1·s2 ≈ 1e-8. Final parameters ≈ init (s medians 1.000e-4; weight std ratios 1.000–1.007), vs layer-local s medians ≈ 0.12 (lr 1e-3, 2,560 steps). Gradients nonzero (196/196) but tiny (below Adam eps); lr 3e-4 × 200 steps allows ≤ 0.06 movement. The plateau rule passed because the run never moved. The joint LESS eval therefore measures an untrained LESS, not joint calibration. A fix would be a new run (user decision; scope freeze).
  - **Calibration check rule (from 2026-12-05, agreed with amtr-d4 at the user's request):** when a calibration finishes, compare its final val KL with its own step 0 and with the base method's KL (CalKV step 0 for that setting); if it ends above the base or improves < 10% from step 0, flag it to amtr-d4 and the user immediately, before any eval is queued.
  - **Registration 8: LESS joint retrain (user decision in amtr-d4's session, 2026-12-05; text `paper/osf/registration_8.md`, b5e1189; NOTHING below runs before the user files it on OSF and amtr-d4 confirms the filing).** **FILED on OSF by the user: `5hjav`, 2026-12-05 05:45:59 UTC, anchor 01b5029 (contains a3efce7), PLAN sha256 cf834bfa…733b, body = b5e1189, verified by amtr-d4; no lessjoint2 result existed; link https://osf.io/5hjav/overview?view_only=8cac66e56ccb442d9b5386e4a77b698b. Tasks inserted 11:18 IST (training started on the GPU); the LESS CPU evals placed first in the CPU queue (user priority LESS, relayed by amtr-d4), ahead of registration 6 at 0.6B and the KVzip budget pairs.** Code: `v2_step2_joint.py` opt-in options (ef0254c; defaults unchanged; smoke on TRAIN / VAL books in /tmp passed).
    - **Second CPU lane (user decision, confirmed directly in this session, 2026-12-05 ~11:40 IST):** a second scheduler (`results/sched_lane2`, started 11:38) runs, beside the main CPU queue, the layer-local LESS holdout evals, then registration 6 at 0.6B (§3 smoke + 25 / 35 / 50%, §2 shift), then the four joint LESS evals as soon as `joint_v2r2_lessjoint2_razor15_B3.json` exists. Commands and env unchanged (CPU fp32). The main-queue copies skip via claim files in `results/sched_lane2/claims/`. At most 2 CPU evals + 1 GPU job.
    - **Third CPU lane (user decision, confirmed directly in this session, 2026-12-07 ~15:55 IST; an exception to the 2-CPU-eval limit):** the GPU sits idle after the joint LESS retrain, and the 0.6B evals must stay on CPU fp32 (registrations 2 and 6), while the two running CPU evals used ~3.3 of 10 cores. A third scheduler (`results/sched_lane3`, started 15:57) runs the holdout KVzip 10% pair (`holdout_kvzip_f10_syn`, then `_pg19`), log `results/sched/holdout_l3.log`. Commands and env unchanged (CPU fp32). The main-queue copies skip via claim files in `results/sched_lane3/claims/`. The main queue keeps the KVzip 5% pair.
    - Training, Mac GPU (MPS, fp32), task `r8_lessj2_train`, run directly (no `train_task.sh`, no plateau rule):
      `python3 -u scripts/v2_step2_joint.py --arm less --selector razor --frac 0.15 --tag v2r2_lessjoint2_razor15 --lr 1e-3 --lr_schedule step --halve_every 640 --steps 2560 --eval_every 25 --save_optimizer --early_stop_step 200 --early_stop_frac 0.10 --resume`
      Everything else as `v2r2_lessjoint_razor15`: seed 0 (same init), 128 PG-19 train books drawn with replacement by the seeded generator, the same 2 val books and 512 fixed val positions, 512 KL positions per step, L 8192 / P 7168, n_sink 4, `razor_heads_Qwen3-0.6B-Base_ind9.json`, comp token dropped, RazorWindow shrink 4. ≈ 72 s per step → ≈ 2.2 days.
    - Early stop: exit 4 at step 200 if val KL > 0.9 × the run's own step-0 val KL. The arm is then reported as "did not train" (KL curve only): its evals are blocked and nothing is retuned. The layer-local holdout evals still run.
    - Resume restores Adam and the lr schedule from `results/phase2/params/v2r2_lessjoint2_razor15_ckpt_opt.pt` (logged RESTORED / RESTARTED). Watchdog and calibration check rule as above.
    - Evals, Mac CPU fp32 (`AMTR_DEVICE=cpu`, 6 threads), placed in the CPU queue before the holdout KVzip budget pairs:
      - VAL, joint (after training): `r8_lessj2_ev_pg19_val` (`--method razor --razor_frac 0.1 --frac 0.15 --plugin less --params_tag v2r2_lessjoint2_razor15 --tasks pg19_val --seed 0 --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 --name v2r2_lessjoint2_razor_f15_pg19_val`) and `r8_lessj2_ev_syn` (same with `--tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn --seed 1`, name `v2r2_lessjoint2_razor_f15_syn`), exactly the earlier LESS VAL arguments.
      - Fresh holdout (registration 2 §5 data, the holdout arms' arguments with `--plugin less`), for BOTH arms `<a>` ∈ {`lesslocal` (`v2r2_lesslocal_razor15`, after the filing), `lessjoint2` (`v2r2_lessjoint2_razor15`, after its training)}: `r8_h_<a>_syn` (`--method razor --razor_frac 0.1 --frac 0.15 --plugin less --params_tag <tag> --tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn --seed 9 --n 100 --L 8192 --W 256 --n_sink 4 --key_W 256 --name holdout_<a>_f15_syn`) and `r8_h_<a>_pg19` (`--tasks pg19_holdout --seed 0 --n 50 --n_docs 50`, name `holdout_<a>_f15_pg19`).
      - CPU time ≈ 0.6 h (VAL, joint) + ≈ 2.5 h per arm on the holdout (from the layer-local VAL speed: ≈ 12.7 s per synthetic example, ≈ 19 s per PG-19 doc).
    - Report (reported, no pass / fail): `reg2_less_report.py` extended. VAL and holdout key-NLL (paired bootstrap over documents, 10k) and EM per task, for the retrained joint arm vs layer-local, Razor (`tune_razor_razor_frac0.1_pg19val` / `holdout_razor_f15_*`) and CalKV (`v2nostate_razor_f15_*` / `holdout_razornostate_f15_*`). The earlier joint arm is kept, labelled "did not train".
    - **Results (2026-12-07; reported, no pass / fail; `results/v2/reg8_less_report.json`, key-token NLL, paired bootstrap over documents, 10k, seed 0; difference = first arm minus second, negative = lower / better NLL for the first arm).** Training: val KL 0.1054 (step 0) → 0.0873 (step 200, early stop passed, −17.1%) → 0.0673 final (−36.2% vs step 0, −24.2% vs CalKV step 0 0.0888); end check sent to amtr-d4 and verified before any eval (2e830f0). VAL (18 docs): joint2 1.448 vs Razor 2.269, layer-local 1.730, CalKV 1.354; gain over Razor +0.822 [+0.590, +1.080]; joint2 − layer-local −0.282 [−0.412, −0.156]; joint2 − CalKV +0.093 [+0.007, +0.193]. Holdout (48 docs): joint2 1.642 vs Razor 2.516, layer-local 1.983, CalKV 1.595; gain over Razor: joint2 +0.874 [+0.756, +0.998], layer-local +0.533 [+0.426, +0.638], CalKV +0.921 [+0.796, +1.055]; joint2 − layer-local −0.341 [−0.425, −0.257]; joint2 − CalKV +0.047 [−0.012, +0.107]. Holdout synthetic EM (seed 9, n 100), joint2 / layer-local / CalKV / Razor: multiturn 0.775 / 0.8325 / 0.81 / 0.68, niah_multivalue 0.605 / 0.6325 / 0.615 / 0.55, vartrack 0.115 / 0.085 / 0.1175 / 0.0825. Records: e89d8e6, a70135c, 9dc937e, 6e8a44b.
- **RULER @8K on Qwen3-8B (Modal):** full, Razor ± CalKV @25%, CAKE ± CalKV @10% (reusing `8b_calkv25`, `8b_cakecalkv10`); n = 100 per task (official generators, seed 42); same rule as RULER @16K. ≈ $8.
  - Execution (2026-12-01): data `data/ruler8k_n100` (13 × 100, all prompts < 8,192 tokens); `modal_dec.ruler(arm, n, budget, 8192)`, names `ruler8k_n100_<arm>`. The full arm ran on account A's leftover credit (~$1.5). Razor ± CalKV and CAKE ± CalKV were launched on account B at ~10:19 IST (1.2 h cap each), together with B's December groups `r25_32k` (32K calibration + test) and `xfer32b`. The B app was redeployed from the current code before launching. Base arms stay in `results/ruler/blinded/` until their CalKV arm is committed.
  - Razor pair: superior, +1.21 [+0.85, +1.60] (91.78 vs 90.57; full 94.01); **FINAL** (user-confirmed directly in this session, ~11:14 IST). CAKE pair: superior, +1.83 [+1.08, +2.60] (68.88 vs 67.05); **FINAL** (user-confirmed directly in this session, ~12:04 IST); the first call hit its cap at 11/13 tasks, and a resumed call ran qa_1 / qa_2.
- **Release plan (user decision, confirmed directly in this session, 2026-12-01 ~10:49 IST):** paper v1 goes public in December with the **fresh holdout** (below) and **December item 2 (speed / memory, spec as written)** run in December on account B (overage paid by the user). Llama-3.1-8B, LongBench, M3a at 8B and registration 3 (Gu et al.) run on the January credits for a public v2.
- **Release plan, revised (user decision, confirmed directly in this session, 2026-12-01 ~10:56 IST; supersedes the line above; same as the user's choice in amtr-07's session):** December (account B, user-paid overage): the fresh holdout (0.6B + query shift n = 100; 8B), December item 2 (speed / memory), **M3a LoRA at 8B** and **Llama-3.1-8B** (needs the user's HF access). January: LongBench and registration 3 (Gu et al.). Account B's stop-and-ask limit is raised from $75 to **$90**.
- **0.6B holdout device (user decision, same time):** the 0.6B holdout evaluations run on the **Mac CPU in fp32**, as registration 2's convention states (not on Modal). Measured CPU cost ≈ 140 h on the single CPU lane (KVzip ≈ 120 s / example ≈ 87 h of it).
- **Fresh holdout (headline tests).**
  - Data: PG-19's official VALIDATION split (50 books, never downloaded; topped up from train shards ≥ 1 if fewer than 50 are ≥ 8K) and new synthetic seeds, n = 100 per task.
  - 0.6B on Modal (≈ $5): Razor ± CalKV @15 / 25%, CAKE ± CalKV @5 / 10%, KVzip at those budgets, StreamingLLM floors, full; query-shift n = 100 (+$2).
  - 8B (≈ $10): Razor ± CalKV @25%, CAKE ± CalKV @10%, floors, full.
  - Same decision rule.
- **Fresh holdout: exact specification (fixed 2026-12-01 ~11:09 IST, before any holdout number; implements registration 2 Section 5):**
  - Data:
    - PG-19's official validation split (`emozilla/pg19`, `data/validation-00000-of-00001-0f92e2337f79aeac.parquet` → `data/pg19/validation.parquet`, 50 books). All 50 reach 8,192 tokens after the 3,000-char header skip, so no top-up is needed. No title overlaps `test.parquet` or `train0.parquet`.
    - Task `pg19_holdout`: docs 0–49, key_W 256, P = 7,168.
    - Synthetic: niah_single, niah_multikey, niah_multivalue, vartrack, cwe, multiturn at **seed 9** (example seeds = task offset + 9000 + i, i < 100; never used before), **n = 100 per task**. Query shift: mtq, mtq_agnostic, seed 9, n = 100.
  - Existing calibrations unchanged: 0.6B `v2nostate_razor15`, `v2nostate_razor25`, `v2nostate_cake5`, `v2nostate_cake10`; 8B `8b_calkv25`, `8b_cakecalkv10`.
  - 0.6B (Mac CPU, fp32, 6 threads). Each arm runs as two files, `holdout_<arm>_syn` (seed 9) and `holdout_<arm>_pg19` (seed 0, 50 docs):
    - Ours: `razornostate_f15`, `razornostate_f25`, `cakenostate_f5`, `cakenostate_f10`.
    - Bases: `razor_f15`, `razor_f25` (razor_frac 0.1); `cake_f5`, `cake_f10` (τ1 2, τ2 1.5).
    - Ceiling `full`. Floors `streaming_f15`, `streaming_f25`, `streaming_f5`, `streaming_f10`. Reported `kvzip_f15`, `kvzip_f25`, `kvzip_f5`, `kvzip_f10`.
    - Query shift (`holdoutqs_<arm>`, mtq + mtq_agnostic): `razornostate_f15`, `razor_f15`, `kvzip_f15` (multiturn comes from the main synthetic files).
  - 8B (account B, CUDA bf16 + fp32 attention statistics, as all 8B tests): `holdout8b_<arm>_syn` / `_pg19` for `razornostate_f25`, `razor_f25`, `cakenostate_f10`, `cake_f10`, `full`, `streaming_f25`, `streaming_f10`.
  - **Deciding (common TEST rule):** 0.6B Razor + CalKV vs Razor @15% and @25%, CAKE + CalKV vs CAKE @5% and @10%; 8B Razor + CalKV vs Razor @25%, CAKE + CalKV vs CAKE @10%.
    - Deciding EM tasks: the ceiling / floor rule applied to ALL six synthetic tasks (`v2_test_decide.py --tasks <all six> --pg19_task pg19_holdout`, files joined with '+'). Full EM ≥ 0.8, and the same-budget StreamingLLM floor below full with bootstrap lower bound > 0.
    - PG-19 holdout key-NLL always decides. Paired bootstrap 10k.
  - Reported: KVzip at the same budgets; query-shift contrasts Razor + CalKV vs Razor and vs KVzip @15%.
    - **0.6B KVzip budget rows complete (2026-12-08; `scripts/holdout_kvzip_report.py` → `results/v2/holdout_kvzip_report.json`; means only, no contrast registered).** Key-token NLL (48 books) KVzip / ours (+ CalKV) / base: 5% 3.180 / 3.651 / 3.865; 10% 1.633 / 3.044 / 3.298; 15% 1.281 / 1.595 / 2.516; 25% 1.035 / 1.266 / 1.682 (full 0.699). Mean EM over the six synthetic tasks (seed 9, n 100) KVzip / ours / base: 5% 0.043 / 0.194 / 0.106; 10% 0.409 / 0.349 / 0.263; 15% 0.539 / 0.589 / 0.547; 25% 0.630 / 0.607 / 0.570 (full 0.699). KVzip has the lowest key NLL of all compressed arms at every budget; on EM it trails our arm at 5% and 15% and leads at 10% and 25% (mostly niah_multikey at 10%, vartrack at 25%). Records: f25 ff49864 / 9b75dbf, f5 6090131 / ca60f11, f10 8272315 / dfa1600 (lane 3); f15 earlier. Correction (amtr-d4, 2026-12-08): the message of 6090131 calls `sweep_kvzip_f5` the "5% VAL sweep"; it is the test-set sweep (seed 0, test books), as the paper cites it.
  - **8B results (FINAL, user-confirmed directly in this session ~12:02 IST):** Razor + CalKV vs Razor @25% PASS, key-NLL +0.260 [0.192, 0.333], EM +0.004 [−0.001, 0.009]; CAKE + CalKV vs CAKE @10% PASS, key-NLL +0.146 [0.100, 0.195], EM +0.004 [−0.001, 0.009] (deciding EM tasks niah_single / multikey / multivalue / multiturn; 49 docs with key tokens). Commit order: ours ca4b2d4 → bases 1f7c766 → decisions dc6ee4f.
  - Blinding and order: on the Mac all of OUR holdout arms run first and are committed by a scheduler task before any base, floor, ceiling or KVzip arm starts. On Modal, base arms land in `results/eval/blinded/` until ours are committed. The holdout tasks are appended after the registration-2 evals, so those keep priority whenever they are ready.
- **Second family:** Llama-3.1-8B base, 8K (Razor heads re-identified with the fixed 10% fraction; Razor ± CalKV @25%, CAKE ± CalKV @10%, KVzip; ≈ $10), and Llama-3.2-1B on the Mac. Needs the user's HF access to the gated models.
- **Llama-3.1-8B: exact specification (fixed 2026-12-01 ~11:20 IST, before any Llama number; account B, December, user decision):**
  - Model `meta-llama/Llama-3.1-8B` (base), bf16 + fp32 attention statistics, 8K protocol exactly as the Qwen 8B tests (T8K: 6 synthetic tasks + PG-19 test, n = 20, seed 0; W 256, key_W 256, 4 sinks).
  - Prep (must pass before any calibration):
    - Every task type has exactly one BOS, at position 0. The task builders were fixed to tokenize pieces without special tokens and prepend one BOS for BOS tokenizers; Qwen examples were verified byte-identical.
    - Razor heads re-identified with the fixed 10% fraction (`razor_heads_Llama-3.1-8B_ind9.json`).
    - Full attention solves VAL niah_single + multiturn (seed 1, n 4, EM ≥ 0.75).
  - Calibrations (F1 recipe, 200 + plateau, cap 300, 2-step probe first): `llama8b_calkv25` (Razor @25%), `llama8b_cakecalkv10` (CAKE @10%, τ1 2, τ2 1.5).
  - TEST arms:
    - Ours: `llama8b_calkv_f25`, `llama8b_cakecalkv_f10`.
    - Bases: `llama8b_razor_f25`, `llama8b_cake_f10`; ceiling `llama8b_full`; floors `llama8b_streaming_f25`, `llama8b_streaming_f10`; reported `llama8b_kvzip_f25`, `llama8b_kvzip_f10`.
  - **Deciding (rule (a))**: CalKV vs its base at each budget, the common TEST rule (`v2_test_decide.py --model Llama-3.1-8B`).
  - Blinding: base / floor / ceiling / KVzip files copied back into `results/eval/blinded/` until ours are committed.
  - **Blinding note:** at ~12:11 IST, while diagnosing a stale heartbeat, log tails displayed the task scores of the base group's last eval (KVzip @10%, reported only, not a deciding base) and of our CAKE + CalKV run, before our Llama TEST JSONs were committed. Every arm had already finished; no settings changed. Ours were committed (5e8994e) before any base file was opened.
- **Llama-3.2-1B on the Mac: exact specification (fixed 2026-12-01 ~11:31 IST, before any Llama-1B number; access to Meta's 3.2 models confirmed via the Modal secret, weights downloaded locally with the user's own `hf` login):**
  - `meta-llama/Llama-3.2-1B` base, fp32 (calibration on MPS, TEST evals on CPU, as the 0.6B convention), 8K protocol as T8K (6 synthetic tasks + PG-19 test, n = 20, seed 0).
  - **Device change (user decision, confirmed directly in this session, 2026-12-05 ~00:08 IST; before any Llama-1B TEST number):** all seven Llama-1B TEST evals (ours, bases, ceiling, floors) run on the Mac GPU (MPS, fp32) instead of the CPU, in parallel with the 0.6B CPU queue. Registration 2 names no device for Llama-1B. All arms share the device, so every pair is like for like. Order unchanged: our two arms, then the scheduler commit, then the five other arms. The 0.6B evals stay on CPU fp32, as registrations 2 and 6 require.
  - **Decisions FINAL (user confirmed directly in this session, 2026-12-05 ~11:40 IST; common TEST rule; ours committed first, 809e89b; all arms MPS fp32; deciding tasks niah_single, niah_multikey, multiturn + PG-19 key NLL, 20 docs):** Razor + CalKV vs Razor 25% PASS, key +0.349 [+0.267, +0.434], EM +0.004 [0.000, +0.013]; CAKE + CalKV vs CAKE 10% PASS, key +0.176 [+0.095, +0.250], EM +0.013 [−0.013, +0.050].
  - Prep gate (`scripts/llama1b_prep.sh`, before any calibration):
    - one BOS at position 0 in every task type (already passed locally with the tokenizer);
    - Razor heads re-identified at 10%;
    - full-attention VAL needle sanity (EM ≥ 0.75);
    - 2-step probes of both calibrations (peak memory).
  - Calibrations (F1 recipe, 200 + plateau): `llama1b_calkv25` (Razor @25%), `llama1b_cakecalkv10` (CAKE @10%).
  - TEST arms:
    - Ours: `llama1b_calkv_f25`, `llama1b_cakecalkv_f10`, committed by a scheduler task before any base arm runs.
    - Bases: `llama1b_razor_f25`, `llama1b_cake_f10`; ceiling `llama1b_full`; floors `llama1b_streaming_f25`, `llama1b_streaming_f10`.
    - KVzip is not run at 1B (amtr-07's list; ~10 CPU-h); add it only if the user asks.
  - **Deciding (rule (a))**: CalKV vs its base at each budget, common TEST rule.
  - Queue (user decision, confirmed directly in this session, 2026-12-01 ~11:55 IST): moved earlier. Mac GPU: prep + both calibrations right before LESS layer-local. Mac CPU: TEST evals right after the 0.6B holdout's deciding pairs, floors and ceiling and before its KVzip arms (incl. the query-shift KVzip arm). Target ≈ Dec 5–6; LESS layer-local and the holdout's KVzip numbers slip ~1–2 days (accepted). No KVzip at 1B.
- **Decision rules added by the user (confirmed directly in this session, 2026-11-30 ~23:55 IST; as in registration_2.md, before any Llama / LongBench number):**
  - (a) Llama-3.1-8B and Llama-3.2-1B: CalKV vs its base is DECIDING by the common TEST rule.
  - (b) LongBench: the RULER-style rule on the six-dataset average (non-inferior if the lower 95% bound > −2 points; superior if > 0).
- **LongBench + competitors.**
  - LongBench EN-QA (6 datasets × 100) on Qwen3-8B chat (non-thinking), with CalKV calibrated on that model (Razor @25%, CAKE @10%); ≈ $16–20.
  - Attention Matching (official code) and SnapKV + VECTOR (ported) at 0.6B on VAL, then the fresh holdout. IndexMem and Residual-Mass Accounting: no public code / a different setting, so cited only.
  - **LongBench SKIPPED for now (user decision, confirmed directly in this session, 2026-12-01 ~17:25 IST; decided first in amtr-07's session ~17:10 IST): budget.** Registered (registration 2 §7) but not run; disclosed in App. B as registered but not run (paper commit c7c91db). Nothing is built or run. Running it later would be a new decision.
  - **Attention Matching and SnapKV + VECTOR (registration 2 §8) SKIPPED (user decision, confirmed directly in this session, 2026-12-01 ~17:30 IST; decided first in amtr-07's session ~17:20 IST).** Registered but not run; disclosed in App. B as registered but not run, alongside LongBench. Nothing was built and nothing runs. The frozen list is otherwise unchanged.

- **Execution, registration-2 Mac arms (implementation details fixed 2026-12-01 ~00:40 IST, before any registration-2 number; all within the filed text):**
  - Code: `amtr/nostate_variants.py` (M2b `LearnedConstComp`, M3b `StatFreeComp`), `amtr/lora.py` (M3a `DecodeLoRA`), `v2_step2_joint.py --arm nostate_learnedconst | nostate_statfree | lora`, `--hidden`; `eval_suite.py --ns_variant`, `--ns_hidden`, `--plugin lora`. Unit-tested on CPU: M2b fed this document's own statistics reproduces CalKV exactly; per-layer params CalKV 1,024,856, width-32 199,952, M2b 1,026,912, M3b 480,088, LoRA r100 1,024,000.
  - M2b: (n, k̄, v̄) are learned per-KV-head constants, initialised from the per-head means over the first 16 PG-19 TRAIN books under Razor @15% (the M2a constants); which heads evict anything still follows the real mask.
  - M3b: contribution net on q̂ only (ô_E = net(q̂); its output bias starts at the training-book mean v̄); share λ = σ(LSE_X − c_h), c_h a learned per-query-head constant initialised at log(mean n).
  - M3a: LoRA (A random, B zero) on q / k / v / o of all 28 layers, applied ONLY at decode positions [P, N) and only while the compression hooks are installed. The prompt prefill stays exact, as for CalKV, so the adapter cannot move document content into the kept window. Same kept KV as Razor + CalKV (Razor's window − 1, no compensation token).
  - M4: the 200-step checkpoints are copied to new tags `v2nostate_razor15_600` / `v2s2b_razor15_600` (verified identical; the canonical 200-step parameters are never touched) and resumed to step 600. The standard resume replays the data order and a 600-step cosine (LR 2.25e-4 at step 200); Adam restarts.
  - Reference rows: base Razor @15% pg19_val per-document rows = `tune_razor_razor_frac0.1_pg19val` (CPU, 20 docs, seed 0); CalKV = `v2nostate_razor_f15_*`. Evals on CPU, same arguments as the CalKV VAL evals.
  - Idea 2 (i) LESS, our reimplementation from the paper (`amtr/less.py`; the unlicensed repo is not used): kernels φ(q) = |σ(σ(qW1)W2)|, ψ(k) = |s2·σ(s1·σ(kW1)W2)W3| (σ = GELU, R' = 512, R = 8, dropout 0.3, scalars s1 / s2 initialised at 1e-4, no biases); state H = Σψ(k)ᵀv, z = Σψ(k) over the evicted prompt set, stored in bf16; readout is the paper's formula (unit-tested to 2e-7). Choices where the paper is silent: φ per query head, ψ and the state per KV head (GQA); post-RoPE q / k. Memory: H = 4 bf16 tokens per KV head (R = 8, as in the paper), paid from Razor's window (Razor @15%, window − 4, no compensation token) in BOTH arms. 1,671,696 params / layer.
    - Layer-local AS PUBLISHED (`scripts/less_local.py`): each layer fitted on the exact model's inputs; loss = MSE between o_proj(LESS output) and o_proj(exact attention output) at the decode positions; Adam 1e-3 halved every 10 epochs, 40 epochs, batch 2 (2,560 steps) over the same 128 PG-19 train books.
    - Joint: `v2_step2_joint.py --arm less` (our recipe: KL, Adam 3e-4 cosine, 200 + plateau).
  - Idea 2 (ii) sequential layer-local (`phase2_layer.py --sequential`, tag `lc8k_seq`): the lc8k B3 recipe (300 steps, 16 train books, head_groups 2, lr_rest 2e-2), layers fitted in increasing order 8, 12, 14, 24, 25, 26. Each layer is captured with the earlier layers folded by this run's banks (window + bank at every position, as in the joint student); its target is its own exact attention on those inputs. Layer 8 has no earlier layer, so its sequential fit IS the layer-local fit (`lc8k_L8_B3` copied). VAL evals (pg19_val + synthetic, bf16 bank, six layers) of `lc8k_seq`, `lc8k` and `lc8k_joint` all rerun under the current code.
  - **M3b corrected (M3b-c): CANCELLED, NOT RUN (user decision, directly in this session, ~22:05 IST: "keep the queue frozen and dont run m3b now").** The spec below was recorded minutes earlier (b8a0f6b) and is kept only as a record. No code was changed, no task was queued, and the queue stays frozen. Original entry: (user decision ~22:00 IST; POST-HOC: decided after the first M3b's result was read; recorded before any M3b-c number).
    - Why: the first M3b's share constant c_h stayed at its init log(mean n) = 8.86 (max |dc| <= 0.027 at Adam lr 3e-4 over 200 steps). That init ignores the summary's query score, so the gate overweighted the mean-value token: step-0 val KL 1.08, final 0.2005 vs Razor 0.0888.
    - Change 1 (init): c_h = the 16-TRAIN-book mean of CalKV's gate field without its learned part, log n + s̄, with s̄ = scale·q_r·k̄ averaged over the decode positions [P, N) of each book (its own k̄), per query head. Exact passes; no trained parameter.
    - Change 2 (step size): c in its own Adam group at lr 1e-2 (cosine as the rest); every other parameter at 3e-4 as registered.
    - Everything else is identical to the first M3b: architecture (contribution net on q̂ only, b2 = training-book mean v̄; λ = σ(LSE_X − c_h); λ = 1 on heads that evict nothing), data, seed, 200 steps + the plateau rule (`train_task.sh`), VAL evals (pg19_val seed 0, synthetic seed 1), the share reading rule.
    - Tag `v2r2_m3bc_razor15`; evals `v2r2_m3bc_razor_f15_{pg19_val,syn}`; report `reg2_m3bc_report.json`.
    - The first M3b stays reported. M3b-c is labelled as a post-hoc correction in the paper.
    - Queue: LAST on the GPU (after LESS local): a 2-step probe, then training, then the two CPU evals.
  - Queue: main scheduler, behind G2 (ii). One strict smoke task (`scripts/reg2_smoke.sh`: the M1 / M2a smoke, 2-step training probes for every arm incl. the M4 resumes, eval smokes incl. a LoRA-active check and the budget) gates every registration-2 task. GPU order: M2b, M3b, M3a, width 32, M4 CalKV, M4 bank, LESS joint, sequential layer-local, LESS layer-local; CPU: M1 / M2a (`stats_control.py`), then each arm's pg19_val + synthetic evals.
  - Smoke gate PASSED (2026-12-01 07:32 IST). Run 1 (06:35–06:53) passed M1 / M2a (own pass = CPU VAL rows to 1e-4) and the M2b / M3b / M3a / width-32 probes. Its M4 probes lacked `--resume` and trained from scratch (killed at 07:13, ~20 GPU-min lost). Run 2 passed the M4 probes (resume at step 200; val KL 0.0592 matches the 200-step curve), LESS joint / layer-local, sequential (layer 12 captured with layer 8 folded) and all eval smokes (LoRA active; kept KV ≤ 15%; LESS kept KV = CalKV's).
  - **M1 / M2a result (VAL, 2026-12-01 09:31, reported):** shuffled statistics keep 92.2% [88.0, 96.4] of CalKV's key-NLL gain over Razor (0.915 [0.675, 1.169]); constant 90.8% [85.7, 95.0]. Own statistics are still better than both (+0.071 [0.028, 0.118] and +0.085 [0.042, 0.131]). The own pass reproduces the existing VAL rows exactly. Reading: **scenario B** (`results/v2/reg2_m1m2a_report.json`).
  - **Follow-up triggered (registered: one calibration trained with shuffled statistics); design fixed 2026-12-01 ~10:45 IST, before any number, agreed with amtr-07:**
    - Training: `v2_step2_joint --arm nostate_shufstats` (tag `v2r2_shuf_razor15`), same recipe (200 + plateau). Each train book's (n, k̄, v̄) is replaced by another train book's, from exact precomputed passes, via a fixed cyclic-shift derangement over the 128 books (shift drawn with seed 0, recorded in the log and `results/phase2/params/v2r2_shuf_razor15_bookstats.pt`). The 2 val books swap likewise for the val KL. The train / val KL curves are recorded (`joint_v2r2_shuf_razor15_B3.json`).
    - Eval on VAL (`stats_control.py --params_tag v2r2_shuf_razor15 --arms own,shuffle`): with M1-shuffled statistics (primary) and with own statistics, both against CalKV own / own.
    - Reported in one table with M2b (learned constants) and M3b (stat-free) once they land, to separate "real but wrong document" from "no document at all".
    - Queue: own smoke gate (`scripts/reg2_shuf_smoke.sh`), right after width 32, before M4.
  - Measured cost: LESS layer-local as published (40 epochs = 2,560 steps) runs 29.9 s/step on the Mac, ≈ 21 GPU-h; queued last. User decision (directly in this session, 2026-12-01 ~10:12 IST): keep it on the Mac, as published, not shortened.

**Registration 4 (user decision, confirmed directly in this session, 2026-12-01 ~12:22 IST; text `paper/osf/registration_4.md`). FILED on OSF by the user: `xkef2`, 2026-12-01 07:03:45 UTC, anchor commit efc0a84 (07:02:15 UTC), PLAN sha256 ef80f6be…5b38e0c, verified by amtr-07; no KVzip + CalKV query-shift result existed at filing; link https://osf.io/xkef2/overview?view_only=05eb062ff329445db8d706c835c6c0e6. Queued ~12:50 IST.** KVzip + CalKV @15% on the query-shift tasks (reported, no pass / fail).
- Qwen3-0.6B-Base, `v2nostate_kvzip15` unchanged, eval-only, CPU fp32 (6 threads), arguments exactly as `testD_kvzip_f15` plus `--plugin nostate --params_tag v2nostate_kvzip15`:
  - test set: `testD_kvzipnostate_f15` (multiturn, mtq, mtq_agnostic; seed 0, n 20);
  - fresh holdout: `holdoutqs_kvzipnostate_f15` (mtq, mtq_agnostic, multiturn; seed 9, n 100).
- Contrasts (paired bootstrap over examples, 10k): vs KVzip (`testD_kvzip_f15`, `holdoutqs_kvzip_f15` + `holdout_kvzip_f15_syn` multiturn) and vs Razor + CalKV (`testD_razornostate_f15`, `holdoutqs_razornostate_f15` + `holdout_razornostate_f15_syn` multiturn). Main: mtq_agnostic, per-turn EM.
- Ours first: the test-set competitor files already exist (read), so our file is committed before the contrasts are computed. On the holdout, our run is queued before `hqs_kvzip_f15`.
- Queue: Mac CPU, right after the Llama-1B TEST evals and before the holdout's KVzip arms. ≈ 3 CPU-h (test set) + ≈ 15 CPU-h (holdout, 300 examples at ~176 s each).
- **Results (reported; `scripts/reg4_report.py` → `results/v2/reg4_report.json`; ours committed before each contrast: test 1bada2f, holdout 95a0af8).** Overall EM gain of KVzip + CalKV, paired bootstrap over examples (10k):
  - Test set (n 20) vs KVzip: mtq_agnostic 0.900 vs 0.237, +0.662 [+0.550, +0.775]; mtq +0.475 [+0.400, +0.550]; multiturn +0.350 [+0.250, +0.463].
  - Test set vs Razor + CalKV: mtq_agnostic 0.900 vs 0.750, +0.150 [+0.062, +0.237]; mtq +0.188 [+0.125, +0.250]; multiturn +0.050 [−0.013, +0.113].
  - Holdout (n 100) vs Razor + CalKV: mtq_agnostic 0.917 vs 0.795, +0.122 [+0.090, +0.155]; mtq +0.145 [+0.110, +0.180]; multiturn 0.943 vs 0.810, +0.133 [+0.100, +0.168].
  - Holdout vs KVzip: mtq_agnostic 0.917 vs 0.268, +0.650 [+0.603, +0.698]; mtq 0.953 vs 0.575, +0.378 [+0.330, +0.422]; multiturn when `holdout_kvzip_f15_syn` lands. Per-turn EM gains are in the JSON.

**Registration 3: Gu et al. 2026 gated eviction (IndexMem++, arXiv 2611.07605) at 8B (user decision confirmed directly in this session, 2026-12-01 ~00:00 IST; reported, not deciding; held until amtr-07 confirms the registration-3 filing).**
- Their released Qwen3-8B gate and code (github.com/Chooovy/IndexMem, Apache-2.0; separate Modal image: transformers 4.57.3, torch 2.8, Triton, FlashAttention), run in THEIR protocol: decode-time eviction and their sink / window / budget / centroid settings.
- Data: OUR RULER 8K (official generators, seed 42, 13 tasks × 100) at 75% compression (25% kept).
- Reported side by side with the registration-2 RULER 8K pairs, stating the protocol and memory-accounting differences, and quoting their published 90.14 / full 93.86. ≈ $4–5 (January B competitor line).

**Registration 5 (user decision, confirmed directly in this session, 2026-12-01 ~13:05 IST; text `paper/osf/registration_5.md`, e80f4ad; exact runs written here once the text is final (three fixes sent to amtr-07 before filing); code prep allowed now; NO result-producing run before the OSF filing is confirmed).** Four reported tests:
- **FILED on OSF by the user:** `zcb89`, 2026-12-01 07:58:42 UTC, anchor commit 799343b (07:48:46 UTC; 375ae49 and 554e68f are ancestors), PLAN sha256 452c674e…a798, verified by amtr-07; no registration-5 result existed at filing; link https://osf.io/zcb89/overview?view_only=3bd23771a7ee403d933ca5aa6b0a2c8d. **Still under the Modal hold:** nothing runs until the user says "start" in this session.
- §2: 8B M1 + M2a on TEST, Razor 25% (main) and CAKE 10%.
- §3: kept vs evicted evidence; 8B Razor 25 / CAKE 10, 0.6B Razor 15 / CAKE 10.
- §4: CalKV + LoRA (r41) stacked at 8B Razor 25%, VAL then TEST, plus M3a LoRA alone on TEST.
- §5: batch sweep {1, 4, 16, 32} × {16K, 32K} × 7 arms, with the skip-protected readout, a batched layout, the KV-release fix, median of 3 runs, and fp32 parity per changed path.
- Estimated ≈ $16–17 on B.
- **Exact runs (written ~13:07 IST against the final text, 554e68f; NO result-producing run before the OSF filing is confirmed):**
  - **§2 statistics controls on TEST (Modal B, CUDA bf16, eval-only):**
    - Runs: `stats_control.py --config razor25_8b --test --arms own,shuffle,const` (CalKV `8b_calkv25`) and `--config cake10_8b --test` (new config; `8b_cakecalkv10`, CAKE τ1 2, τ2 1.5, 10%).
    - Data: TEST = PG-19 test docs 0–19 (task `pg19`, seed 0) + the 6 synthetic tasks at seed 0, n 20 (= T8K).
    - Variants: M1 = cyclic-shift derangement within each task (as registration 2); M2a = means over the same 16 PG-19 train books.
    - Parity: the own pass must reproduce `8b_calkv_f25` / `8b_cakecalkv_f10` (same device class).
    - Shares vs the bases `8b_razor_f25` / `8b_cake_f10`, paired bootstrap over docs (10k), registration 2's reading.
    - Files: `results/eval/Qwen3-8B-Base_statsctl_{razor25_8b,cake10_8b}_{own,shuffle,const}_<task>_test.json`; report `results/v2/reg5_m1m2a_8b_test.json`.
  - **§3 kept vs evicted evidence (new `scripts/evidence_split.py`):**
    - Per TEST doc (PG-19 test docs 0–19, 8K, P = 7,168): the cached key-token mask (`keytok_<model>_pg19_L8192_W256_doc<i>.pt`, key_W 256) and the method's keep mask (Razor static; CAKE per document via `SelectAllocation.prepare`).
    - m_t: one full-model pass capturing, at each key token's predicting query, every layer's and query head's attention over prompt positions [4, P), reduced on the fly to the mass on that KV head's kept positions over the total mass.
    - Per-token NLL under base and base + CalKV (the eval_suite paths).
    - Terciles of m_t: boundaries fixed on all key tokens of the setting. Mean gain per tercile; top − bottom with a bootstrap over documents (10k). Spearman ρ(m_t, gain); mean m_t per method.
    - Settings: 8B Razor 25% (`8b_calkv25`) and CAKE 10% (`8b_cakecalkv10`) on Modal B in CUDA bf16; 0.6B Razor 15% (`v2nostate_razor15`) and CAKE 10% (`v2nostate_cake10`) on Modal B CPU containers in fp32 (registration 2's 0.6B convention).
    - Output: `results/v2/reg5_evidence_<model>_<setting>.json` (per-token rows + analysis).
  - **§4 stacked (Modal B, 8B, Razor 25%):**
    - Arm: `v2_step2_joint --arm nostate_lora` (new): CalKV banks + DecodeLoRA r41 on q / k / v / o, both trained jointly from fresh init, Razor window − 1, no compensation token. Tag `8b_calkvlora25`; F1 recipe, 200 + plateau (cap 300); 2-step probe first.
    - Evals (`eval_suite --plugin nostate_lora`, new): VAL `8b_calkvlora25_val_{pg19_val,syn}` (pg19_val 20 docs, synthetic seed 1, n 20); TEST `8b_calkvlora_f25` (T8K).
    - LoRA alone on TEST: `8b_lora_f25` (`--plugin lora --lora_rank 41 --params_tag 8b_lora25`).
    - Contrasts (key-NLL, bootstrap over docs 10k), stacked vs CalKV and stacked vs LoRA:
      - VAL: CalKV = `statsctl_razor25_8b_own_pg19_val`, LoRA = `8b_m3a_lora25_val_pg19_val`.
      - TEST: CalKV = `8b_calkv_f25`, LoRA = `8b_lora_f25`.
    - EM on the deciding tasks for all three.
  - **§5 batch sweep (Modal B, 8B bf16):**
    - Batched engine: B different PG-19 VAL docs of length L (46 reach 16K, 39 reach 32K). Each is prefilled exactly and compressed one at a time, its full cache released (KV-release fix, `amtr/decode.py`); then the B sequences decode together.
    - Packed buckets per (layer, KV head); CAKE kept sets padded per head to the batch maximum, padding reported.
    - Skip-protected fused CalKV readout.
    - Arms: full, Razor 25%, Razor + CalKV (fused), CAKE 10%, CAKE + CalKV (fused), Razor-window + LoRA r41 (unmerged / merged).
    - Grid: B ∈ {1, 8, 32} × L ∈ {16K, 32K}.
    - Metrics: median step time over 128 steps after 8 warm-up, median of 3 separate repetitions (fresh engines), throughput B / step time, peak memory above weights, cache held; OOM reported as OOM.
    - fp32 parity before any timing, at 16K vs the simulated evaluation, per changed path: KV release (B = 1), skip-protected readout (B = 1), batched layout (B = 2: each sequence vs its own simulation). Same thresholds as December item 2.

**Modal hold (user instruction, directly in this session, 2026-12-01 ~13:09 IST):** the user now has a paid Modal account. The running 32K calibration + test (`r25_32k`, account B) continues to completion. After it, NO new Modal job starts (registration 5, Gu et al., anything else) until the user says "start"; the plan is unchanged. Code prep continues locally.
- **"start" (user, directly in this session, ~13:48 IST):** registration 5 (and then Gu et al.) run on account **B (satyamrai3362, now a paid account)**, launched AFTER the 32K run finishes so that it is not interrupted by a redeploy. §2 and §4 first (code ready); §3, §5 and Gu et al. as their code / environment is completed and parity-tested. The $90 stop-and-ask stays.
- **~15:05 IST: account B hit its workspace spend limit** ($43.57 metered, $13.47 billed). Modal stopped all B containers; the 32K calibration (`r25_32k`, at step ~100 to 110, checkpoint at 100) waits queued on B until the user raises the limit. Registration 5 moved to **account A** (user decision, directly in this session; A has ≈ $14 left; watcher stops A's `amtr-reg5` app at $41 metered). B's queued registration-5 calls were cancelled and B's `amtr-reg5` app stopped (no duplicates). The needed files were copied B → A (`8b_lora25`, the 8B pg19_val key tokens) plus the 0.6B inputs. Launched on A ~15:05 IST: §2 ×2, §3 8B ×2, §3 0.6B ×2 (CPU, fp32; HF xet disabled for the download), §4. §5 and Gu et al. are not yet coded or set up.
- **Registration 5 on account A: §2, §3 and §4 complete (16:12 IST; all calls returned 0; A idle at $34.61 metered, $4.61 billed).** Records: §2 `reg5_m1m2a_8b_test_{razor25,cake10}.json`; §3 `reg5_evidence_<model>_<setting>.json` (4 settings; 0.6B CAKE 10% 803263c, borderline: CI lower bound +0.0007); §4 `reg5_stack_8b_report.json` (b6104dd; stacked arm committed first, 9157a0d; key-token pass on A reproduces `8b_razor_f25` exactly; calibration plateaued at 200). §5 (batched engine) and registration 3 (Gu et al.) are not coded / set up and have not run; they need budget.

**Registration 5 §5 and registration 3 (Gu et al.) move to Vast.ai (user decision, confirmed directly in this session, 2026-12-01 ~16:55 IST; relayed first by amtr-07). Recorded before any code output or number.**
- **Where and when:** the user's laptop agent runs a second hand-off (`docs/HANDOFF_VAST_REG5S5_GU.md` + `_AGENT.md`) AFTER the 32K results bundle is copied back. GPU: **1× RTX PRO 6000 96GB** (the device of Modal's App. H speed runs, so batch 1 is comparable with Table 13); reuse the 32K instance only if it is that GPU. Estimate ≈ 7–9 GPU-hours, ≈ $8–20.
- **§5 (as filed, unchanged):** Qwen3-8B-Base bf16; arms full / Razor 25% ± CalKV / CAKE 10% ± CalKV / Razor-window + LoRA r41 unmerged and merged; B ∈ {1, 8, 32} × {16K, 32K}; B different VAL docs of the same length, each prefilled exactly and compressed one at a time with its full cache released, then decoded together; CAKE padded per head within the batch (padding reported); OOM reported as OOM; median of 3 separate runs of 128 steps after 8 warm-up; per-step time, throughput, peak above weights, cache held. The fp32 parity gates (KV release B 1, skip-protected readout B 1, batched layout B 2 vs each sequence's simulation) run ON THE VAST GPU before any timing; the script stops if any fails. GPU / driver / CUDA / torch in every JSON. Code is written and unit-tested on the tiny CPU model before the bundle is built.
- **Registration 3 (as filed):** their released gate (`marcusguhao/IndexMem-Qwen3-8B`, `indexmem.pt`) and code (github.com/Chooovy/IndexMem, Apache-2.0, built on NVIDIA KVPress), run unchanged in THEIR RULER protocol (`configs/evaluation/ruler.yaml`: mask mode, thinking off, greedy, cache budget 2048 = 25% of 8K, 4 sinks, window 128, 64 CMP slots, mass head budget, floor 512) on **their model `Qwen/Qwen3-8B`** (the post-trained release the gate was trained for; user decision: the paper states this model difference next to the protocol and memory-accounting differences). Data: OUR RULER 8K (official generators, seed 42, 13 tasks × 100), converted to their loader's column format; their method code is not modified. Their repo commit and the gate's sha256 are pinned in the result JSON. Reported side by side with registration 2 §7; their published 90.14 / 93.86 quoted.
- **Sanity gate for registration 3 (fixed now, NOT a reported result):** before the compressed run, full attention in their harness, same model, on the same 1,300 examples. It must land within **93.86 ± 1.5** points (their published Full-KV, same model and harness; sampling SD ≈ 0.7) on the 13-task average, else the script stops and nothing further runs. Only pass / fail and the value go in the record; it is not quoted as a result.
- **Registration 3 reporting and scoring (user decisions, confirmed directly in this session, ~17:05 IST; proposed by amtr-07). Fixed before any number:**
  - **Comparison = each method's drop from its OWN model's full attention:**
    - Gu et al.: their Qwen3-8B full attention in their harness vs their gate at 25% kept.
    - Ours: Qwen3-8B-Base full (registration 2 §7, `ruler8k_n100_full`) vs our compressed arms.
    - Raw scores are shown too. The sanity run's full-attention score is shown ONLY as the reference row for their model, labelled as the sanity-gate run (this supersedes "not quoted as a result" above for that one row).
    - The paper states the model, protocol and memory-accounting differences.
  - **Scoring:**
    - Primary: the official RULER metric of registration 2 §7 (the same per-task string-match rules, applied by our scorer to their predictions).
    - Their harness's own score is stored in the JSON as well.
    - The sanity gate (93.86 ± 1.5) uses their harness's score, since 93.86 is their number.
  - **Recorded in the JSON:** their prompt formatting (chat template, thinking off) and max_new_tokens per task.
  - **Conversion spot-check before the full run:** 2–3 converted examples per task, printed side by side with our originals (context length in tokens, answer); the run stops on any mismatch.
- **Hand-off #2 built (code prep, no result-producing run):**
  - Docs: `docs/HANDOFF_VAST_REG5S5_GU.md` + `_AGENT.md`; scripts in `handoff/vast_s5gu/`; bundle `amtr_s5gu_bundle.tar.gz` (git-ignored; 442 MB, sha256 171e25064b450c61bf1a39031929bfd5e63a3f38e55acb5fa8c4e39e8483ddde; rebuilt after the first attempt's flash-attn setup failure, see below).
  - §5 code: `amtr/decode_batch.py` (BatchedCompressedKV, SkipCalKV), `scripts/batch_parity.py`, `scripts/speed_batch.py`. Unit-tested on Qwen3-0.6B-Base CPU fp32 (`tests/test_decode_batch.py`, 22 passed): every arm at B = 2 within the December thresholds of its own simulation; B = 1 = the packed engine; skip readout = full readout; no cache view of a full prompt KV; CAKE padding exercised.
  - CPU smoke of both scripts at 4K on 0.6B (25% Razor, since 15% is infeasible at 4K): gate PASS on all 7 arms; timing loop / JSON / resume OK.
  - Gu code: `scripts/gu/{convert_ruler,run_gu,score_gu}.py`, `scripts/reg3_report.py`. Their repo pinned at dbcb3d3779721463303a3aba43925deb8316667f.
  - Local dry run of the conversion (their get_dataframe, unmodified): 1,300 rows, every row equal to our example.
  - **First Vast attempt (~20:15 IST) stopped in setup:** flash-attn 2.8.3's setup.py needs `psutil` under `--no-build-isolation`, and `setup_s5gu.sh` did not install it (laptop agent's report: `handoff/vast_s5gu/SETUP_FAILURE_flash_attn.md`). No experiment stage ran.
  - **Fix (setup only):** `psutil` / `einops` installed first; flash-attn 2.8.3 from its official prebuilt wheel for torch 2.8 / CUDA 12 / ABI / Python (what its setup.py downloads; no source build); their env rebuilt until `kvpress` and `flash_attn` import. Bundle rebuilt.
  - **Second Vast attempt (~21:45 IST) stopped in stage 1** after `full` and `razor` passed: `FailOnRecompileLimitHit`. The skip-protected readout gives layers different head-subset sizes, and one compiled forward is specialised per shape (torch's default limit is 8). Reproduced on CPU. Fix: `compile_module` raises the recompile limits (1024 per function); this costs compile time only, and the compiled output matches eager exactly (48 shape variants). Patched `amtr/fused.py` (sha256 69c201c9fd63bb1912c9054c251f8764fa5f723c9488fb1997207049b7ec6758) is shipped as a single-file patch; bundle rebuilt (sha256 08bb1f8a1d6188cecaeea6b0a1cadabd3fd17230657f06ff42d4124e4fad0b70).
  - **Third attempt (~00:15 IST, 2026-12-02): stages 1–4 DONE on the RTX PRO 6000.**
    - Batch parity gate OK (3 gates, CUDA graphs).
    - §5 timing complete: 42 configurations, OOM only for `full|B32` at 16K and 32K.
    - Conversion check OK (1,300 rows).
    - Gu et al. full attention in their harness: sanity gate PASS (their scorer 93.80, official RULER 93.80; within 93.86 ± 1.5).
    - Stage 5 (their method) cannot compile on this GPU: their `torch.compile(flex_attention)` under torch 2.8 picks tiles needing 107,008 B of shared memory per block; the RTX PRO 6000 Blackwell allows 101,376 B (report: `handoff/vast_s5gu/RUN_FAILURE_stage5_inductor_triton_smem.md`).
  - **User decision (directly in this session, ~00:45 IST):** Gu et al. stage 5 will run later on an H100 (227 KB shared memory), their code unmodified; stages 4 and 6 (pack) finish on the current instance, which is then destroyed. The exact H100 plan (incl. whether the full-attention reference is re-run there for a same-device pair) is fixed before any Gu-method number.
  - **H100 plan (user decision, directly in this session, 2026-12-02 ~01:25 IST; before any Gu-method number): method only.**
    - On an H100 (NVL, 95.8 GB): conversion + spot-check again, then their method (configs/evaluation/ruler.yaml unchanged, their code at dbcb3d3, gate sha256 recorded), then scoring (official RULER metric primary, theirs stored).
    - Their full attention is NOT re-run. Their model's reference row stays the RTX PRO 6000 sanity-gate run (93.80), so the drop-from-own-full pair crosses GPUs; the paper states it.
    - Scripts: `handoff/vast_s5gu/h100/` (their environment only; the GPU check accepts an H100). The §5 stages never run on the H100.
    - First H100 attempt (~01:03 IST) stopped at the RTX-PRO-6000-only check of `setup_s5gu.sh` (`SETUP_BLOCKED_h100_gpu_guard.md`); nothing ran.
    - **Done (results archive sha256 4dde6f9b3105e105543b716d88b9c009f72aa5cd2cf274317dfb5a9cd8cb0b3c), H100 NVL.**
      - Conversion check OK (mapping identical to the RTX PRO 6000 one).
      - Run 1 was stopped by the host at 1,148 / 1,300 when the Vast credit ran out.
      - Resume: the user decided with the laptop agent to resume rather than rerun (a deviation, disclosed). `scripts/gu/resume_gu.py` swaps in a copy of their inference loop that reuses the saved rows and generates the other 152; their repo and `run_gu.py` are unchanged; it asserts greedy decoding, one rollout, one row at a time.
      - Checks: reused rows identical to run 1; an aborted full rerun reproduced run 1's first 66 rows exactly; the resume test passes.
      - Hosts: run 1 on driver 580.178.04, the resumed part on driver 595.91.07.
      - Scoring fix: their scorer strips control characters from the saved frame in place, so `score_gu.py` now scores the raw answers from the progress file. This changes no score.
      - **Result (reported; `results/v2/reg3_gu_report.json`):**
        - their method at 25%: official RULER 92.99 (their scorer 92.99);
        - their full attention (RTX PRO 6000 reference row): 93.80, so a drop of 0.80;
        - ours (Qwen3-8B-Base, our protocol): Razor + CalKV drop 2.24, Razor drop 3.45;
        - their published 90.14 / 93.86 (drop 3.72).

**Registration 6 (user decision, confirmed directly in this session, 2026-12-02 ~13:00 IST; first decided in amtr-07's session; text `paper/osf/registration_6.md`, 813f767; the last registration before submission).**
- **Content:**
  - §2 shift measurement (0.6B Razor 15%, 8B Razor 25%);
  - §3 budget transfer (0.6B 15% calibration at 25 / 35 / 50%; 8B 25% calibration at 35 / 50%);
  - §4 same-model comparison with Gu et al. on the post-trained Qwen3-8B (Razor / KVzip ± CalKV, RULER 8K, our protocol);
  - §5 LongBench as registered in registration 2 §7 (post-trained Qwen3-8B; Razor 25% / CAKE 10% ± CalKV; −2 / 0 rule);
  - §6 Qwen3-14B-Base statistics control (Razor 25%: own / shuffle / const).
- **Placement:** the 0.6B parts run on the Mac (CPU, free) after the current queue. Everything else is one Vast hand-off (#3) on **1× RTX PRO 6000 96GB** (user choice; the env-check reference and App. H GPU class). Estimate ≈ 27–32 GPU-hours, ≈ $30–45.
- **Before filing:** five wording fixes sent to amtr-07 (§2 ridge penalty per condition + the predictable-share definition; §4 token sequence and whole-prompt compression; §5 truncation order; §7 env check once per instance). The exact runs are written here against the final text.
- **NO result-producing run before the OSF filing is confirmed.** Code prep may start.
- **FILED on OSF by the user:** `w6q72`, 2026-12-02 07:11:53 UTC, not public. Anchor 11fc22f (07:05:11 UTC), PLAN sha256 4a055c53…c366. Verified by amtr-07: the filed body equals registration_6.md at a3e22d8, and no registration-6 result existed. Link https://osf.io/w6q72/overview?view_only=869998b4446a4415991c1722b8ef92d2. Runs may now start (Mac parts queued after the current queue; Vast hand-off #3 when built and checked).
- **Exact runs (written 2026-12-02 against the final text, a3e22d8; nothing result-producing before the filing):**
  - **Common.**
    - Test data: PG-19 test books 0–19 (task `pg19`) and the six synthetic tasks at seed 0, n 20 (T8K), unless stated.
    - 8B arguments as Modal: `--method razor --razor_frac 0.1` (the fixed 10% head rule); CAKE `--tau1 2 --tau2 1.5`.
    - Calibrations: `v2_step2_joint.py --arm nostate`, L 8192, 200 steps + the plateau rule (cap 300), the standard PG-19 TRAIN books.
    - GPU / driver / CUDA / versions in every JSON.
    - Vast: the 8B-Base environment check before the first run on each instance (1.3593 ± 0.01, identical n_key).
  - **§2 shift measurement (new `scripts/shift_measure.py`).**
    - Conditions: E = the base method as evaluated in every Razor row (RazorAttention with its compensation token); C = Razor + CalKV (SelectBank, RazorWindow shrink 1). Simulation path.
    - h_ℓ = output of each decoder layer at positions [P, N) (P = L − 1024), from the full model and from E and C.
    - Ridge without intercept (h → δ, fp32 sufficient statistics). Penalty per layer and per condition from {1e−2, …, 1e4} by LOBO-CV on PG-19 VALIDATION books 0–19 (task `pg19_val`). Then LOBO on TEST books 0–19.
    - Reported: per layer and summed, ‖δ‖² / ‖p‖² / ‖r‖² under E and C; R_p, R_r, the cross term, S = R_p / (R_p + R_r); a document bootstrap (10k) for S, refitting nothing.
    - 0.6B on the Mac: CPU fp32, `--frac 0.15 --calkv_tag v2nostate_razor15` → `results/v2/reg6_shift_Qwen3-0.6B-Base_razor15.json`.
    - 8B on Vast: bf16 model, fp32 statistics, `--frac 0.25 --calkv_tag 8b_calkv25` → `results/v2/reg6_shift_Qwen3-8B-Base_razor25.json`.
  - **§3 budget transfer (eval_suite, TEST).**
    - 0.6B on the Mac, CPU fp32: `--plugin nostate --params_tag v2nostate_razor15 --frac {0.25, 0.35, 0.50}`, otherwise the arguments of `sweep_v2razornostate_f25`. Names `reg6_xfer15_calkv_f{25,35,50}`.
      - References: Razor `sweep_razor_f{25,35,50}`; budget-specific calibrations `sweep_v2razornostate_f{25,35,50}` (CPU).
    - 8B on Vast: `--params_tag 8b_calkv25 --frac {0.35, 0.50}` + T8K. Names `8b_xfer25_calkv_f{35,50}`.
      - References: `8b_razor_f{35,50}`, `8b_calkv_f{35,50}`.
    - Report: new `scripts/reg6_budget_report.py`: gain over Razor at the target budget and the share of the budget-specific calibration's gain. Paired bootstrap, 10k (key NLL over documents; EM over the deciding tasks' examples, as `xfer_report.py`).
  - **§4 same-model comparison (Vast; `Qwen/Qwen3-8B` pinned at revision b968826d9c46dd6066d109eabc6255188de91218).**
    - Heads: `razor_heads_Qwen3-8B_ind9.json` (eval_suite / ruler_eval with `--razor_frac 0.1`, as for the Base model).
    - Calibrations: Razor 25% → tag `q8i_calkv25`; KVzip 25% → tag `q8i_kvzipcalkv25` (the registration-4 KVzip selector).
    - RULER: `ruler_eval.py` with the post-trained model, `--prompt_format gu` (new): the exact token sequence of their registration-3 run. That is `apply_chat_template([user: context + separator], add_generation_prompt, enable_thinking=False)` split at the separator; the context part and question + suffix + answer prefix tokenized separately and concatenated, from the converted set of registration 3. The whole sequence is compressed once.
      - Data: `data/ruler8k_n100`, 13 tasks × 100; official RULER metric.
      - Arms: OURS first `q8i_ruler8k_razor_calkv`, `q8i_ruler8k_kvzip_calkv` (KVzip arms new in `ruler_eval.py`), committed; then `q8i_ruler8k_razor`, `q8i_ruler8k_kvzip`, `q8i_ruler8k_full`.
    - Report: new `scripts/reg6_samemodel_report.py`: each arm's drop from this model's full, next to Gu et al.'s 0.80 (`reg3_gu_report.json`), with the differences stated.
  - **§5 LongBench (Vast; the same post-trained model).**
    - Calibration: CAKE 10% → tag `q8i_cakecalkv10`. Razor 25% shares `q8i_calkv25`.
    - Data: THUDM/LongBench `data.zip` at a pinned Hub revision: narrativeqa, qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique, the first 100 rows of each.
    - Prompt: the dataset's LongBench template (dataset2prompt), middle-truncated to 16,384 tokens (Qwen3 tokenizer), then wrapped in the chat template (thinking off).
    - Decoding: max_new_tokens from dataset2maxlen; greedy; compress once. Metric: LongBench `qa_f1_score` × 100 (max over answers).
    - New `scripts/longbench_eval.py`.
    - Arms: OURS first `q8i_lb_razor_calkv_f25`, `q8i_lb_cake_calkv_f10`, committed; then `q8i_lb_razor_f25`, `q8i_lb_cake_f10`, `q8i_lb_full`.
    - Decision: new `scripts/longbench_decide.py`. Six-dataset average difference; paired bootstrap resampling examples within each dataset (10k, seed 0); non-inferior if the lower 95% bound > −2; superior if > 0. Pairs (Razor + CalKV vs Razor) and (CAKE + CalKV vs CAKE). DRAFT until the user confirms.
  - **§6 Qwen3-14B-Base (Vast).**
    - Heads `razor_heads_Qwen3-14B-Base_ind9.json` (`--razor_frac 0.1`).
    - Calibration: Razor 25% → tag `14b_calkv25`.
    - TEST: Razor base `14b_razor_f25` (T8K); `stats_control.py --config razor25_14b --test --arms own,shuffle,const` (new config; M1 = cyclic shift within each task; M2a = means of the same 16 TRAIN books). The own pass is also CalKV's TEST arm `14b_calkv_f25`.
    - Report (as `reg5_m1m2a_report.py`): gain, shares with registration 2's reading, content share = 1 − shuffled share with a document bootstrap; trend reading vs 27%.
  - **Vast order (one RTX PRO 6000):**
    1. environment check;
    2. §2 8B and §3 8B (Base model);
    3. post-trained model: heads, the three calibrations, §4 and §5 ours, commit, then the comparators;
    4. 14B: heads, calibration, TEST.
    - A smoke test on VALIDATION data precedes every new path (2-step calibration probes; a few RULER / LongBench rows of the post-trained model on validation-style inputs).
    - Anything unfinished by 5 Jan 2027 is reported as not run.
  - **Mac order:** after the current queue, §2 0.6B, then the three §3 0.6B evals (CPU slot).
  - **Queue order change (user decision relayed by amtr-d4, 2026-12-05 ~11:00 IST):** the 0.6B §3 evals (smoke, then 25 / 35 / 50%) and §2 (`reg6_shift_06b`) run right after the running `h_kvzip_f15_syn`, ahead of the remaining holdout KVzip budget pairs.
- **Registration 7 = amendment of registration 6 §2 (user decision, confirmed directly in this session, 2026-12-02 ~14:40 IST; text `paper/osf/registration_7.md`, b866ff3; to be filed on OSF before any §2 test number).**
  - Why: a VALIDATION-only smoke (0.6B, Razor 25%, L 2048, 10 + 10 validation books) showed the filed absolute ridge grid saturates: the top of the grid was chosen in 44 / 56 layer-conditions, and 10 layers predicted worse than zero.
  - The fix was chosen on two fit diagnostics fixed beforehand (amtr-07): (a) κ interior in most layer-conditions; (b) beats zero in all. Corrected smoke: (a) 56 / 56, (b) 56 / 56. S was not used.
  - Amended definition: unpenalised intercept per layer and condition (centred ridge); λ = κ · trace(X̃ᵀX̃) / D; κ from {1e−2, …, 1e4} by LOBO-CV on the 20 validation books; diagnostics (a), (b) also reported on test. Everything else in §2 is unchanged.
  - **§2 exact runs, amended:** `scripts/shift_measure.py ... --penalty relative --intercept` (code e981a40), Mac 0.6B and Vast 8B as above.
  - Nothing in §2 runs on test books before the filing is confirmed.
  - **FILED on OSF by the user: `3ukep`**, registered 2026-12-02 20:30:52 UTC (2026-12-03 02:00 IST), not public. Link https://osf.io/3ukep/overview?view_only=487cdc4067134dd4a39a35be8ce546e5.
    - Anchor 484984f, PLAN sha256 bf02c28e…f12; PLAN at 484984f matches and already records the amendment.
    - Verified via the OSF API: the filed body equals registration_7.md (b866ff3); the only extra text is OSF's standard data-access statement (field 432-4).
    - No §2 result existed at filing.
    - §2 may now run: Mac 0.6B queued; Vast stage 1b by creating `reg7_confirmed.ok`.
  - **Llama-1B calibrations moved to Vast (user decision, directly in this session, 2026-12-03 ~10:50 IST).**
    - Why: on the 32 GB Mac the MPS run (`l1b_r25_train`) swapped (peak 26.8 GB, swap 19.5 / 20 GB) at > 12 min per step, ≈ 40 h per calibration.
    - Both Mac tasks were stopped (rc −15, deliberately); their dependent evals are blocked and will be re-added when the weights return.
    - As **hand-off #4** (user decision: a separate hand-off): `handoff/vast_h4/` (setup_h4.sh, run_h4.sh), docs `docs/HANDOFF_VAST_H4.md` + `_AGENT.md`.
  - **Hand-off #3 returned (2026-12-03 ~11:00 IST; Drive archive sha256 8aaf2df4…).**
    - Complete except OUR LongBench Razor + CalKV arm (4 / 6 datasets): after Patch 1, `run_h3.sh`'s file-exists check skipped the arm instead of resuming it (my bug).
    - Our arms committed first (9b4ed9c). All LongBench comparators held unread until the arm is complete.
    - §2 8B on TEST: penalty interior 72 / 72, beats zero 40 / 72 (reported, as registration 7 requires).
    - The ruler_eval JSONs lack GPU fields; the device is recorded from gpu_info.txt and the env-check JSON (RTX PRO 6000 Blackwell Workstation, driver 595.84).
  - **User decision:** finish the arm (2wikimqa, musique) in hand-off #4.
    - Hand-off #4 is now: stage 0 env check (reg 6 §7); stage A, finish OUR LongBench arm (resume + 6-dataset completeness check); stage B, the Llama-1B calibrations.
    - RTX PRO 6000 required (same class as the other LongBench arms); bundle 420 MB, sha256 6418c7a4b0c151f18f49d5a9e9c41900ca6bddd45cc642678a9f18477adad64e.
  - **Hand-off #4 returned (2026-12-03 ~13:20 IST; Drive archive sha256 908ae55d…).**
    - Env check 1.3593 vs 1.3593 (same GPU model / driver as #3).
    - OUR LongBench Razor + CalKV arm completed: 2wikimqa + musique; the 4 earlier datasets byte-identical; 1 infeasible row (2wikimqa row 73) N/A. Committed first (2ee6ed5), then the comparators unblinded (699c4fc).
    - Llama-1B calibrations llama1b_calkv25 / llama1b_cakecalkv10 plateaued at 200 (fp32); weights local.
  - **LongBench decisions FINAL (user confirmed directly in this session, ~13:30 IST; registration 2 §7 / registration 6 §5 rule):**
    - Razor + CalKV vs Razor 25%: +0.40 [−0.08, +0.95] on the six-dataset F1 average (599 / 600 examples, 1 excluded pairwise) → NON-INFERIOR, not superior.
    - CAKE + CalKV vs CAKE 10%: +0.43 [+0.15, +0.75] → NON-INFERIOR and SUPERIOR.
    - Full attention 42.65 (all rows). Notes in the decision JSONs: the exclusion and the hand-off #3 blinding disclosure. Same recipe: `v2_step2_joint --arm nostate`; Razor 25% with the Mac's `razor_heads_Llama-3.2-1B_ind9.json`, and CAKE 10%; fp32; probe, then 200 + the plateau rule, cap 600 (`train_task.sh`).
    - The user logs in to Hugging Face on the instance (gated model). The Llama-1B evals stay on the Mac CPU (fp32).
    - The Mac GPU moved on to LESS layer-local.
  - **Stage 1b in two phases (2026-12-03 ~02:30 IST).**
    - Why: the [1a] smoke failed only because of its 2K length; 8B Razor 25% has a window of 53 there, too small for CalKV. At 8K it is 401, so stage 1b is unaffected.
    - Consequences: the 8B §2 path was never smoke-tested, and a stage-1b crash would skip the final pack.
    - Steps (`handoff/vast_h3/NEXT_STEPS_stage1b.md`): remove `reg7_confirmed.ok` now, so the run packs everything else; then a manual 8K validation-only smoke; then re-create the gate and re-run for stage 1b. No code change.
  - **Hand-off #3 gate (user decision in amtr-07's session; OSF's registration form failed, so reg 7 isn't filed yet).**
    - Stages 0 and 2–5 (covered by registration 6) may start now.
    - The §2 TEST run (stage 1b) moved to the END of `run_h3.sh` and runs only if `reg7_confirmed.ok` exists (created only after the reg-7 filing is confirmed). Otherwise the run packs everything else (`h3_results_without_stage1.tar.gz`) and stops with "STAGE 1 WAITING FOR REG 7".
    - `STAGE1_ONLY=1` runs only the env check + §2 on a fresh instance.
    - The §2 validation smoke stays in place.
    - The Mac §2 0.6B stays unqueued until the confirmation.
  - **Hand-off #3 stop + fix (2026-12-03 ~01:36 / ~02:00 IST).** The run stopped in OUR LongBench Razor + CalKV arm: `Infeasible: razor+bank: window 57 − 1 < 64` on a very short prompt.
    - With the base model's protected fraction, an estimated ≈ 2 / 600 prompts are affected, all 2wikimqa (≈ 1,000 tokens).
    - **User decision (directly in this session):** per-example N/A, never squeezed (the project's infeasibility rule), excluded from BOTH arms of the Razor pair. The −2 / 0 rule runs on the common feasible set; exclusions per dataset and the all-row averages are reported. The CAKE pair is unaffected.
    - Code: `longbench_eval.py` (N/A rows, guarded averages) and `longbench_decide.py` (paired exclusion); tested on 0.6B (forced-infeasible and normal paths; synthetic exclusion test).
    - Patch 1 = the one file; the run resumes at 2wikimqa of that arm.
    - The laptop agent read the log tail (incl. score lines) to report the traceback; disclosed in its report, not used.
- **0.6B fresh holdout decisions FINAL (user confirmed directly in this session, 2026-12-03 ~23:20 IST; common TEST rule, ceiling / floor over all six synthetic tasks, pg19_holdout key NLL; our arms committed before any baseline ran).** All PASS, 48 of 50 holdout books with key tokens; deciding tasks niah_single, niah_multikey, multiturn + PG-19 key NLL.
  - Razor + CalKV vs Razor 15%: key +0.921 [+0.799, +1.051], EM +0.047 [+0.033, +0.061].
  - Razor + CalKV vs Razor 25%: key +0.417 [+0.329, +0.513], EM +0.030 [+0.019, +0.041].
  - CAKE + CalKV vs CAKE 5%: key +0.214 [+0.143, +0.291], EM +0.140 [+0.103, +0.180].
  - CAKE + CalKV vs CAKE 10%: key +0.254 [+0.175, +0.341], EM +0.121 [+0.088, +0.155].
  - Query shift @15% (reported, not deciding; `scripts/holdoutqs_report.py` → `results/v2/holdoutqs_report.json`; n = 100, seed 9; paired bootstrap over examples, 10k): Razor + CalKV vs Razor EM mtq_agnostic 0.795 vs 0.440, +0.355 [+0.305, +0.405]; mtq 0.807 vs 0.627, +0.180 [+0.138, +0.223]; multiturn 0.810 vs 0.680, +0.130 [+0.095, +0.165]. Razor + CalKV vs KVzip follows when `hqs_kvzip_f15` lands.
  - Query shift, Razor + CalKV vs KVzip @15% (holdoutqs_kvzip_f15, CPU; multiturn follows with `holdout_kvzip_f15_syn`): mtq_agnostic 0.795 vs 0.268, +0.527 [+0.472, +0.583]; mtq 0.807 vs 0.575, +0.233 [+0.180, +0.285].
  - The KVzip holdout pairs follow when their arms finish.

**Registration 3 (Gu et al.) moved to December on account B (user decision, confirmed directly in this session, ~13:05 IST):** after the 32K calibration finishes (no B redeploy before then); ≈ $4–5.

**Budget (user decision, same time):** B's December total expected ≈ $75–87. Flag the user before it passes $85; the stop-and-ask stays at $90.

**OSF registrations (filed by the user; verified by amtr-07 via the OSF API: anonymous, embargoed, anchor fingerprints match, no result predates any of them):** reg 1 `kexav` (18:01 UTC, commit fb33fa6); reg 2 `b5ewd` (18:14 UTC, commit 6238caa; all registration-2 groups incl. the Llama / LongBench rules); reg 3 `f2v9e` (18:23 UTC, commit 7efda40; Gu et al. on RULER 8K, reported, their protocol); reg 4 `xkef2` (2026-12-01 07:03:45 UTC, commit efc0a84; KVzip + CalKV on the query-shift tasks, reported); reg 5 `zcb89` (2026-12-01 07:58:42 UTC, commit 799343b; statistics controls on TEST, kept vs evicted evidence, CalKV + LoRA stacked, batch sweep; reported).

**Longer-term directions (not scheduled):** redundancy-aware bottom-up allocation (each layer's damage conditional on what lower layers keep); summary-aware selection (keep the tokens the bank cannot reconstruct; paper §3.2); learned per-head repair tokens; reversible compression (keep the full cache in host memory, fetch evicted blocks only when the gate's evicted-mass estimate is high; 8B phase); memory-bounded prefill (the bank absorbs tokens during chunked prefill; 8B phase); shared cross-layer bank (low priority); three-tier exact / quantized / bank memory (appendix at most).

**Prior art to beat at equal bytes:** ResKV (2607.29591), Residual-Mass Accounting (2604.05438), VECTOR (2605.23258; 8B phase), KVzip (2505.23416), MomentKV (2606.01563), IndexMem (2605.25475).

**Decision points:**
- D decides the paper's thesis. If there's a clear win: A, "query-agnostic KV compression needs learned memory". Otherwise: B, "why KV compensation fails and how joint calibration fixes it" (analysis + honest negatives).
- The RTX 5090 rental is held until D and Steps 0–1 are in.

## Phase 3: Per-conversation refinement (H3, secondary) and multi-turn

- [ ] End-to-end **regret** of the fixed allocation vs per-input re-scoring, at equal budget. Re-promote dynamic selection only on a clear gain (candidate: aggregation, ρ = 0.80)
- [ ] Multi-turn synthetic tasks; options O1 (irreversible) and O2 (offload)

## Phase 3.5: Rented-GPU phase (at the end, gated on Mac Phases 1–2 passing)

- [ ] Final 8B adapters at 32K · Stage 1b end-to-end backprop · 64K–128K eval (RULER, LongBench v2, SCBench, HELMET) · CUDA-only baselines (DuoAttention, Flux, AHN, `fla`) · fused kernels and throughput. Lean ≈ 350–600 H100-h; full ≈ 1,200–1,800 H100-h

## Phase 4: Scale-up (CUDA)

- [ ] Qwen3-8B / Llama-3.1-8B-Instruct, streaming cache, RULER / BABILong / LongBench v2 / HELMET / SCBench; baselines incl. prompt-time Turnout, AHN, Flux, DuoAttention

## Working conventions

- fp32 for all measurements. Every script writes JSON / pt with its full config to `results/<phase>/`.
- `S ∈ ℝ^{d_k×d_v}`, keys on the left, `o = Sᵀq`. Token j is evicted for query t iff `n_sink ≤ j ≤ t − W`.
- Equal bytes: bf16 KV, fp32 bank. One 128×128 fp32 state = 128 KV tokens per KV head; the M = 3 bank ≈ 385 with the running key sum.
- Docs are edited in place: no versioned copies or "v2" labels.
