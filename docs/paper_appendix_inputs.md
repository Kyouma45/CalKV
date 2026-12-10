# Appendix inputs: baseline reimplementations (App. G) and the recurrent-state variant (App. D)

Source of truth: the code and records cited below (as of 2026-12-01). Everything runs under the shared
prompt-compression protocol (`amtr/policies.py`, `amtr/competitors.py` module docstring):
- exact prefill;
- at the prefill boundary P, each (layer, KV head) keeps a subset of the prompt KV, optionally plus one compensation
  token or a compensation state;
- decode tokens are always kept and are not charged to the budget.

## 0. Budget accounting (all methods)

- **Budget.** A fraction `frac` of each example's own full prompt KV, counted in bf16 token-equivalents (one cached token = K + V = 2·d values).
- **Measurement.** `SelectAllocation.kv_tokens` records the measured fraction per run (the `kv` field of every result JSON). Plots and tables use measured fractions.
- **Equal bytes for compensation and statistics** (charged per KV head that evicts anything):
  - CalKV's statistics (n, k̄, v̄) and Razor's compensation token: 1 token-equivalent each.
  - MomentKV-style moments: 1 + d/2.
  - The B3 state in bf16: 64 + 1 (the running key sum and count).
- **How compensation is paid for:**
  - Selectors (SnapKV, CAKE, KVzip) run at `frac − cost/P` (`SelectBank(..., reduce_frac=True)`, `Compensated.fit_budget`).
  - Under RazorAttention the window of unprotected heads shrinks instead: by 1 token for CalKV (`RazorWindow(shrink=1)`), by 64 for the B3 bank, by 4 for LESS's R = 8 state.
- **Infeasible configurations** (e.g. RazorAttention when its protected heads alone exceed the budget) are reported as N/A, never squeezed (PLAN "Competitor fairness and tuning rule").

## 1. Tuning rule (pre-registered 2026-11-25, before any competitor number; PLAN "Competitor fairness and tuning rule")

- **Where tuned.** Every method with free hyperparameters is tuned at ONE budget (15%) on PG-19 **validation** books:
  - selection by validation key-token NLL;
  - ties (within 0.005 nats) broken by mean EM of the deciding tasks on validation seeds (examples 1000–1019), then by grid order.
- **Fixed afterwards.** The chosen configuration is fixed for every test sweep, every model (the 0.6B choice is reused at 8B and for Llama), and every length.
- **Records:** `results/tuning/{cake,snapkv,razor,lighttransfer}.json` (all tried configurations and scores); script `scripts/tune_competitors.py`.

| Method | Grid | Selected |
|---|---|---|
| CAKE | τ1 ∈ {0.2, 1, 2} × τ2 ∈ {0.4, 1.5, 3} (within the paper's ranges) | τ1 = 2, τ2 = 1.5 |
| SnapKV | observation window {16, 32, 64} × pooling kernel {5, 7} | obs 32, kernel 7 |
| RazorAttention | protected query-head fraction {10, 15, 20}% (= induction {9, 14, 19}% + 1% echo) | 10% (`razor_heads_<model>_ind9.json`) |
| LightTransfer-Test | w_last ∈ {32, 64} | 32 |
| StreamingLLM, KVzip, ResKV, mean token, MomentKV-style | no free hyperparameters (or the paper's fixed values) | — |

## 2. Per-baseline details (`amtr/competitors.py` unless stated)

### StreamingLLM (Xiao et al. 2023) — class `Streaming`
- Every (layer, KV head) keeps the 4 sinks + the last (frac·P − 4) prompt tokens. No free hyperparameters. Infeasible if
  frac·P < 4 + 1.

### SnapKV (Li et al. 2024) — class `SnapKV`
- **Reproduced** (official defaults, `snapkv_utils.py`):
  - fp32 softmax of the last `obs` prompt queries over the prefix keys;
  - votes summed over the observation queries, then 1-D average pooling (stride 1);
  - per-head top-(budget − obs), concatenated with the observation window.
- **Tuned:** obs 32, kernel 7 (the paper's default kernel is 5).
- **Simplifications:**
  - GQA: votes are summed over each KV head's query group (the official code works per query head).
  - The budget is uniform across layers and heads (frac·P per head).

### CAKE (Qin et al., ICLR 2025) — class `CAKE`
- **Reproduced** (Eqs. 4–7, 11–12), on A = the attention of the last S_w = 32 prompt queries over the keys before them:
  - layer preference P_l = H_l^{1/τ1}·V_l^{1/τ2}, with spatial dispersion H = the sum of row entropies and temporal shift V = the sum over keys of the column variance (both averaged over heads);
  - layer budgets B_l = P_l/ΣP · B_total, clipped to [S_w, P] and renormalised;
  - eviction indicator I = mean_t(A) + γ·var_t(A) with γ = 200, average-pooled (kernel 5);
  - each head keeps its observation window + the top (B_l − S_w).
- **Tuned:** τ1 = 2, τ2 = 1.5.
- **Simplifications:**
  - The cascading memory schedule is replaced by its final allocation (the paper's Theorem 1), computed from one extra exact prompt pass (`SelectAllocation.prepare`). Prefill is exact under our protocol, so the decisions match the online algorithm's.
  - GQA statistics are averaged over each query group.

### RazorAttention (Tang et al. 2024) — classes `RazorAttention`, function `razor_retrieval_heads`
- **Retrieval-head identification (§3.2, Table 2):**
  - R = 2,500 random tokens (vocabulary ids 100 … V−100, seed 0) repeated 4 times.
  - Per query head: echo score = attention to the previous occurrence (t − R); induction score = attention to its successor (t − R + 1); both averaged over the queries of copies 2–4.
  - The top 9% of query heads by induction + the top 1% by echo are retrieval heads (tuned 10% total; paper default 15%).
  - GQA: a KV head is protected if any of its query heads is (the paper's rule for Llama-3).
  - Heads are re-identified per model (Qwen3-0.6B: 30 of 224 KV heads; Qwen3-8B; Llama-3.1-8B; Llama-3.2-1B), each with the same fixed 10% fraction.
- **Protected heads** keep the full prompt KV.
- **Other heads** keep 4 sinks + the last W tokens + one compensation token (mean post-RoPE key and mean value of their dropped tokens, logit bias log n; Eqs. 4–5).
- **Simplifications:**
  - W is solved per example to meet the budget: W = ⌊(frac·L·H·P − n_prot·P)/n_rest⌋ − 4 − 1. The paper uses max(4000, N/5).
  - The compensation token is held in fp32 and charged as one bf16 token.
- **Our extension:** `RazorAdapted` ("budget-adapted") applies only where the published rule is infeasible, in its own labelled row: the published protection set is ranked and truncated so every unprotected head keeps ≥ 4 + 256 + 1 tokens.

### LightTransfer-Test (Zhang et al., TMLR 2025; v1 "SimLayerKV") — class `LightTransfer`
- **Reproduced:**
  - per input, each layer's lazy ratio = the attention mass of the last w_last prompt queries on the 4 initial + W recent tokens, averaged over queries and heads (SimLayerKV Eq. 1);
  - the laziest layers switch to streaming (sinks + window), the others stay exact.
- **Settings:** W = 256; the number of lazy layers is the smallest that meets the budget; w_last = 32 (tuned).
- **Simplifications:**
  - No fine-tuning variant.
  - Lazy layers are chosen from one exact prompt pass rather than a priority queue during prefill. This is equivalent under exact prefill: the same scores, the same ranking.

### KVzip (Kim et al. 2025) — class `KVzip`
- **Query-agnostic selection by context reconstruction:**
  - The prompt is scored by teacher-forced "repeat the context" passes, chunked (m = 2,048 tokens). Chunk 1 is prefixed "\nRepeat the previous context:", later chunks "\nRepeat the previous context starting with ⟨last 8 tokens of the previous chunk⟩:".
  - Each pass is forwarded on the full prompt KV (positions continue after P).
  - A KV pair's score = the max attention it receives over the grouped query heads and all input positions, with the softmax restricted to the chunk's cache keys + the input's own keys (causal).
  - Allocation: a global top-(frac·L·H·P) over all layers and heads (the paper's non-uniform default). No sink or recent protection (none in the paper).
- **Simplifications:**
  - No chat template (base models).
  - The restricted softmax is computed on the side, while the forward uses exact attention over prompt KV + input.
- **No free hyperparameters.**

### ResKV (Zhan, Chen, Shang 2026, v2) — class `ResKV` (training-free plug-in on SnapKV / CAKE)
- **Budget split.** Each head's budget b = m + r:
  - an exact main cache (the selector's top-(m − obs) + its observation window);
  - r residual entries, from k-means in key space over the evicted set (Lloyd, 4 iterations, initialised at the evicted keys with the highest selector scores).
- **Each residual entry** = (mean key, mean value, count). One KV slot each (the count is not charged, as in the paper).
- **Shared softmax** with the main cache (Eqs. 13–17). Residual logits ⟨q, k̄⟩/√d + log c + log g(q), with decode-time gate g(q) = max(g_min, σ(α(τ − p_max))), τ = 0.25, α = 12, g_min = 0 (Eqs. 20–22).
- **r per head** from the construction-time validation proxy:
  - ratio grid {0, .05, .10, .15, .20} of b;
  - the output MSE vs full prompt attention on validation queries decides;
  - used only if it beats r = 0 by 1% (Eq. 18, δ = 0.01).
- **Adaptations:**
  - The selectors keep their tuned 32-query observation window.
  - The proxy's validation queries are the 32 prompt positions just before that window (disjoint, as in the paper's 96 / 32 split).
- **G1 arms only (`ResKVAdapt`, validation exploration):** learned per-head logit bias + d×d value map, identity at init.

### Mean token (E1) and second-order variants (E2 / E3) — `Compensated`, `mass_compensation`
- **E1:** one compensation token over the selector's evicted set (mean key, mean value, log n bias). 1 token-equivalent; the selector runs at frac − 1/P.
- **E2 / E3** (validation exploration): v̄_E with ζ̂ = log n + s̄ + ½·Var(δ). The variance uses the diagonal (E2: 1.5 token-equivalents) or the full key covariance (E3: 1 + d/2).

### MomentKV-style moments (B1m) — `moment_compensation`
- **First-order expansion** of the softmax over the evicted set around its mean score: ô_E = v̄ + scale·qᵀM − s̄·v̄, with M = (1/n)Σ k_j v_jᵀ.
- **Fused** by the LSE gate λ = σ(LSE_X − (log n + s̄)).
- **Statistics:** n, k̄, v̄, M (d×d) per KV head = 1 + d/2 token-equivalents.
- **No free hyperparameters.** This is a moment summary in the spirit of MomentKV (2606.01563), not a full reimplementation of that paper.

### NOT implemented (remove from App. G or move to related work)
- DuoAttention (gate training), Flux Attention (router), AHN-style, Turnout-style. These appear in PLAN as "learned competitors not yet implemented"; no result exists for any of them.
- Also cited only (no public code, or a different setting): IndexMem, Residual-Mass Accounting.
- Gu et al. 2026 (IndexMem++) runs in THEIR protocol under registration 3 (January), reported separately.

### LESS (Dong et al. 2024) — registration 2 Idea 2; `amtr/less.py`, `scripts/less_local.py`
- **Kernels.** φ(q) = |σ(σ(qW1)W2)|, ψ(k) = |s2·σ(s1·σ(kW1)W2)W3|:
  - σ = GELU, R′ = 512, R = 8, dropout 0.3;
  - scalars s1, s2 initialised at 1e-4; no biases.
- **State.** H = Σψ(k)ᵀv, z = Σψ(k) over the evicted set; H stored in bf16 = 4 token-equivalents per KV head.
- **Our choices (the paper is silent):**
  - φ per query head, ψ per KV head;
  - post-RoPE q / k;
  - the readout uses r = φzᵀ / Σ exp(s) directly, since 1 − σ(·) rounds to 0 in fp32 at the 1e-4 init.
- **Layer-local fit as published:** MSE on o_proj outputs; Adam 1e-3, halved every 10 epochs; 40 epochs; batch 2.
- **Joint arm:** our recipe.
- **Status:** results pending (Mac queue).

## 3. Recurrent-state variant (App. D) — `amtr/bank.py` (`FoldBank`, `BankConfig`), `scripts/phase2_layer.py` (`variants()["B3"]`)

The final reported state variant is **B3**: `BankConfig(W, taus=bands("free", W, 1), regimes=("moderate",), surprise_long=False, d_feat=d)`.

**Configuration:**
- **One GDN-2 state per KV head** (M = 1), d_k = d_v = 128 (d_feat = d).
- **Decay band:** "free", τ ∈ [1, 10⁶] tokens. The decay logit is initialised at the band's geometric midpoint, τ₀ = 10³ tokens (α = e^{−1/1000}).
- **Gate network (write side), per KV head:** a two-layer MLP on [k_pre; v] (2d = 256 inputs).
  - Hidden width 32, SiLU.
  - Outputs per state: d_feat decay logits, d_feat erase logits, d write logits.
  - The output layer `g_w2` is zero-initialised, so at init every gate equals its bias.
- **Bias initialisation** (`_REGIME_BIAS`, "moderate"): erase logit 0, write logit 0, i.e. σ = 0.5 each.
  - The B5 bank uses three regimes: dense (2, 2), moderate (0, 0), sparse (0, −1.5) for its three states.
- **Feature maps:** φ_k, φ_q, φ_v are initialised to the identity (for d_feat = d; extra rows would be random orthogonal blocks).
- **Erase guard:** on (as written in App. D), with margin factor (1 − 1/32).
- **Readout:** ô_E = v̄_E + W_o′ Σ_m r_m c_m RMSNorm(S_mᵀ q̃).
  - For M = 1 the router r is trivially 1.
  - c is a learned per-query-head scale, init 1.
  - W_o′ is zero-initialised (base "mean"), so the untrained bank equals the mean-token compensation exactly.
- **Fusion gate (the share correction):** ζ̂ = log n + s̄ + MLP([q̂; log n; s̄]), λ = σ(LSE_X − ζ̂), MLP hidden width 32. This is the same form as CalKV's share net.
- **Chunked GDN-2:** chunk 64.
- **State precision at evaluation:** bf16 (`--bank_bytes 2`). Cost = (128·128 + 128 + 1)·2 / (4·128) = 64.5 token-equivalents, which the paper rounds to 65.
- **Surprise gating:** NOT used in B3 (`surprise_long=False`).
  - It exists only in the B5 family (the long state of the 3-state bank), with init γ = 4.0 and θ = 0.5 (learnable per KV head).
  - No reported B3 result uses it, so that paragraph can be cut, or kept with "(B5 bank only)".
- **ℓ1 term:** NOT used.
  - `l1_long = 1e-3` exists in the config, but it penalises the long state's write gate only when surprise gating is on (`aux["l1"]`).
  - The layer-local loss `phase2_layer.loss_fn` takes `l1=0.0` by default, and no reported run sets it.
  - The joint calibration objective is KL only.
  - Cut the ℓ1 sentence.

**Training:**
- **Layer-local (`scripts/phase2_layer.py`, tag `lc8k`):**
  - Loss: relative MSE ‖o_hyb − o_full‖²/‖o_full‖² + 0.1·BCE(λ̂, λ*) on the eviction region (t ≥ 4 + W).
  - Adam: lr 1e-3 for the feature maps, 2e-2 for the rest.
  - 300 steps, 16 PG-19 train books at 8K, W = 256, head_groups 2.
- **Joint (`scripts/phase2_joint.py` for the v1 F1 runs; `scripts/v2_step2_joint.py` for v2 Step 2):**
  - KL(full ‖ compressed) at decode positions, Adam 3e-4 with cosine decay, 200 steps + the plateau rule.
  - v2 banks start from a fresh init (= the mean token at step 0).

**Corrections to the current App. D text:**
- **Undoing RoPE.** The state is built from the pre-RoPE cached keys (`ctx.k`, after q_norm / k_norm in Qwen3), which equals R(−j)·k_j as the text says. For Qwen3, note that k_norm is applied before RoPE.
- **Share correction.** "The share correction f is the same as in CalKV" is correct; its MLP width is 32, as in CalKV.

## 4. Speed / memory (App. speed)
- Unfused: `results/speed/speed_mem_Qwen3-8B-Base_L{16384,32768}_packed.json` and `_L16384_padded.json`.
- Parity: `results/speed/decode_parity_*_packed_fp32.json`.
- The optimized re-measurement (fused CalKV readout, LoRA arms, ≥ 3 prefill repeats, analytic MACs) is running on account B. Its files will be `results/speed/speed_mem2_Qwen3-8B-Base_L{16384,32768}.json` plus parity files `decode_parity_*_fused_*_fp32.json` and `*_lora_fp32.json`.
