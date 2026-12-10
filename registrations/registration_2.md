# Preregistration 2: mechanism controls, held-out confirmation, second model family and benchmarks

Anonymous registration (no author names in this document). It follows registration 1 (same project) and
uses its common decision rule (registration 1, Section 3) unless stated otherwise.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of any test below exists at registration.

## 2. Conventions

- CalKV has two learned parts. The **share network** (32 hidden units, one per query head) corrects the estimate of the discarded tokens' log-normalizer; the **contribution network** (233 hidden units, one per KV head) corrects the estimate of their attention output (mean value plus a learned correction).
- Training recipe for every calibration unless stated otherwise: KL distillation to the full model with all compressed layers active, 200 steps, extended by 100 while validation KL improves by more than 1%.
- "Validation" means validation books and seeds, never test data. All intervals are paired bootstraps, 10,000 resamples.
- Qwen3-0.6B-Base evaluations run on CPU in fp32. Qwen3-8B evaluations run in bf16 with fp32 attention statistics, on one GPU.

## 3. Mechanism controls (reported, with a pre-stated reading)

Setting: Qwen3-0.6B-Base, RazorAttention at 15% of the cache, 8K tokens, validation.
Reference: CalKV's gain in validation key-token NLL over RazorAttention.

- **M1, shuffled statistics** (evaluation only): each head's (count, mean key, mean value) is taken from another validation document (a cyclic-shift derangement; same layer, head and budget). A pass with each head's own statistics must reproduce the existing validation results.
- **M2a, constant statistics** (evaluation only): per-head mean statistics over 16 PG-19 training books.
- **M2b, learned constants:** the statistics are replaced by learned per-head vectors, and both networks are trained jointly. No document information enters.
- **M3a, equal-parameter adapter:** LoRA on the query, key, value and output projections of all layers. Rank 100 gives about 1.02M parameters per layer, the same as CalKV. Same KL objective on the evicted model, no statistics.
- **M3b, statistics-free CalKV:** the same two networks with query-only inputs, and the share taken from a learned per-head constant.
- **M4, training budget:** the recurrent-state variant and CalKV, continued from their 200-step checkpoints to a fixed 600 steps. The optimizer state restarts at the resume.

**Pre-stated reading** for M1, M2b, M3a and M3b:
- A variant that keeps **at least 75%** of CalKV's gain means the correction mainly repairs the distribution shift caused by eviction, and the paper will be framed that way.
- A variant that keeps **at most 25%** means the discarded content matters.
- Anything in between is reported as mixed.
- If M1 reads as distribution-shift repair or mixed, one further calibration trained with shuffled statistics is run and reported.

**Then on Qwen3-8B-Base, RazorAttention at 25%:** M1 (evaluation only) and M3a (LoRA rank 41). Reported with the same reading.

**Contribution-network width:** hidden width 233 vs 32 (1,024,856 vs 199,952 parameters per layer). RazorAttention at 15%, validation. Reported.

## 4. Layer-local versus joint calibration (reported)

- **LESS** (Dong et al., 2024), our reimplementation from the paper: fitted layer by layer as published, vs calibrated jointly with our recipe. Equal memory, on our eviction setting. Reported with paired intervals on validation and then on the held-out set of Section 5.
- **Sequential layer-local fitting**, in the six-layer setting of our earlier tests: each layer is fitted on inputs from the already-compressed earlier layers. Reported against plain layer-local fitting and joint calibration.

## 5. Fresh held-out test set (deciding)

- **Data:** PG-19's official validation split (50 books; never downloaded or used before), topped up from PG-19 training shards that were never used for calibration if fewer than 50 books reach 8K tokens. New synthetic seeds, with 100 examples per task.
- **Qwen3-0.6B-Base, deciding by the common rule:** CalKV + RazorAttention vs RazorAttention at 15% and 25%; CalKV + CAKE vs CAKE at 5% and 10%.
  - KVzip at the same budgets, StreamingLLM floors and full attention are reported.
  - Query-shift tasks with 100 examples are reported, with the contrasts CalKV + RazorAttention vs RazorAttention and vs KVzip.
- **Qwen3-8B-Base, deciding by the common rule:** CalKV + RazorAttention vs RazorAttention at 25%; CalKV + CAKE vs CAKE at 10%.
- The existing calibrations are used unchanged.

## 6. Second model family

- **Llama-3.1-8B base,** 8K tokens. RazorAttention's protected heads are identified on Llama with the fixed 10% fraction used throughout.
  - **Deciding by the common rule:** CalKV + RazorAttention vs RazorAttention at 25%; CalKV + CAKE vs CAKE at 10%. CalKV is calibrated on Llama with the standard recipe.
  - KVzip is reported.
- **Llama-3.2-1B base:** the same two comparisons, deciding by the common rule.

## 7. Benchmarks

- **RULER at 8K on Qwen3-8B-Base,** with the official generators and metrics, 13 tasks, 100 examples per task, greedy decoding.
  - Pairs: CalKV + RazorAttention vs RazorAttention at 25%; CalKV + CAKE vs CAKE at 10%. Full attention is the reference.
  - Rule: as for RULER at 16K (registration 1). Non-inferior if the lower 95% bound of the RULER-average difference is above −2 points; superior if it is above 0.
- **LongBench English QA on Qwen3-8B (chat model, non-thinking mode):** 6 datasets, 100 examples each, with CalKV calibrated on that model by the standard recipe.
  - Pairs: CalKV + RazorAttention vs RazorAttention at 25%; CalKV + CAKE vs CAKE at 10%.
  - Rule, analogous to RULER: on the average of the six dataset scores, with a paired bootstrap over examples within each dataset. Non-inferior if the lower 95% bound of the difference is above −2 points; superior if it is above 0.

## 8. Competitors at equal memory (reported)

Attention Matching (official code) and SnapKV + VECTOR (ported) on Qwen3-0.6B-Base: on validation, then on the held-out set of Section 5, at our budgets.
