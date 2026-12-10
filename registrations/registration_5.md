# Preregistration 5: what the learned correction repairs, whether it stacks with an adapter, and its cost at larger batch

Anonymous registration (no author names in this document). It adds four tests to registrations 1–4 of the same
project. It uses the conventions of registration 2 (Section 2) and, where stated, its pre-stated reading (Section 3).

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of any test below exists at registration.

## 2. Statistics controls on the test set (reported, with registration 2's pre-stated reading)

Registration 2's controls M1 (shuffled statistics) and M2a (constant statistics) were run on validation data. Here
they are repeated on the test set.

- **Model and data:** Qwen3-8B-Base, 8K tokens, the test books and test seeds of our main Qwen3-8B evaluation (20 each).
- **Settings:** RazorAttention at 25% (main) and CAKE at 10% (secondary), each with its existing CalKV calibration, unchanged. Evaluation only.
- **Variants:**
  - M1: each head's (count, mean key, mean value) is taken from another test document (a cyclic-shift derangement; same layer, head and budget).
  - M2a: per-head mean statistics over the same 16 PG-19 training books as in registration 2.
- **Reported:**
  - the share of CalKV's key-token NLL gain over the base method that each variant keeps, with a paired bootstrap interval (10,000 resamples over documents);
  - CalKV with its own statistics vs M1.
- **Reading:** as pre-stated in registration 2.
  - At least 75% kept: the correction mainly repairs the distribution shift caused by eviction.
  - At most 25%: the discarded content matters.
  - Otherwise: mixed.

## 3. Kept versus evicted evidence (reported analysis)

**Question:** is the gain largest where the full model's evidence for a key token survived eviction, or where it was evicted?

- **Models and settings (test books, existing calibrations, evaluation only):**
  - Qwen3-8B-Base: RazorAttention at 25% and CAKE at 10%.
  - Qwen3-0.6B-Base: RazorAttention at 15% and CAKE at 10%.
- **Key tokens:** the same key tokens as in the main evaluation (identified once per document with the full model).
- **Kept evidence share** m_t of key token t, computed from the full model and the method's keep mask only, before any CalKV output is read:
  - Take the full model's attention at the query position that predicts t, over the prompt positions after the 4 sinks. The scored continuation is not part of the prompt.
  - m_t = the fraction of that attention mass, summed over all layers and query heads, that falls on positions kept by the corresponding KV head. Each query head is mapped to its KV head (grouped-query attention).
  - Positions a method always keeps (RazorAttention's recent window, CAKE's observation window, all positions of RazorAttention's protected heads) count as kept.
- **Per-token gain:** NLL of t under the base method minus NLL under the base method + CalKV.
- **Primary analysis:**
  - Split the key tokens of each model and setting into terciles of m_t.
  - Report the mean gain in each tercile.
  - Report the difference between the top and bottom terciles, with a paired bootstrap interval over documents (10,000 resamples).
- **Secondary:**
  - the Spearman correlation between m_t and the per-token gain;
  - mean m_t per method (RazorAttention vs CAKE).
- **Pre-stated reading:**
  - If the top-minus-bottom difference has a 95% interval above 0, the gain concentrates where evidence was kept.
  - If its interval is below 0, the gain concentrates where evidence was evicted (consistent with restoring lost content).
  - Otherwise: no concentration.

## 4. CalKV stacked with an equal-parameter adapter (reported)

- **Model and setting:** Qwen3-8B-Base, RazorAttention at 25%, 8K tokens.
- **Arm:** CalKV plus registration 2's decode-time LoRA adapter (q, k, v and o of all layers, rank 41), calibrated jointly with the standard recipe from fresh initialization. The stacked arm has about twice the trained parameters of either module alone; this is reported.
- **Evaluation:** validation, then test. LoRA alone (registration 2's M3a calibration, unchanged) is also evaluated on test.
- **Contrasts** (key-token NLL, paired bootstrap over documents, 10,000 resamples):
  - stacked vs CalKV;
  - stacked vs LoRA.
- **Reading:**
  - If both contrasts have 95% intervals above 0, the two add up.
  - Otherwise, reported as measured.
- Exact match on the deciding tasks is reported for all three.

## 5. Speed and memory at larger batch (reported)

- **Setting:** Qwen3-8B-Base in bf16, one GPU, real decoding from a compressed cache.
- **Arms:**
  - full attention;
  - RazorAttention at 25%, ± CalKV;
  - CAKE at 10%, ± CalKV;
  - RazorAttention + the decode-time LoRA adapter, unmerged and merged.
- **Grid:** batch sizes 1, 8 and 32, at 16K and 32K tokens.
- **Batches:** a batch is B different validation documents of the same length.
  - Each prompt is prefilled exactly and compressed one at a time; its full cache is released right after compression.
  - The B sequences then decode together.
  - Kept sets that differ across the batch (CAKE) are padded within the batch to the largest kept count per head, and the padding is reported.
  - A configuration whose decoding cache does not fit in GPU memory is reported as out of memory.
- **Implementation changes, each checked for fp32 parity with the simulated evaluation before any timing:**
  - CalKV's readout skips heads that evict nothing (RazorAttention's protected heads);
  - a batched cache layout;
  - the full prompt cache is released right after compression, so peak memory reflects the compressed method.
- **Metrics:**
  - median decoding time per step over 128 steps after 8 warm-up steps, as the median of 3 separate runs;
  - throughput (tokens per second);
  - peak memory above the weights;
  - cache held.
- **No pass/fail decision.**
