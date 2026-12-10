# Preregistration 6: measuring the shift, same-model comparison with the closest competitor, LongBench, budget transfer and a third model size

Anonymous registration (no author names in this document). It adds five tests to registrations 1–5 of the same project and uses the conventions of registration 2 (Section 2) unless stated otherwise. It is the last registration of this project before submission; nothing beyond it will be added.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of any test below exists at registration.

## 2. Direct measurement of the shift (reported, with a pre-stated reading)

- **Settings:** test books (20), existing calibrations, evaluation only.
  - Qwen3-0.6B-Base, RazorAttention at 15%: CPU, fp32.
  - Qwen3-8B-Base, RazorAttention at 25%: GPU, bf16 with fp32 statistics.
- **Quantity.** At every layer ℓ and every scored position (the last 1,024 tokens of each book), the difference δ_ℓ = h_ℓ(compressed) − h_ℓ(full), where h_ℓ is the output of decoder layer ℓ (the residual stream after the layer). It is computed under two conditions: E, the eviction method alone; C, the eviction method with CalKV.
- **Predictable part.** For each test book and condition, a ridge regression from h_ℓ(full) to δ_ℓ is fitted on the other 19 test books (leave-one-book-out). Its prediction p for the held-out book is the predictable part; r = δ − p is the book-specific part.
  - The ridge penalty is chosen per layer and per condition, before any test book is used, by leave-one-book-out cross-validation on the 20 validation books over the fixed grid {10^−2, 10^−1, …, 10^4} (minimum held-out ‖δ − p‖²). It is then fixed for the test books.
- **Reported, per layer and summed over layers, positions and books:**
  - ‖δ‖², ‖p‖² and ‖r‖² under E and C;
  - the predictable reduction R_p = Σ(‖p_E‖² − ‖p_C‖²) and the book-specific reduction R_r = Σ(‖r_E‖² − ‖r_C‖²);
  - the cross term Σ 2(⟨p_E, r_E⟩ − ⟨p_C, r_C⟩), since out-of-fold predictions are not orthogonal to their residuals.
- **Reading,** on the share S = R_p / (R_p + R_r), summed over layers, positions and books:
  - if S is at least 75%, the measurement supports "calibration mainly repairs a systematic shift";
  - at most 25%: it contradicts it;
  - otherwise: mixed.
  - This is a point-estimate rule; a document-bootstrap interval is reported with it.

## 3. One calibration at several budgets (reported)

- Qwen3-0.6B-Base (CPU, fp32): the RazorAttention 15% calibration, evaluated unchanged at 25%, 35% and 50%.
- Qwen3-8B-Base (GPU): the RazorAttention 25% calibration, evaluated unchanged at 35% and 50%.
- Test books and test seeds; key-token NLL and exact match.
- **Reported:**
  - the gain over RazorAttention at the target budget;
  - the share of the gain of the calibration made for that budget (existing results);
  - both with paired bootstrap intervals (10,000 resamples).

## 4. Same-model comparison with Gu et al. (reported)

- **Model:** the post-trained Qwen3-8B used in registration 3 (`Qwen/Qwen3-8B`, the same revision), thinking off.
  - RazorAttention's protected heads are identified on it with the fixed 10% rule.
  - CalKV is calibrated on it with the standard recipe (PG-19 training books, 8K tokens) for RazorAttention at 25% and KVzip at 25%.
- **Data and format:** the RULER set of registration 3 (our official-generator data at 8K tokens, seed 42, 13 tasks, 100 examples each), greedy decoding. We reproduce exactly the token sequence their harness built in registration 3: the chat template with thinking off, split at their separator, with the context part and the question part (question, template suffix and answer prefix) tokenized separately and concatenated.
- **Protocol:** ours, as in registration 2, Section 7: the whole prompt, including the question, is prefilled exactly and compressed once, and the answer is decoded from the compressed cache. Their run compressed the context part only; this is listed among the stated differences.
- **Arms, all on the same GPU:** full attention; RazorAttention 25% ± CalKV; KVzip 25% ± CalKV.
  - Our arms are committed before the RazorAttention and KVzip arms are read.
- **Scoring:** the official RULER metric.
- **Reported:** each arm's drop from this model's full attention in our protocol, side by side with Gu et al.'s drop from registration 3 (0.80 points). The remaining differences (protocol, including what is compressed; memory accounting) are stated. No pass/fail decision.

## 5. LongBench (registration 2, Section 7, now run as registered)

- **Model and calibrations:** the post-trained Qwen3-8B of Section 4, non-thinking.
  - CalKV calibrated on it with the standard recipe at 8K for RazorAttention at 25% (shared with Section 4) and CAKE at 10%.
- **Data:** the six English QA datasets of LongBench (NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMultihopQA, MuSiQue), 100 examples each (the first 100 of each test set).
  - As in LongBench's prediction script, the LongBench-templated prompt is truncated in the middle to 16,384 tokens and then wrapped in the chat template; maximum new tokens and metrics (F1) as in LongBench.
- **Protocol:** the prompt is prefilled exactly, compressed once, and the answer is decoded greedily from the compressed cache.
- **Pairs:** CalKV + RazorAttention vs RazorAttention at 25%; CalKV + CAKE vs CAKE at 10%. Full attention is the reference.
- **Rule** (registration 2, unchanged): on the average of the six dataset scores, with a paired bootstrap over examples within each dataset:
  - non-inferior if the lower 95% bound of the difference is above −2 points;
  - superior if it is above 0.
- Our arms are committed before the comparators are read.

## 6. A third model size for the statistics control (reported, with registration 2's reading)

- **Model and setting:** Qwen3-14B-Base, RazorAttention at 25% (protected heads identified with the fixed 10% rule), 8K tokens.
  - CalKV is calibrated with the standard recipe.
- **Evaluation** (test books and test seeds, as in registration 5, Section 2):
  - RazorAttention;
  - CalKV with its own statistics;
  - another document's statistics (cyclic-shift derangement);
  - average statistics of the same 16 training books.
- **Reported:**
  - CalKV's gain over RazorAttention;
  - each variant's share of that gain, with registration 2's reading (≥ 75%: shift repair; ≤ 25%: content matters; otherwise mixed);
  - the content share (one minus the shuffled share), with document-bootstrap intervals.
- **Pre-stated reading of the size trend:**
  - if the 14B content share is at or below the upper bound of the Qwen3-8B test-set interval for RazorAttention at 25% (registration 5, Section 2: 27%), it is described as not growing beyond 8B;
  - if it is above that bound, as growing with size.

## 7. Common conditions

- **Environment:** before the first run on each GPU instance, the environment check of registration 5's hand-offs: Qwen3-8B-Base, RazorAttention at 25%, 8K, test books, key-token NLL within 0.01 of 1.3593, with identical key-token counts. If the check fails, nothing runs.
- **Recording:** GPU model, driver, CUDA and library versions are recorded in every result file.
- **Not run:** a test that cannot be completed before the experiment freeze (5 January 2027) is reported as not run, with the reason.
