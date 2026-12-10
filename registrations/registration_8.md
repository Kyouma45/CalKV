# Preregistration 8: amendment to registration 2, Section 4 (training schedule of the jointly calibrated LESS arm)

Anonymous registration (no author names in this document). It amends only the training schedule of the jointly calibrated LESS arm in registration 2, Section 4, of the same project. Everything else in registration 2 is unchanged.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of the retrained arm exists at registration.

## 2. Why the amendment

Registration 2 compares LESS (Dong et al., 2024) fitted layer by layer, as published, with LESS "calibrated jointly with our recipe". Our recipe is Adam at learning rate 3·10⁻⁴ with cosine decay to zero over 200 steps, extended while validation KL improves by more than 1%. On Qwen3-0.6B-Base with RazorAttention at 15%, that joint run did not train:

- Its validation KL moved from 0.1054 to 0.1034 (−2%) and stopped by the plateau rule.
- LESS initialises two scalars at 10⁻⁴, so every gradient carries a factor of about 10⁻⁸.
- Most parameters did not move from their initial values. The run's total movement budget, the sum of the learning rate over its steps, was about 0.03.
- The layer-local arm used LESS's own schedule (learning rate 10⁻³, halved every 10 epochs, 2,560 steps; budget about 1.2) and trained normally (−48% in its loss).

The run is reported as "did not train". The fix below was chosen from this diagnosis alone; no result of a retrained arm existed.

## 3. Amended training schedule (joint LESS arm only)

- Adam at learning rate 10⁻³, halved every 640 steps.
- A fixed 2,560 steps of one book each: the same number of optimiser steps and the same learning-rate schedule as the layer-local arm. No plateau rule; the final weights are used.
- Everything else as in the earlier joint run:
  - the LESS module and its initialisation;
  - RazorAttention at 15% with its compensation token dropped and its window shortened by 4 tokens, as in the layer-local arm;
  - the KL objective at 512 positions per step;
  - the training and validation books.
- Validation KL every 25 steps, with the optimiser state checkpointed.
- **Early stop for a non-training run:** if at step 200 the validation KL is not at least 10% below the run's own step-0 value, the run stops and is reported as "did not train". No further retuning.
- **Evaluation and report:** validation (as in registration 2), then the fresh held-out set of registration 2, Section 5, for both LESS arms.
  - Reported with paired bootstrap intervals (10,000 resamples) against the layer-local arm, RazorAttention and CalKV.
  - No pass/fail decision. Both LESS arms are reported whatever the outcome.
