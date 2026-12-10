# Preregistration 4: the best selector-plus-compensation pair when questions arrive after compression

Anonymous registration (no author names in this document). It adds one test to registrations 1–3 of the same
project and uses the conventions of registration 2.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No KVzip + CalKV result on these tasks exists at registration. The comparison arms on the test seed (KVzip, RazorAttention + CalKV) were reported earlier; on the fresh held-out set, KVzip + CalKV runs before KVzip.

## 2. KVzip + CalKV on the query-shift tasks (reported)

- **Model and method:** Qwen3-0.6B-Base, KVzip at 15% of the cache with CalKV.
  - Uses the existing calibration of registration 1's test T1, unchanged.
  - Evaluation only, on CPU in fp32.
- **Tasks:** four facts placed in different quarters of the context and asked in successive turns, with the cache compressed either after the first question or before any question; plus the multi-turn task.
- **Data:** the test seed with 20 examples per task, exactly as in our earlier query-shift evaluation on the test set. If the fresh held-out set's query-shift tasks (seed 9, 100 examples) are evaluated for the other methods, also there.
- **Contrasts,** with paired bootstraps over examples (10,000 resamples):
  - KVzip + CalKV vs KVzip;
  - KVzip + CalKV vs RazorAttention + CalKV.

  The main contrast is the no-question-visible condition, with per-turn exact match reported.
- **No pass/fail decision.** The result is reported as measured.
