# Preregistration 1: decision rules for pending tests of a calibrated compensation for KV-cache eviction

Anonymous registration (no author names in this document). Paste the sections below into the OSF
"Open-Ended Registration" summary field, or attach this file to the registration.

## 1. Purpose

This registration places on record, with an independent date, (a) a fingerprint of the project's
version-controlled research record, and (b) the decision rules of tests whose results do not yet exist.
The research studies a learned compensation ("CalKV") for tokens that key-value (KV) cache eviction
methods discard in pretrained Transformers (Qwen3-0.6B-Base, Qwen3-8B-Base).

## 2. Anchor of the research record

The project's decision rules, results and their order are kept in a private git repository.
A git commit hash commits to the full history before it, so this anchor fixes every earlier commit:
no rule or result recorded before it can be changed afterwards without changing the hash.

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

Honest scope: for tests decided before this registration, the order of "rule, then result" is
recorded only by the repository itself; this registration proves that the record existed in this
form on the registration date, not when each earlier entry was written. This includes the query-shift
evaluation on the test set (rule recorded 2026-11-30, commit a4f1968), whose results already existed
when this registration was written. For the tests in Section 4, this registration predates their results.

## 3. Common decision rule (all deciding tests)

- Metric 1, key-token NLL: the negative log-likelihood of "key tokens" (Fang et al., LongPPL) among the
  last 1,024 positions of each PG-19 document, identified once per document with the uncompressed model.
- Metric 2, exact match on synthetic tasks: single-key, multi-key and multi-value needle retrieval,
  variable tracking, common-word extraction, and a multi-turn task.
- Deciding tasks: a synthetic task decides if full attention solves it (exact match >= 0.8) and
  StreamingLLM at the same budget fails it (the paired-bootstrap lower bound of full minus StreamingLLM
  is above 0). Key-token NLL always decides.
- Pass: (lower 95% bound of the key-token NLL gain > 0 AND deciding exact-match gain >= -0.05)
  OR (lower 95% bound of the deciding exact-match gain > 0 AND key-token NLL gain >= -0.01).
- Statistics: paired bootstrap over documents (NLL) or examples (exact match), 10,000 resamples.
- Blinding: the result file of our method is committed to the repository before any competitor result
  at the same setting is read; the decision is computed after both are committed.
- Budgets are fractions of the prompt's KV cache (the cache is compressed once, after the prompt);
  CalKV's statistics are charged to its budget.

## 4. Tests registered here (no deciding result exists at registration)

T1. KVzip + CalKV vs KVzip, Qwen3-0.6B-Base, 15% of the cache, 8K tokens.
  - Recorded in the plan on 2026-11-30 (commit faf4a0e).
  - CalKV calibrated on KVzip's selection with the standard recipe: KL distillation to the full model, 200 steps plus the plateau rule.
  - Deciding by Section 3, on 20 test books and 20 examples per task; evaluation on CPU in fp32.
  - Already existing at registration: the KVzip baseline arm (run on 2026-11-28 in a sweep over all budgets; its numbers had been seen, and they prompted this test) and CalKV's calibration on training and validation books. The KVzip + CalKV test arm had not finished at registration, and none of its output had been read.

T2. RULER at 16K tokens on Qwen3-8B-Base.
  - Recorded on 2026-11-30 (commit 904cb67).
  - Official RULER generators and metrics, 13 tasks, 100 examples per task, greedy decoding.
  - Pairs: RazorAttention ± CalKV at 25%, and CAKE ± CalKV at 10%, using the 16K calibrations. Full attention is the reference; its run is already complete, and it is not part of either decision.
  - Rule: on the RULER average (the mean of the 13 task scores), with a paired bootstrap over examples within each task. Non-inferior if the lower 95% bound of the CalKV-minus-base difference is above -2 points; superior if it is above 0.

T3. KVzip on Qwen3-8B-Base, 8K tokens.
  - Recorded on 2026-11-30 (commit 904cb67).
  - KVzip baseline at 15% and 25% (reported).
  - Conditional on T1 passing: KVzip + CalKV vs KVzip at 15%, deciding by Section 3.

T4. 32K tokens on Qwen3-8B-Base, RazorAttention at 25% (window 2,048, 4 sinks).
  - Recorded on 2026-11-30 (commit 795e238); registered after the 16K results were known.
  - (a) Deciding: RazorAttention + CalKV, calibrated at 32K, vs RazorAttention. Uses 20 PG-19 test books of at least 32K tokens and 20 synthetic examples per task at 32K.
  - (b) Reported: the 16K and 8K calibrations used unchanged at 32K, vs RazorAttention.
  - A CAKE test at 32K was also registered, then deferred for budget reasons before any result existed (commit 057a13d). It will be reported as not run unless it is run later under this same rule.

## 5. Planned, not yet registered

A second registration will cover the following before they run:
- a fresh held-out test set with 100 examples per task;
- a shuffled-statistics control;
- a second model family;
- LongBench.

## 6. Data and compute

PG-19 (test and validation splits), synthetic tasks from fixed seeds, RULER (official generators),
CPU fp32 for Qwen3-0.6B, bf16 weights with fp32 attention statistics on one GPU for Qwen3-8B.
