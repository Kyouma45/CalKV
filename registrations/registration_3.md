# Preregistration 3: closest end-to-end competitor

Anonymous registration (no author names in this document). It adds one test to registrations 1 and 2 of the same
project.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of the test below exists at registration.

## 2. Closest end-to-end competitor (reported)

- **Gu et al. (2026), "The Gating Mechanism of KV Cache Eviction"** (arXiv 2611.07605): a gate trained end to end, with centroid compensation.
  - Uses their released Qwen3-8B gate and code (Apache-2.0), run in their own protocol: eviction continues during decoding, with their sink and window settings, budgets and centroid slots.
  - Measured on our RULER data at 8K tokens (official generators, seed 42, 13 tasks, 100 examples per task) at 75% compression (25% kept).
- **Reported side by side** with the RULER results at 8K of registration 2 (Section 7) at the same budget, stating the differences in protocol and memory accounting. No pass/fail decision.
- Their published RULER result at 8K and 75% compression (90.14; full attention 93.86) is quoted for reference.
