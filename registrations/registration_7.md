# Preregistration 7: amendment to registration 6, Section 2 (regression used to measure the shift)

Anonymous registration (no author names in this document). It amends only Section 2 of registration 6 of the same project, before any result of that section on test data exists. Everything else in registration 6 is unchanged.

## 1. Anchor of the research record

- Commit (HEAD at registration): `<HEAD-HASH>`
- SHA-256 of the plan file `docs/PLAN.md` at that commit: `<PLAN-SHA256>`

No result of registration 6, Section 2, on test books exists at registration. No test book has been used for this section.

## 2. Why the amendment

A smoke run of Section 2 on validation books only (Qwen3-0.6B-Base, RazorAttention at 25%, 2,048 tokens, 10 books to choose the penalty and 10 held out) showed that the registered penalty grid does not work as intended:

- The grid {10^−2, …, 10^4} is absolute. The scale of the residual stream grows with depth, so in deep layers even the largest value barely regularises.
- The penalty chosen was the top of the grid in most layers, with the cross-validation error still falling there.
- In the deepest layers the held-out prediction was worse than predicting zero.

The fix below was chosen by two fit diagnostics only, fixed before the corrected smoke ran:

- (a) the selected penalty lies inside the grid in most layer-and-condition pairs;
- (b) the held-out prediction is no worse than predicting zero in every layer and condition.

The value of the share S was not used. Corrected smoke (same validation-only setup): (a) holds in 56 of 56 and (b) in 56 of 56 layer-and-condition pairs, with κ = 1 or 10 everywhere. The registered grid had selected its top value in 44 of 56, and ten layers were worse than predicting zero. Code: `--penalty relative --intercept` (commit e981a40).

## 3. Amended definition (replaces the "Predictable part" item of registration 6, Section 2)

For each test book and condition (E: the eviction method alone; C: with CalKV) and each layer ℓ, a ridge regression with an unpenalised intercept is fitted on the other 19 test books (leave-one-book-out). Let X = h_ℓ(full) and Y = δ_ℓ.

- **Fit:** W = (X̃ᵀX̃ + λI)⁻¹ X̃ᵀỸ on the centred training data X̃ = X − μ_X and Ỹ = Y − μ_Y.
- **Prediction for the held-out book:** p = (X − μ_X) W + μ_Y.
- **Penalty:** λ = κ · trace(X̃ᵀX̃) / D, where D is the model width.
- **Choosing κ:** κ is chosen per layer and condition, before any test book is used, by leave-one-book-out cross-validation on the 20 validation books over the grid {10^−2, 10^−1, …, 10^4}, minimising held-out ‖δ − p‖².
- **Everything else** in Section 2 is unchanged: the quantities reported, the share S = R_p / (R_p + R_r), the cross term, the 75% / 25% reading and the document-bootstrap interval.
- Diagnostics (a) and (b) are reported for the test books as well.
