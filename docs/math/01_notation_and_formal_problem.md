# Notation and Formal Problem

**Section:** `docs/math/` — Foundations §1–2  
**Owner:** `23BQ1A42D8`

---

## 1. Symbol Table

| Symbol | Meaning | Shape or Range |
| :--- | :--- | :--- |
| $x, y^k$ | Prompt; $k$-th sampled response | Token sequences, $k = 1, \dots, K$; baseline $K = 10$ |
| $h_t^l$ | Hidden state of token $t$ at layer $l$ | $\mathbb{R}^d$; $d = 4096$, $L = 32$ (LLaMA-7B) |
| $z_k, Z$ | Sentence embedding; embedding matrix | $z_k \in \mathbb{R}^d$; $Z \in \mathbb{R}^{d \times K}$ |
| $\Sigma, \lambda_i$ | Covariance matrix; its eigenvalues | $\Sigma \in \mathbb{R}^{K \times K}$; $\lambda_i \ge \alpha > 0$ |
| $\alpha, p, N$ | Ridge term; clipping percentile; memory-bank size | $\alpha = 10^{-3}$; $p = 0.2\%$; $N = 3000$ tokens |
| $H_k, n_k, \beta$ | Token-state matrix; token count; fusion weight (ours) | $H_k \in \mathbb{R}^{n_k \times d}$; $\beta \ge 0$ |

---

## 2. Formal Problem Statement

- **Task:** Given question $x$ and $K$ sampled responses, output a scalar score $S(x)$; high $S$ flags a likely wrong answer.
- **Data Assumptions:**
  - No training or fine-tuning.
  - Open-domain QA sets as in INSIDE (CoQA, SQuAD, NQ, TriviaQA), domain-specific BioASQ questions (ours), PreciseWikiQA (HalluLens, 2025) as leakage-limited control.
  - Decoding settings: $\tau = 0.5$, $\text{top-}p = 0.99$, $\text{top-}k = 5$.
  - $\beta$ and decision thresholds chosen on a **validation split only**.
- **Objective:**
  $$\max_{\beta \ge 0} \text{AUROC}(S_\beta) \quad \text{with} \quad S_\beta(x) = E(Y|x) + \beta \cdot S_{\text{tok}}(x)$$
  Setting $\beta = 0$ reduces to the INSIDE baseline.
- **Metric:**
  $$\text{AUROC} = P(S(x^-) > S(x^+))$$
  where $x^-$ is a wrongly answered question and $x^+$ is a correctly answered question; PCC evaluated as in INSIDE.
- **Measurable Hypothesis:**
  $$\text{AUROC}(\text{fused}, K=5) \ge \text{AUROC}(\text{EigenScore}, K=10) - 1\,\text{s.d. (over 3 seeds)}$$
