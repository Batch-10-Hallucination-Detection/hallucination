# Mechanism, Prediction, Carry-Over, and Cost Analysis

**Section:** `docs/math/` — Delta & Checkpoints 1–4  
**Owner:** `23BQ1A42D8`

---

## 1. The Delta in the Detection Score (Slide 15 & 22)

- **Baseline (INSIDE, Chen et al., 2024):**
  $$E(Y|x) = \frac{1}{K}\log\det(\Sigma + \alpha I_K)$$
- **Ours (Fused Score adding LLM-Check Hidden Score):**
  $$S_\beta(x) = E(Y|x) + \beta \cdot S_{\text{tok}}(x)$$
  $$S_{\text{tok}}(x) = \frac{1}{K}\sum_{k=1}^K s_{\text{tok}}(y^k), \qquad s_{\text{tok}}(y^k) = \frac{1}{n_k}\log\det(H_k H_k^T + \alpha I_{n_k})$$
  where $H_k \in \mathbb{R}^{n_k \times d}$ is the token hidden-state matrix of sampled response $y^k$ and $\beta \ge 0$.
- Removing our change ($\beta = 0$) returns INSIDE's Eq. (5) $E(Y|x)$ identically.

---

## 2. Mechanism (Slide 17)

1. Baseline gives one number built from only $K$ eigenvalues of a $K \times K$ covariance matrix (noisy entropy estimate when $K$ is small, e.g., $K \le 5$).
2. Adding the token-level term introduces $n_k$ log-singular-value terms per response:
   $$S_\beta(x) = \frac{1}{K}\sum_{i=1}^K \log \lambda_i + \beta \cdot \frac{1}{K}\sum_{k=1}^K \frac{1}{n_k}\sum_{j=1}^{n_k} \log(\sigma_{k,j}^2 + \alpha)$$
3. Gain is expected to be largest at small $K$ ($K \le 5$) and on long-form / domain-specific answers (large $n_k$, e.g., BioASQ), and smallest on 1–2 word QA.

---

## 3. Cost Comparison (Slide 19)

| Quantity | Baseline ($K = 10$) | Ours ($K = 5$) | Change |
| :--- | :--- | :--- | :--- |
| Parameters | 0 trained, 0 tuned | 0 trained, 1 tuned scalar ($\beta$) | +1 scalar |
| Decode Compute (20 tok/resp) | $K \cdot 2Pn \approx 2.70\text{ TFLOP}$ | $K \cdot 2Pn \approx 1.35\text{ TFLOP}$ | $-1.35\text{ TFLOP}$ ($-50\%$) |
| Scoring Cost | $K^2 d = 0.41\text{ M MAC}$ | $K \cdot n_k^2 d = 8.2\text{ M MAC}$ ($\approx 15.6\text{ MFLOP}$) | $\approx 0.001\%$ of decode |
| Embedding Memory | $Z: 0.16\text{ MB}$; bank $49.2\text{ MB}$ | $Z: 0.08\text{ MB} + H_k: 0.33\text{ MB}$; bank $49.2\text{ MB}$ | $+0.25\text{ MB}$ |

---

## 4. What Carries Over & What Needs Re-Checking (Slides 20–21)

- **Carries Over Unchanged:** Differential entropy equivalence, middle-layer embeddings ($l = \text{int}(L/2)$), percentile Feature Clipping, AUROC evaluation, zero model training.
- **Changes Across Settings:**
  - Open-domain QA $\rightarrow$ BioASQ life-sciences + PreciseWikiQA (control).
  - Refusals in instruction-tuned models (e.g., Llama-3.1-8B-Instruct) reported separately from attempted answers.
  - Feature Clipping memory-bank thresholds re-fitted per model; FC on/off ablated.
  - Centering $J_d$ vs $J_K$ settled explicitly (`centering="Jd"` default).
