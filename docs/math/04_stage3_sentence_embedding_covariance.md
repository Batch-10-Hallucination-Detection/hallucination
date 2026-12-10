# Stage 3 · Sentence Embedding and Covariance

**Section:** `docs/math/` — Stage 3 of 4  
**Owner:** `23BQ1A42G2`  
**Role:** $K$ responses $\rightarrow K$ sentence embeddings $\rightarrow K \times K$ covariance matrix  
**Shapes:** $z_k \in \mathbb{R}^d \rightarrow Z \in \mathbb{R}^{d \times K} \rightarrow \Sigma \in \mathbb{R}^{K \times K}$

---

## Equations

1. $$z_k = h_{T_k}^l(y^k), \qquad l = \text{int}(L/2)$$
2. $$Z = [z_1, z_2, \dots, z_K]$$
3. $$\Sigma = Z^T J_d Z, \qquad J_d = I_d - \frac{1}{d}\mathbf{1}\mathbf{1}^T$$

Where:
- $h_{T_k}^l$ = layer-$l$ hidden state of the last token of response $k$
- $J_d \in \mathbb{R}^{d \times d}$ = feature centering matrix; $I_d$ identity; $\mathbf{1}$ = all-ones vector
- $L = 32$ layers, $d = 4096$

## Slide 21 Note: Eq. 4 Centering Ambiguity ($J_d$ vs $J_K$)
- With $J_d$ (feature centering, as printed in INSIDE Eq. 4), $\Sigma \in \mathbb{R}^{K \times K}$ retains full rank $K$ and $E(Y|x) \approx 8.31$ across $K \in \{3, 5, 10\}$ for random $\mathcal{N}(0, 1)$, $d = 4096$.
- With $J_K = I_K - \frac{1}{K}\mathbf{1}\mathbf{1}^T$ (centering across $K$ samples), $\Sigma$ has rank at most $K - 1$, forcing one eigenvalue to $\lambda_{\min} = \alpha = 10^{-3}$ and making $E(Y|x)$ depend directly on $K$ ($3.24$ at $K=3$, $5.28$ at $K=5$, $6.79$ at $K=10$).
- Both modes (`centering="Jd"` and `centering="Jk"`) are implemented in `backend/detection/inside_fused.py` and verified in unit tests.

## Number Check
- LLaMA-7B: $Z$ is $4096 \times 10$ and $\Sigma$ is $10 \times 10$; forming $Z^T J_d Z$ costs $K^2 d = 100 \times 4096 = 409{,}600$ multiply-adds.

**Source:** INSIDE Base §3.1, Eq. 4; Strang, *Introduction to Linear Algebra*.
