# Stage 4 · EigenScore

**Section:** `docs/math/` — Stage 4 of 4  
**Owner:** `23BQ1A42D7`  
**Role:** $K \times K$ covariance $\Sigma \rightarrow$ one scalar hallucination score  
**Shapes:** $\Sigma \in \mathbb{R}^{K \times K} \rightarrow E(Y|x) \in \mathbb{R}$

---

## Equations

1. $$E(Y|x) = \frac{1}{K} \log \det(\Sigma + \alpha I_K)$$
2. $$E(Y|x) = \frac{1}{K} \sum_{i=1}^K \log \lambda_i$$
3. $$H_{\text{de}}(X) = \frac{1}{2}\log\det(\Sigma) + \frac{d}{2}\log(2\pi e) = \frac{1}{2}\sum_i \log \lambda_i + C$$

Where:
- $\lambda_i$ = eigenvalues of $\Sigma + \alpha I_K$; ridge $\alpha = 10^{-3}$ ensures full rank
- $H_{\text{de}}$ = differential entropy of $X \sim \mathcal{N}(\mu, \Sigma)$
- High $E(Y|x)$ $\implies$ diverse sampled responses $\implies$ likely hallucination

## Number Check
- Two responses, $\lambda = (4, 0.001)$: $E = \frac{1}{2}(\ln 4 + \ln 0.001) = \frac{1}{2}(1.386 - 6.908) = -2.76$.
- Disagreeing responses, $\lambda = (4, 4)$: $E = \ln 4 = 1.386$. Higher score indicates greater semantic divergence.

**Source:** INSIDE Base §3.1, Eq. 5–7; Cover & Thomas, *Elements of Information Theory*, ch. 8.
