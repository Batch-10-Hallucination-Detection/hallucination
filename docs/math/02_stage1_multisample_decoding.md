# Stage 1 · Multi-Sample Decoding

**Section:** `docs/math/` — Stage 1 of 4  
**Owner:** `23BQ1A42D8`  
**Role:** Question $x \rightarrow K$ sampled responses $y^1, \dots, y^K$  
**Shapes:** $x \in V^m \rightarrow y^k \in V^{T_k}$, $k = 1, \dots, K$; $h_t^l \in \mathbb{R}^d$

---

## Equations

1. $$p(y_t \mid y_{<t}, x) = \text{softmax}(W h_t^L / \tau)$$
2. $$y_t^k \sim p_{\text{top-}p,\, \text{top-}k}(\cdot \mid y_{<t}^k, x), \qquad k = 1, \dots, K$$
3. $$Y = [y^1, \dots, y^K]$$

Where:
- $p$ = next-token distribution over vocabulary $V$; $W \in \mathbb{R}^{|V| \times d}$
- $h_t^L \in \mathbb{R}^d$ = last-layer hidden state; $\tau = 0.5$
- $\text{top-}p = 0.99$, $\text{top-}k = 5$, baseline $K = 10$ (ablated for $K \in \{3, 5, 10\}$)

## Number Check
- $d = 4096$, $K = 10$: ten decoding passes per question.
- With $20$ tokens per answer (assumed): $10 \times 20 = 200$ generated tokens $\approx 2 \times 6.74\text{ B} \times 200 \approx 2.7\text{ TFLOP}$.
- At $K = 5$: $1.35\text{ TFLOP}$ ($-50\%$ decoding cost).

**Source:** INSIDE Base §2 & §4.1; Goodfellow et al., Deep Learning §6.2.2 (softmax).
