# Stage 2 · Test-Time Feature Clipping

**Section:** `docs/math/` — Stage 2 of 4  
**Owner:** `23BQ1A42E5`  
**Role:** Penultimate/middle-layer activations $h \rightarrow \text{clipped activations } \text{FC}(h)$  
**Shapes:** $h \in \mathbb{R}^d \rightarrow \text{FC}(h) \in \mathbb{R}^d$; FIFO memory bank $B \in \mathbb{R}^{N \times d}$

---

## Equations

1. $$\text{FC}(h)_j = \begin{cases} h_{\min,j}, & \text{if } h_j < h_{\min,j} \\ h_j, & \text{if } h_{\min,j} \le h_j \le h_{\max,j} \\ h_{\max,j}, & \text{if } h_j > h_{\max,j} \end{cases}$$
2. $$h_{\min,j} = Q_p(B_{:,j}), \qquad h_{\max,j} = Q_{100-p}(B_{:,j})$$
3. $$B \leftarrow \text{FIFO}(B, h), \qquad |B| = N$$

Where:
- $j = 1, \dots, d$ is the neuron index; $Q_q$ = $q$-th percentile of memory-bank column $j$
- $p = 0.2\%$, $N = 3000$ token embeddings
- $h_{\min}, h_{\max} \in \mathbb{R}^d$ per-neuron thresholds

## Number Check
- Memory bank $N \times d = 3000 \times 4096 = 12{,}288{,}000$ values $\approx 49.2\text{ MB}$ in `fp32`.
- With $p = 0.2\%$ at each tail, $\approx 0.4\%$ of neurons are clipped: $0.004 \times 4096 \approx 16$ per token.

**Source:** INSIDE Base §3.2 Eq. 8; $p$ and $N$ from §4.1.
