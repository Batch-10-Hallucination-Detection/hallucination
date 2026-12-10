"""
Unit & API tests for Review-2 INSIDE EigenScore + Token Log-Determinant Fused Detector,
Feature Clipping (Stage 2), J_d vs J_K centering audit (Slide 21), and ablation endpoints.
"""

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.detection.inside_fused import (
    InsideFusedDetector,
    TestTimeFeatureClipper,
    simulate_query_representations,
    tune_beta_on_validation,
    verify_slide21_centering,
    run_slide16_ablation_suite,
)


def test_feature_clipping_fifo_bank_and_clamping():
    clipper = TestTimeFeatureClipper(percentile_p=0.2, memory_bank_size=100)
    rng = np.random.RandomState(7)
    # Seed memory bank with 120 activation vectors of dim 16 -> FIFO caps at 100
    for _ in range(12):
        clipper.update_bank(rng.randn(10, 16).astype(np.float32))
    assert clipper.bank_count == 100

    # Extreme outlier neuron should be clamped by Q_0.2 / Q_99.8 thresholds
    outlier = np.ones((2, 16), dtype=np.float32) * 500.0
    clipped, count = clipper.clip(outlier, update=False)
    assert count == 32
    assert float(np.max(clipped)) < 10.0


def test_slide21_centering_jd_vs_jk_reproducibility():
    """
    Verifies Slide 21 exact finding:
      Random N(0,1), d=4096, seed=0, alpha=1e-3:
      - J_d gives E ~ 8.31 across K in {3, 5, 10}
      - J_K forces rank K-1 so smallest eigenvalue == alpha = 0.001000 and E rises with K (3.24, 5.28, 6.79)
    """
    rows = verify_slide21_centering(d=4096, seed=0, alpha=1e-3, k_values=(3, 5, 10))
    assert len(rows) == 3
    by_k = {r["K"]: r for r in rows}

    assert abs(by_k[3]["E_with_Jd"] - 8.31) <= 0.05
    assert abs(by_k[5]["E_with_Jd"] - 8.31) <= 0.05
    assert abs(by_k[10]["E_with_Jd"] - 8.32) <= 0.05

    assert abs(by_k[3]["E_with_Jk"] - 3.24) <= 0.05
    assert abs(by_k[5]["E_with_Jk"] - 5.28) <= 0.05
    assert abs(by_k[10]["E_with_Jk"] - 6.79) <= 0.05
    for k in (3, 5, 10):
        assert abs(by_k[k]["smallest_eigenvalue_with_Jk"] - 0.001) < 1e-5


def test_beta_zero_reduces_identically_to_inside_eigenscore():
    """Slide 15/16 identity: beta = 0 gives S_beta(x) == E(Y|x)."""
    det = InsideFusedDetector(alpha=1e-3, beta=0.0, use_feature_clipping=False)
    Z, tok = simulate_query_representations("What encodes PI3K?", is_hallucinated=False, k_samples=5, seed=1)
    res_b0 = det.score_query(Z, tok, beta=0.0)
    assert res_b0["fused_score_S_beta"] == res_b0["eigenscore_E"]

    res_b1 = det.score_query(Z, tok, beta=0.5)
    assert abs(res_b1["fused_score_S_beta"] - (res_b1["eigenscore_E"] + 0.5 * res_b1["s_tok_mean"])) < 1e-4


def test_validation_only_beta_tuning_and_ablation():
    val_e = np.array([1.0, 1.1, 2.0, 2.1])
    val_t = np.array([0.2, 0.3, 1.8, 1.9])
    val_y = np.array([0, 0, 1, 1])
    best_beta, val_auc = tune_beta_on_validation(val_e, val_t, val_y)
    assert best_beta >= 0.0
    assert val_auc == 1.0

    suite = run_slide16_ablation_suite(k_tradeoff_values=(3, 5, 10), seeds=(0, 1, 2))
    assert suite["execution_mode"] == "simulated"
    assert len(suite["slide16_ablation"]) == 4
    assert len(suite["k_tradeoff"]) == 3
    assert len(suite["slide21_centering_verification"]) == 3


def test_fused_eigenscore_and_ablation_api_endpoints():
    with TestClient(app) as client:
        # 1. Simulated call via API
        res_sim = client.post(
            "/api/detection/fused-eigenscore",
            json={
                "prompt": "Which gene encodes the p110alpha catalytic subunit of PI3K?",
                "k_samples": 5,
                "beta": 0.25,
                "centering": "Jd",
                "use_feature_clipping": True,
            },
        )
        assert res_sim.status_code == 200
        payload_sim = res_sim.json()["result"]
        assert payload_sim["execution_mode"] == "simulated"
        assert payload_sim["k"] == 5

        # 2. Genuine hidden-states tensor call via API
        rng = np.random.RandomState(42)
        Z = rng.randn(32, 4).tolist()
        H = [rng.randn(6, 32).tolist() for _ in range(4)]
        res_gen = client.post(
            "/api/detection/fused-eigenscore",
            json={
                "prompt": "Genuine hidden states test",
                "k_samples": 4,
                "beta": 0.5,
                "sentence_embeddings": Z,
                "token_states_list": H,
            },
        )
        assert res_gen.status_code == 200
        payload_gen = res_gen.json()["result"]
        assert payload_gen["execution_mode"] == "genuine"
        assert len(payload_gen["s_tok_per_response"]) == 4

        # 3. Ablation endpoint
        res_abl = client.get("/api/evaluation/fused-ablation")
        assert res_abl.status_code == 200
        abl = res_abl.json()
        assert len(abl["slide16_ablation"]) == 4
        assert len(abl["slide21_centering_verification"]) == 3
