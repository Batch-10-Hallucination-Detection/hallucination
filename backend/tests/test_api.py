"""
FastAPI route tests using TestClient.
"""

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.database.session import init_db

@pytest.fixture(scope="session", autouse=True)
def setup_database():
    init_db()

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_get_domains(client):
    response = client.get("/api/domains")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 2
    domain_ids = [d["domain_id"] for d in data]
    assert "healthcare" in domain_ids
    assert "software" in domain_ids


def test_get_models(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 1


def test_single_detection_endpoints(client):
    # Test EigenScore
    res_e = client.post("/api/detection/eigenscore", json={"text": "Metformin starting dose is 500 mg."})
    assert res_e.status_code == 200
    assert "score" in res_e.json()

    # Test Self-Consistency
    res_c = client.post("/api/detection/consistency", json={
        "text": "Metformin starting dose is 500 mg.",
        "context": {"samples": ["Start with 500 mg.", "Dose is 500 mg daily."]}
    })
    assert res_c.status_code == 200

    # Test Semantic Entropy
    res_se = client.post("/api/detection/entropy", json={
        "text": "Capital is Canberra.",
        "context": {"samples": ["Canberra is capital.", "Sydney is capital."]}
    })
    assert res_se.status_code == 200

    # Test Retrieval
    res_r = client.post("/api/detection/retrieval", json={
        "text": "The recommended starting dose of metformin is 500 mg orally twice daily.",
        "context": {"domain": "healthcare"}
    })
    assert res_r.status_code == 200
    assert res_r.json()["result"]["classification"] == "Supported"


def test_full_analysis_workflow(client):
    payload = {
        "domain": "healthcare",
        "model": "llama-3-8b",
        "prompt": "What is the recommended starting dose of metformin?",
        "detection_methods": ["eigenscore", "self_consistency", "semantic_entropy", "retrieval"]
    }
    response = client.post("/api/analysis", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert "execution_mode" in data
    assert "claims" in data
    assert len(data["claims"]) >= 1
    assert "overall_assessment" in data
    assert "overall_risk_score" in data

    # Verify persisted report retrieval (Phase 2A)
    report_res = client.get(f"/api/reports/{data['analysis_id']}")
    assert report_res.status_code == 200
    report_data = report_res.json()
    assert report_data["session_id"] == data["analysis_id"]
    assert report_data["claims_count"] == len(data["claims"])


def test_dataset_audit_and_domain_classify(client):
    audit_res = client.get("/api/datasets/audit")
    assert audit_res.status_code == 200
    audit_data = audit_res.json()
    assert audit_data["total_datasets"] == 14
    assert audit_data["duplicate_claims_count"] == 0

    cls_res = client.post("/api/domain/classify", json={"prompt": "Patient had an adverse drug reaction to metformin."})
    assert cls_res.status_code == 200
    assert cls_res.json()["domain"] == "healthcare"


def test_get_evaluation_metrics(client):
    response = client.get("/api/evaluation/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "experiments" in data
    assert len(data["experiments"]) == 7
    exp_ids = [e["experiment"] for e in data["experiments"]]
    assert exp_ids == ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]


def test_document_parse_and_analyze_endpoints(client):
    doc_text = (
        "Question: What is the initial dose of metformin?\n"
        "Response: The recommended starting dose of metformin is 500 mg orally twice daily.\n\n"
        "Question: Does PostgreSQL logical replication sync sequences?\n"
        "Response: PostgreSQL logical replication automatically synchronizes all serial sequences in real time."
    )
    parse_res = client.post(
        "/api/documents/parse",
        data={"filename": "sample.txt", "text_content": doc_text},
    )
    assert parse_res.status_code == 200
    parsed = parse_res.json()
    assert parsed["pairs_count"] == 2
    assert parsed["pairs"][0]["question"].startswith("What is the initial dose")
    assert "500 mg" in parsed["pairs"][0]["response"]

    analyze_res = client.post(
        "/api/documents/analyze",
        json={
            "filename": "sample.txt",
            "domain": "auto",
            "model": "llama-3-8b",
            "items": [
                {"pair_id": p["pair_id"], "question": p["question"], "response": p["response"]}
                for p in parsed["pairs"]
            ],
        },
    )
    assert analyze_res.status_code == 200
    analyzed = analyze_res.json()
    assert analyzed["total_pairs"] == 2
    assert len(analyzed["results"]) == 2
    assert analyzed["results"][0]["domain"] == "healthcare"
    assert analyzed["results"][1]["domain"] == "software"


