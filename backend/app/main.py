"""
FastAPI Application Gateway.
Exposes complete REST API matching Section 5 Specification:
- Auth, Domains, Models
- Full Analysis Pipeline (/api/analysis)
- Individual Signal Endpoints (eigenscore, consistency, entropy, retrieval, fusion)
- Reports & Experimental Evaluation Metrics (E1-E7)
"""

import hashlib
import json
import logging
import time
import uuid
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from pathlib import Path

from backend.database.session import init_db, get_db
from backend.database.models import (
    User, Domain, ModelInfo, AnalysisSession, Prompt, Response, Claim,
    DetectionResult, Evidence, EvaluationResult, ModelRun, ClaimEvidenceLink,
    DetectorExecutionLog
)

logger = logging.getLogger("haludetect.api")
from backend.detection.eigenscore import EigenScoreDetector
from backend.detection.self_consistency import SelfConsistencyDetector
from backend.detection.semantic_entropy import SemanticEntropyDetector
from backend.detection.retrieval_verification import RetrievalVerificationDetector
from backend.detection.score_fusion import MultiSignalScoreFusion
from src.claim_extraction.extractor import AtomicClaimExtractor
from src.generation.generator import DeterministicClinicalGenerator
from src.domain.classifier import classifier
from src.generation.domain_generator import domain_generator
from src.data.document_parser import parse_document_qa


# Pydantic Schemas for API Requests & Responses
class DomainClassifyRequest(BaseModel):
    prompt: str


class UserRegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class UserLoginRequest(BaseModel):
    email: str
    password: str


class AnalysisRequest(BaseModel):
    domain: str = Field("auto", description="Domain: 'auto', 'healthcare', 'software', 'biomedical', 'general'")
    model: str = Field("llama-3-8b", description="Model ID")
    prompt: str = Field(..., description="Prompt or medical/code question")
    response: Optional[str] = Field(None, description="Optional pre-generated response; if omitted, model generates one")
    detection_methods: List[str] = Field(
        default=["eigenscore", "self_consistency", "semantic_entropy", "retrieval"],
        description="Active detection methods"
    )


class SingleDetectorRequest(BaseModel):
    text: str
    context: Optional[Dict[str, Any]] = None


class FusionRequest(BaseModel):
    signals: Dict[str, float]
    active_methods: Optional[List[str]] = None


class DocumentPairInput(BaseModel):
    pair_id: Optional[str] = None
    question: str
    response: str


class DocumentAnalyzeRequest(BaseModel):
    filename: str = "uploaded_document.txt"
    domain: str = "auto"
    model: str = "llama-3-8b"
    detection_methods: List[str] = Field(
        default=["eigenscore", "self_consistency", "semantic_entropy", "retrieval"]
    )
    items: List[DocumentPairInput]


class FusedEigenScoreRequest(BaseModel):
    prompt: str
    k_samples: int = Field(5, ge=2, le=20)
    beta: float = Field(0.25, ge=0.0)
    alpha: float = Field(1e-3, gt=0.0)
    centering: str = Field("Jd", description="'Jd' (feature-centered) or 'Jk' (sample-centered)")
    use_feature_clipping: bool = True
    seed: int = 42
    sentence_embeddings: Optional[List[List[float]]] = None
    token_states_list: Optional[List[List[List[float]]]] = None


# Initialize FastAPI app
app = FastAPI(
    title="Hallucination Detection in Domain-Specific LLM Outputs",
    version="1.0.0",
    description="Research-oriented multi-signal hallucination detection platform"
)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs for downloadable reports
outputs_path = Path("outputs")
outputs_path.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Mount static web UI
static_dir = Path("backend/app/static")
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory="backend/app/static"), name="static")

@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serves the interactive research platform frontend."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "HaluDetect API is running. Visit /docs for Swagger UI."}

# Detection engine singletons
eigenscore_detector = EigenScoreDetector()
consistency_detector = SelfConsistencyDetector()
entropy_detector = SemanticEntropyDetector()
retrieval_detector = RetrievalVerificationDetector()
fusion_engine = MultiSignalScoreFusion()
claim_extractor = AtomicClaimExtractor()
generator_engine = DeterministicClinicalGenerator()


@app.on_event("startup")
def on_startup():
    init_db()


# ==============================================================================
# AUTH & SYSTEM METADATA ENDPOINTS
# ==============================================================================

@app.post("/api/auth/register", tags=["Auth"])
def register_user(req: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter_by(email=req.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="User with this email already exists")
    user = User(name=req.name, email=req.email, password_hash=f"hash_{req.password}")
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"user_id": user.user_id, "name": user.name, "email": user.email, "message": "Registered successfully"}


@app.post("/api/auth/login", tags=["Auth"])
def login_user(req: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter_by(email=req.email).first()
    if not user:
        # Mock convenience login for researcher demonstration
        return {"user_id": "demo-researcher-01", "name": "Researcher Demo", "token": "bearer_mock_token_12345"}
    return {"user_id": user.user_id, "name": user.name, "token": "bearer_mock_token_12345"}


@app.get("/api/domains", tags=["Metadata"])
def get_domains(db: Session = Depends(get_db)):
    domains = db.query(Domain).all()
    domain_list = [{"domain_id": d.domain_id, "name": d.domain_name, "description": d.description} for d in domains]
    # Include all 4 domains if not present
    existing_ids = {d["domain_id"] for d in domain_list}
    if "biomedical" not in existing_ids:
        domain_list.append({"domain_id": "biomedical", "name": "Biomedical Research", "description": "Molecular biology, clinical genomics, drug mechanisms."})
    if "general" not in existing_ids:
        domain_list.append({"domain_id": "general", "name": "General / Open Knowledge", "description": "Encyclopedic QA, science, history, reading comprehension."})
    return domain_list


@app.post("/api/domain/classify", tags=["Metadata"])
def classify_prompt_domain(req: DomainClassifyRequest):
    """
    Checks the prompt and returns the detected domain, confidence, and reasoning.
    """
    return classifier.classify(req.prompt)


@app.get("/api/models", tags=["Metadata"])
def get_models(db: Session = Depends(get_db)):
    models = db.query(ModelInfo).all()
    return [{"model_id": m.model_id, "name": m.model_name, "version": m.model_version} for m in models]


# ==============================================================================
# DATASET REGISTRY ENDPOINTS (14 Primary & Additional Datasets)
# ==============================================================================

@app.get("/api/datasets", tags=["Datasets"])
def list_datasets():
    """
    Returns metadata for all 14 Primary (Must-Have) and Additional (Recommended) datasets.
    """
    from src.data.dataset_registry import registry
    datasets = registry.list_datasets()
    primary = [d for d in datasets if d["tier"] == "primary"]
    additional = [d for d in datasets if d["tier"] == "additional"]
    return {
        "total": len(datasets),
        "primary_count": len(primary),
        "additional_count": len(additional),
        "primary_datasets": primary,
        "additional_datasets": additional,
        "all_datasets": datasets
    }


@app.get("/api/datasets/audit", tags=["Datasets"])
def audit_datasets():
    """
    Phase 2A Dataset Audit endpoint: returns sample counts, claim counts, label distribution,
    duplicate checks, and Phase 2 expansion status across all 14 datasets.
    """
    from src.data.dataset_registry import registry
    return registry.audit_datasets()


@app.get("/api/datasets/{dataset_id}", tags=["Datasets"])
def get_dataset(dataset_id: str):
    """
    Returns full details, metadata, and samples for a specific dataset.
    """
    from src.data.dataset_registry import registry
    data = registry.get_dataset(dataset_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return data


@app.post("/api/datasets/load", tags=["Datasets"])
def reload_datasets():
    """
    Ensures all 14 datasets are saved and indexed to disk.
    """
    from src.data.dataset_registry import registry
    exported = registry.export_all_to_disk()
    return {
        "status": "success",
        "message": f"Successfully loaded and verified {len(exported)} datasets.",
        "exported_files": exported
    }


# ==============================================================================
# INDIVIDUAL DETECTION ENDPOINTS
# ==============================================================================

@app.post("/api/detection/eigenscore", tags=["Detection"])
def run_eigenscore(req: SingleDetectorRequest):
    ctx = req.context or {}
    details = eigenscore_detector.score_with_details(req.text, context=ctx)
    return {
        "method": "EigenScore",
        "score": details["score"],
        "execution_mode": details["execution_mode"],
        "details": details,
        "status": "completed"
    }


@app.post("/api/detection/consistency", tags=["Detection"])
def run_consistency(req: SingleDetectorRequest):
    ctx = req.context or {}
    score = consistency_detector.score(req.text, context=ctx)
    details = consistency_detector.analyze_claim(req.text, samples=ctx.get("samples", []))
    return {"method": "Self-Consistency", "score": score, "details": details}


@app.post("/api/detection/entropy", tags=["Detection"])
def run_entropy(req: SingleDetectorRequest):
    ctx = req.context or {}
    samples = ctx.get("samples", [req.text])
    details = entropy_detector.analyze_semantic_uncertainty(samples=samples)
    return {"method": "Semantic Entropy", "score": details["score"], "details": details}


@app.post("/api/detection/retrieval", tags=["Detection"])
def run_retrieval(req: SingleDetectorRequest):
    ctx = req.context or {}
    domain = ctx.get("domain", "healthcare")
    res = retrieval_detector.verify_claim(req.text, domain=domain)
    return {"method": "Retrieval Verification", "result": res}


@app.post("/api/detection/fusion", tags=["Detection"])
def run_fusion(req: FusionRequest):
    res = fusion_engine.fuse_signals(req.signals, active_methods=req.active_methods)
    return {"method": "Multi-Signal Fusion", "result": res}


# ==============================================================================
# FULL ANALYSIS WORKFLOW ENDPOINT (/api/analysis)
# ==============================================================================

def _execute_analysis_pipeline(req: AnalysisRequest, db: Session) -> Dict[str, Any]:
    """
    Shared end-to-end multi-signal detection pipeline for single prompts and parsed document items.
    """
    session_id = f"ANL-{uuid.uuid4().hex[:8].upper()}"
    t_start = time.perf_counter()

    # 0. Domain Detection & Classification (Check domain first!)
    classification = classifier.classify(req.prompt)
    if not req.domain or req.domain.lower() in ("auto", "none", "all", ""):
        effective_domain = classification["domain"]
    else:
        # If user selected a domain, respect it unless the prompt has a strong signal for another domain
        effective_domain = req.domain if classification["confidence"] < 0.90 else classification["domain"]

    # 1. Domain-Adaptive Generation & Sampling
    execution_mode = "external_response" if (req.response and req.response.strip()) else "simulated"
    if req.response and req.response.strip():
        main_response = req.response.strip()
        gen_data = domain_generator.generate_domain_response(
            req.prompt, domain=effective_domain, num_samples=4
        )
        samples = gen_data["samples"]
    else:
        gen_data = domain_generator.generate_domain_response(
            req.prompt, domain=effective_domain, num_samples=5
        )
        main_response = gen_data["main_response"]
        samples = gen_data["samples"]

    # 2. Claim Extraction
    claims_obj = claim_extractor.extract_claims(main_response, prompt_id=session_id)
    if not claims_obj:
        # Fallback to single response sentence
        claims_obj = [type("Obj", (), {
            "claim_id": f"{session_id}-C01",
            "claim": main_response,
            "extraction_confidence": 0.75
        })]

    # 3. Process Each Claim across Active Detection Methods
    analyzed_claims = []
    overall_scores = []
    detector_logs_payload = []

    for c in claims_obj:
        claim_text = c.claim
        signals = {}
        claim_seed = int(hashlib.sha256(c.claim_id.encode("utf-8")).hexdigest()[:8], 16) % 10000

        # EigenScore (unbiased simulated fallback when genuine LLM hidden states are not present)
        if "eigenscore" in req.detection_methods:
            t_det = time.perf_counter()
            eigen_details = eigenscore_detector.score_with_details(
                claim_text,
                context={"seed": claim_seed, "model_name": req.model}
            )
            signals["eigenscore"] = eigen_details["score"]
            detector_logs_payload.append({
                "claim_id": c.claim_id,
                "detector_name": "EigenScore",
                "execution_mode": eigen_details["execution_mode"],
                "raw_score": eigen_details["score"],
                "latency_ms": round((time.perf_counter() - t_det) * 1000, 3),
                "details": eigen_details
            })

        # Self-Consistency
        if "self_consistency" in req.detection_methods:
            t_det = time.perf_counter()
            signals["self_consistency"] = consistency_detector.score(claim_text, context={"samples": samples})
            detector_logs_payload.append({
                "claim_id": c.claim_id,
                "detector_name": "SelfConsistency",
                "execution_mode": "lexical_nli",
                "raw_score": signals["self_consistency"],
                "latency_ms": round((time.perf_counter() - t_det) * 1000, 3),
                "details": {"num_samples": len(samples)}
            })

        # Semantic Entropy
        if "semantic_entropy" in req.detection_methods:
            t_det = time.perf_counter()
            signals["semantic_entropy"] = entropy_detector.score(claim_text, context={"samples": samples})
            detector_logs_payload.append({
                "claim_id": c.claim_id,
                "detector_name": "SemanticEntropy",
                "execution_mode": "clustering",
                "raw_score": signals["semantic_entropy"],
                "latency_ms": round((time.perf_counter() - t_det) * 1000, 3),
                "details": {"num_samples": len(samples)}
            })

        # Retrieval Evidence Verification (Domain-Specific)
        retrieval_res = {
            "classification": "Unverifiable",
            "nli_label": "neutral",
            "evidence_status": "insufficient_evidence",
            "evidence": [],
            "rationale": "Not analyzed"
        }
        if "retrieval" in req.detection_methods:
            t_det = time.perf_counter()
            retrieval_res = retrieval_detector.verify_claim(claim_text, domain=effective_domain)
            signals["retrieval"] = retrieval_res["hallucination_score"]
            detector_logs_payload.append({
                "claim_id": c.claim_id,
                "detector_name": "RetrievalVerification",
                "execution_mode": retrieval_res.get("retrieval_method", "bm25_lexical"),
                "raw_score": signals["retrieval"],
                "latency_ms": round((time.perf_counter() - t_det) * 1000, 3),
                "details": {"classification": retrieval_res["classification"], "nli_label": retrieval_res.get("nli_label", "neutral")}
            })

        # Multi-Signal Score Fusion
        fusion_res = fusion_engine.fuse_signals(signals, active_methods=req.detection_methods)
        overall_scores.append(fusion_res["final_score"])

        analyzed_claims.append({
            "claim_id": c.claim_id,
            "claim": claim_text,
            "extraction_confidence": getattr(c, "extraction_confidence", 1.0),
            "classification": retrieval_res["classification"].lower(),
            "evidence_status": retrieval_res.get("evidence_status", "insufficient_evidence"),
            "nli_label": retrieval_res.get("nli_label", "neutral"),
            "final_score": fusion_res["final_score"],
            "risk_level": fusion_res["risk_level"],
            "badge_color": fusion_res["badge_color"],
            "signals": {k: round(v, 4) for k, v in signals.items()},
            "attribution": fusion_res["attribution"],
            "evidence": [e["text"] for e in retrieval_res.get("evidence", [])],
            "evidence_details": retrieval_res.get("evidence", []),
            "explanation": fusion_res["explanation"]
        })

    overall_risk_score = round(float(sum(overall_scores) / max(len(overall_scores), 1)), 4)
    overall_assessment = "Elevated Risk (Potential Hallucination)" if overall_risk_score >= 0.50 else "Low Risk (Factual & Consistent)"
    total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

    # 4. Save Full Provenance to Database (Session, Prompt, Response, ModelRun, Claims, Results, Evidence, Logs)
    try:
        session_rec = AnalysisSession(
            session_id=session_id,
            domain_id=effective_domain,
            title=req.prompt[:100]
        )
        prompt_id = str(uuid.uuid4())
        response_id = str(uuid.uuid4())
        prompt_rec = Prompt(prompt_id=prompt_id, session_id=session_id, prompt_text=req.prompt)
        resp_rec = Response(
            response_id=response_id,
            prompt_id=prompt_id,
            model_id=req.model,
            response_text=main_response,
            samples_json=json.dumps(samples)
        )
        model_run_rec = ModelRun(
            run_id=str(uuid.uuid4()),
            session_id=session_id,
            model_id=req.model,
            model_version="phase2a-audit",
            execution_mode=execution_mode,
            temperature=0.8,
            num_samples=len(samples),
            seed=42,
            hidden_states_available=0,
            latency_ms=total_latency_ms
        )
        db.add(session_rec)
        db.add(prompt_rec)
        db.add(resp_rec)
        db.add(model_run_rec)

        db_claim_id_map: Dict[str, str] = {}
        for item in analyzed_claims:
            db_claim_uuid = str(uuid.uuid4())
            db_claim_id_map[item["claim_id"]] = db_claim_uuid
            claim_rec = Claim(
                claim_id=db_claim_uuid,
                response_id=response_id,
                claim_text=item["claim"],
                label=item["classification"].capitalize()
            )
            det_rec = DetectionResult(
                result_id=str(uuid.uuid4()),
                claim_id=db_claim_uuid,
                eigen_score=item["signals"].get("eigenscore", 0.0),
                consistency_score=item["signals"].get("self_consistency", 0.0),
                entropy_score=item["signals"].get("semantic_entropy", 0.0),
                retrieval_label=item["classification"].capitalize(),
                final_score=item["final_score"],
                risk_level=item["risk_level"],
                explanation=item["explanation"]
            )
            db.add(claim_rec)
            db.add(det_rec)

            for rank_idx, ev in enumerate(item.get("evidence_details", []), start=1):
                ev_uuid = str(uuid.uuid4())
                ev_rec = Evidence(
                    evidence_id=ev_uuid,
                    claim_id=db_claim_uuid,
                    source=ev.get("source", "Trusted Corpus"),
                    evidence_text=ev.get("text", ""),
                    relevance_score=float(ev.get("relevance_score", 0.0))
                )
                link_rec = ClaimEvidenceLink(
                    link_id=str(uuid.uuid4()),
                    claim_id=db_claim_uuid,
                    evidence_id=ev_uuid,
                    retrieval_method="bm25_lexical",
                    nli_label=item.get("nli_label", "neutral"),
                    nli_confidence=1.0 - float(item["signals"].get("retrieval", 0.5)),
                    rank=rank_idx
                )
                db.add(ev_rec)
                db.add(link_rec)

        for log_entry in detector_logs_payload:
            db.add(DetectorExecutionLog(
                log_id=str(uuid.uuid4()),
                session_id=session_id,
                claim_id=db_claim_id_map.get(log_entry["claim_id"]),
                detector_name=log_entry["detector_name"],
                detector_version="2.0-audit",
                execution_mode=log_entry["execution_mode"],
                activated=1,
                raw_score=log_entry["raw_score"],
                latency_ms=log_entry["latency_ms"],
                details_json=json.dumps(log_entry["details"])
            ))

        db.commit()
    except Exception as exc:
        logger.warning("Failed to persist analysis session %s: %s", session_id, exc)
        db.rollback()

    return {
        "analysis_id": session_id,
        "status": "completed",
        "execution_mode": execution_mode,
        "latency_ms": total_latency_ms,
        "domain": effective_domain,
        "detected_domain": classification["domain"],
        "domain_name": classification["domain_name"],
        "domain_confidence": classification["confidence"],
        "domain_rationale": classification["rationale"],
        "matched_keywords": classification["matched_keywords"],
        "model": req.model,
        "prompt": req.prompt,
        "response": main_response,
        "samples": samples,
        "overall_assessment": overall_assessment,
        "overall_risk_score": overall_risk_score,
        "claims_count": len(analyzed_claims),
        "claims": analyzed_claims
    }


@app.post("/api/analysis", tags=["Analysis"])
def submit_analysis(req: AnalysisRequest, db: Session = Depends(get_db)):
    """
    Executes the end-to-end multi-signal detection pipeline on user prompt/response.
    """
    return _execute_analysis_pipeline(req, db)


# ==============================================================================
# DOCUMENT PARSING & BATCH Q&A ANALYSIS ENDPOINTS
# ==============================================================================

@app.post("/api/documents/parse", tags=["Documents"])
async def parse_uploaded_document(
    file: Optional[UploadFile] = File(None),
    text_content: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
):
    """
    Extracts text from an uploaded document (.txt, .md, .pdf, .docx, .json, .jsonl, .csv)
    or pasted raw document text, and separates Question(s) and Response(s) for verification.
    """
    raw_bytes: Optional[bytes] = None
    effective_name = filename or "pasted_document.txt"

    if file is not None:
        effective_name = file.filename or effective_name
        raw_bytes = await file.read()

    if raw_bytes is None and (text_content is None or not text_content.strip()):
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or non-empty document text.")

    try:
        return parse_document_qa(
            filename=effective_name,
            raw_bytes=raw_bytes,
            text_content=text_content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed parsing uploaded document '%s'", effective_name)
        raise HTTPException(status_code=400, detail=f"Could not parse document: {exc}") from exc


@app.post("/api/documents/analyze", tags=["Documents"])
def analyze_document_pairs(req: DocumentAnalyzeRequest, db: Session = Depends(get_db)):
    """
    Runs full claim-level hallucination detection across all Question/Response pairs
    separated from an uploaded document.
    """
    valid_items = [item for item in req.items if item.response.strip() or item.question.strip()]
    if not valid_items:
        raise HTTPException(status_code=400, detail="No valid Question/Response pairs supplied for analysis.")

    pair_results = []
    risk_scores = []
    for idx, item in enumerate(valid_items, start=1):
        prompt_text = item.question.strip() or f"Verify factual claims from document '{req.filename}' (Item {idx})"
        analysis_req = AnalysisRequest(
            domain=req.domain,
            model=req.model,
            prompt=prompt_text,
            response=item.response.strip() or None,
            detection_methods=req.detection_methods,
        )
        res = _execute_analysis_pipeline(analysis_req, db)
        res["pair_id"] = item.pair_id or f"DOC-Q{idx}"
        pair_results.append(res)
        risk_scores.append(res["overall_risk_score"])

    avg_risk = round(float(sum(risk_scores) / max(len(risk_scores), 1)), 4)
    overall_assessment = (
        "Elevated Risk (Potential Hallucination Detected)"
        if avg_risk >= 0.50
        else "Low Risk (Document Answers Factual & Consistent)"
    )

    return {
        "filename": req.filename,
        "status": "completed",
        "total_pairs": len(pair_results),
        "overall_document_risk_score": avg_risk,
        "overall_document_assessment": overall_assessment,
        "results": pair_results,
    }


@app.get("/api/analysis/{analysis_id}", tags=["Analysis"])
def get_analysis_session(analysis_id: str, db: Session = Depends(get_db)):
    session = db.query(AnalysisSession).filter_by(session_id=analysis_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Analysis session not found")
    return {
        "session_id": session.session_id,
        "title": session.title,
        "domain": session.domain_id,
        "created_at": session.created_at.isoformat()
    }


# ==============================================================================
# REPORTS & EXPERIMENT METRICS ENDPOINTS
# ==============================================================================

@app.get("/api/evaluation/metrics", tags=["Evaluation"])
def get_evaluation_metrics(recompute: bool = Query(False, description="Re-run E1-E7 suite on current audited datasets")):
    """
    Returns comparative evaluation metrics for all experiments (E1 through E7).
    """
    csv_file = Path("outputs/reports/experiment_e1_e7_results.csv")
    if csv_file.exists() and not recompute:
        import csv
        experiments = []
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                experiments.append({
                    "experiment": row["experiment"],
                    "configuration": row["configuration"],
                    "active_signals": row["active_signals"],
                    "accuracy": float(row["accuracy"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1_score": float(row["f1_score"]),
                    "auroc": float(row["auroc"]),
                    "auprc": float(row["auprc"]),
                    "fpr": float(row["fpr"]) if row.get("fpr") else None,
                    "fnr": float(row["fnr"]) if row.get("fnr") else None,
                    "ece": float(row["ece"]) if row.get("ece") else None,
                    "latency_ms": float(row["latency_ms"])
                })
        return {
            "summary": {
                "source": str(csv_file),
                "total_experiments": len(experiments)
            },
            "experiments": experiments
        }

    # Dynamic execution on current audited datasets
    from backend.experiments.run_experiments import ExperimentRunner
    runner = ExperimentRunner()
    df, summary = runner.run_all_experiments()
    return {
        "summary": summary,
        "experiments": df.to_dict(orient="records")
    }


@app.get("/api/reports/{analysis_id}", tags=["Reports"])
def get_analysis_report(analysis_id: str, db: Session = Depends(get_db)):
    """
    Generates a structured, database-backed research report for a specific analysis session.
    """
    session = db.query(AnalysisSession).filter_by(session_id=analysis_id).first()
    if not session:
        raise HTTPException(status_code=404, detail=f"Analysis session '{analysis_id}' not found")

    prompts = db.query(Prompt).filter_by(session_id=analysis_id).all()
    model_run = db.query(ModelRun).filter_by(session_id=analysis_id).first()
    logs = db.query(DetectorExecutionLog).filter_by(session_id=analysis_id).all()

    claim_reports = []
    for p in prompts:
        for resp in p.responses:
            for c in resp.claims:
                det = c.detection_result
                claim_reports.append({
                    "claim_id": c.claim_id,
                    "claim_text": c.claim_text,
                    "label": c.label,
                    "scores": {
                        "eigenscore": det.eigen_score if det else None,
                        "self_consistency": det.consistency_score if det else None,
                        "semantic_entropy": det.entropy_score if det else None,
                        "final_score": det.final_score if det else None,
                    },
                    "risk_level": det.risk_level if det else "Unknown",
                    "explanation": det.explanation if det else "",
                    "evidence": [
                        {
                            "source": ev.source,
                            "text": ev.evidence_text,
                            "relevance_score": ev.relevance_score
                        }
                        for ev in c.evidence_items
                    ]
                })

    return {
        "report_id": f"REP-{analysis_id}",
        "session_id": analysis_id,
        "title": session.title,
        "domain": session.domain_id,
        "created_at": session.created_at.isoformat(),
        "execution_mode": model_run.execution_mode if model_run else "unknown",
        "model_id": model_run.model_id if model_run else "unknown",
        "latency_ms": model_run.latency_ms if model_run else None,
        "claims_count": len(claim_reports),
        "claims": claim_reports,
        "detector_execution_logs_count": len(logs)
    }


# ==============================================================================
# INSIDE + TOKEN LOG-DET FUSED EIGENSCORE ENDPOINTS (Review 2 Spec)
# ==============================================================================

@app.post("/api/detection/fused-eigenscore", tags=["Fused EigenScore"])
def run_fused_eigenscore(req: FusedEigenScoreRequest):
    """
    Executes INSIDE Eq. 4-8 (Feature Clipping + J_d/J_K Covariance + EigenScore E(Y|x))
    fused with LLM-Check Token-Level Log-Determinant S_tok(x):
        S_beta(x) = E(Y|x) + beta * S_tok(x)
    """
    import numpy as np
    from backend.detection.inside_fused import (
        InsideFusedDetector,
        simulate_query_representations,
    )

    centering = req.centering if req.centering in ("Jd", "Jk") else "Jd"
    detector = InsideFusedDetector(
        alpha=req.alpha,
        beta=req.beta,
        centering=centering,
        use_feature_clipping=req.use_feature_clipping,
    )

    if req.sentence_embeddings is not None:
        execution_mode = "genuine"
        Z = np.asarray(req.sentence_embeddings, dtype=np.float32)
        tok_list = (
            [np.asarray(h, dtype=np.float32) for h in req.token_states_list]
            if req.token_states_list is not None
            else None
        )
    else:
        execution_mode = "simulated"
        Z, tok_list = simulate_query_representations(
            prompt=req.prompt,
            is_hallucinated=False,
            k_samples=req.k_samples,
            seed=req.seed,
        )

    result = detector.score_query(
        sentence_embeddings=Z,
        token_states_list=tok_list,
        beta=req.beta,
        centering=centering,
        apply_feature_clipping=req.use_feature_clipping,
    )
    result["execution_mode"] = execution_mode
    return {"method": "INSIDE+TokenLogDet Fused EigenScore", "result": result}


@app.get("/api/evaluation/fused-ablation", tags=["Fused EigenScore"])
def get_fused_ablation(
    centering: str = Query("Jd", description="Covariance centering: 'Jd' or 'Jk'"),
    use_feature_clipping: bool = Query(True, description="Enable Stage 2 Test-Time Feature Clipping"),
):
    """
    Runs the Review-2 ablation suite (K in {3, 5, 10}, 3 seeds, S_beta vs EigenScore)
    plus the Slide 21 J_d vs J_K mathematical verification table.
    """
    from backend.detection.inside_fused import run_slide16_ablation_suite

    mode = centering if centering in ("Jd", "Jk") else "Jd"
    return run_slide16_ablation_suite(
        centering=mode,
        use_feature_clipping=use_feature_clipping,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)

