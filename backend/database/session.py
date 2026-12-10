"""
Database session management and schema initialization.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from backend.database.models import Base, Domain, ModelInfo

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hallucination_detection.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 15} if "sqlite" in DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initializes tables and seeds initial domain/model records."""
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        # Seed All 4 Domains
        default_domains = [
            ("healthcare", "Healthcare & Clinical Medicine", "High-stakes clinical QA, drug dosages, contraindications, and clinical guidelines."),
            ("software", "Software Development", "Programming Q&A, syntax, library documentation, and API specifications."),
            ("biomedical", "Biomedical Research", "Molecular biology, clinical genomics, oncology pathways, and trial literature."),
            ("general", "General / Open Knowledge", "Encyclopedic QA, science, history, geography, and reading comprehension.")
        ]
        for d_id, d_name, d_desc in default_domains:
            if not db.query(Domain).filter_by(domain_id=d_id).first():
                db.add(Domain(domain_id=d_id, domain_name=d_name, description=d_desc))

        # Seed Models
        default_models = [
            ("llama-3-8b", "Meta-Llama-3-8B-Instruct", "3.1"),
            ("mistral-7b", "Mistral-7B-Instruct-v0.3", "0.3"),
            ("qwen-2.5-7b", "Qwen-2.5-7B-Instruct", "2.5")
        ]
        for m_id, m_name, m_ver in default_models:
            if not db.query(ModelInfo).filter_by(model_id=m_id).first():
                db.add(ModelInfo(model_id=m_id, model_name=m_name, model_version=m_ver))

        db.commit()
    finally:
        db.close()


def get_db():
    """Dependency generator for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

