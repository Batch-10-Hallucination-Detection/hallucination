"""
Document Parsing & Question/Response Separation Module.
Extracts text from uploaded documents (.txt, .md, .pdf, .docx, .json, .jsonl, .csv)
and separates Question/Prompt and Response/Answer pairs for claim-level hallucination analysis.
"""

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.domain.classifier import classifier


QUESTION_KEYS = ("question", "prompt", "query", "input", "user", "q")
RESPONSE_KEYS = ("response", "answer", "output", "completion", "assistant", "model_response", "a")

# Regex matching explicit Question / Prompt and Answer / Response headings or prefixes
LABEL_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2})?"
    r"(?P<role>question|prompt|query|user|q\d*|answer|response|llm\s*response|model\s*output|assistant|output|a\d*)"
    r"(?:\*{1,2})?\s*[:\-]\s*(?P<rest>.*)$",
    re.IGNORECASE,
)

# Standalone markdown heading without colon (e.g., "## Question" or "### Response")
HEADING_ONLY_RE = re.compile(
    r"^\s*#{1,6}\s+(?P<role>question|prompt|query|user|answer|response|llm\s*response|model\s*output|assistant|output)\s*$",
    re.IGNORECASE,
)

QUESTION_ROLES = {"question", "prompt", "query", "user"}
RESPONSE_ROLES = {"answer", "response", "llm response", "model output", "assistant", "output"}


def _classify_role(raw_role: str) -> str:
    norm = re.sub(r"\s+", " ", raw_role.strip().lower())
    if norm in QUESTION_ROLES or re.fullmatch(r"q\d*", norm):
        return "question"
    if norm in RESPONSE_ROLES or re.fullmatch(r"a\d*", norm):
        return "response"
    return "unknown"


def extract_text_from_upload(
    filename: str,
    raw_bytes: Optional[bytes] = None,
    text_content: Optional[str] = None,
) -> str:
    """Extracts plain text from supported uploaded document formats."""
    ext = Path(filename or "document.txt").suffix.lower()

    if ext == ".pdf":
        if raw_bytes is None:
            raise ValueError("PDF upload requires binary file bytes.")
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF parsing requires the 'pypdf' package.") from exc
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if ext == ".docx":
        if raw_bytes is None:
            raise ValueError("DOCX upload requires binary file bytes.")
        try:
            import docx
        except ImportError as exc:
            raise RuntimeError("DOCX parsing requires the 'python-docx' package.") from exc
        doc = docx.Document(io.BytesIO(raw_bytes))
        parts: List[str] = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts).strip()

    if text_content is not None:
        return text_content.strip()

    if raw_bytes is not None:
        try:
            return raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            return raw_bytes.decode("latin-1", errors="replace").strip()

    return ""


def _pick_field(record: Dict[str, Any], candidates: Tuple[str, ...]) -> str:
    lowered = {str(k).strip().lower(): v for k, v in record.items()}
    for key in candidates:
        val = lowered.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _parse_structured_json(raw_text: str) -> Optional[Tuple[str, List[Dict[str, str]]]]:
    """Parses JSON or JSONL payloads containing question/prompt and response/answer keys."""
    stripped = raw_text.strip()
    if not stripped:
        return None

    records: List[Dict[str, Any]] = []
    fmt = "json"
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("items"), list):
                    records = [r for r in parsed["items"] if isinstance(r, dict)]
                elif isinstance(parsed.get("samples"), list):
                    records = [r for r in parsed["samples"] if isinstance(r, dict)]
                else:
                    records = [parsed]
            elif isinstance(parsed, list):
                records = [r for r in parsed if isinstance(r, dict)]
        except json.JSONDecodeError:
            records = []

    if not records and "\n" in stripped:
        fmt = "jsonl"
        temp: List[Dict[str, Any]] = []
        valid_lines = True
        for line in stripped.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                obj = json.loads(line_s)
                if isinstance(obj, dict):
                    temp.append(obj)
                else:
                    valid_lines = False
                    break
            except json.JSONDecodeError:
                valid_lines = False
                break
        if valid_lines and temp:
            records = temp

    if not records:
        return None

    pairs = []
    for rec in records:
        q = _pick_field(rec, QUESTION_KEYS)
        a = _pick_field(rec, RESPONSE_KEYS)
        if q or a:
            pairs.append({"question": q, "response": a})

    return (fmt, pairs) if pairs else None


def _parse_csv(raw_text: str) -> Optional[List[Dict[str, str]]]:
    """Parses CSV text when question/prompt/response/answer headers exist."""
    try:
        reader = csv.DictReader(io.StringIO(raw_text))
        if not reader.fieldnames:
            return None
        lower_fields = {f.strip().lower() for f in reader.fieldnames if f}
        if not (lower_fields & set(QUESTION_KEYS) and lower_fields & set(RESPONSE_KEYS)):
            return None
        pairs = []
        for row in reader:
            q = _pick_field(row, QUESTION_KEYS)
            a = _pick_field(row, RESPONSE_KEYS)
            if q or a:
                pairs.append({"question": q, "response": a})
        return pairs or None
    except Exception:
        return None


def _parse_labeled_blocks(raw_text: str) -> List[Dict[str, str]]:
    """Extracts Q&A pairs demarcated by Question:/Prompt: and Answer:/Response: labels."""
    pairs: List[Dict[str, str]] = []
    current_q: List[str] = []
    current_a: List[str] = []
    active_role: Optional[str] = None

    def flush_pair():
        q_text = "\n".join(current_q).strip()
        a_text = "\n".join(current_a).strip()
        if q_text or a_text:
            pairs.append({"question": q_text, "response": a_text})
        current_q.clear()
        current_a.clear()

    for line in raw_text.splitlines():
        m_label = LABEL_LINE_RE.match(line)
        m_head = HEADING_ONLY_RE.match(line) if not m_label else None

        if m_label:
            role = _classify_role(m_label.group("role"))
            rest = m_label.group("rest").strip()
            if role == "question":
                # Starting a new question after an existing answer completes the prior Q&A pair
                if current_a or current_q:
                    flush_pair()
                active_role = "question"
                if rest:
                    current_q.append(rest)
                continue
            elif role == "response":
                active_role = "response"
                if rest:
                    current_a.append(rest)
                continue

        if m_head:
            role = _classify_role(m_head.group("role"))
            if role == "question":
                if current_a or current_q:
                    flush_pair()
                active_role = "question"
                continue
            elif role == "response":
                active_role = "response"
                continue

        if active_role == "question":
            current_q.append(line)
        elif active_role == "response":
            current_a.append(line)

    flush_pair()
    return [p for p in pairs if p["question"] or p["response"]]


def _parse_heuristic_qa(raw_text: str) -> List[Dict[str, str]]:
    """
    Fallback splitter for unlabeled documents: splits at question lines ending with '?'
    followed by answer paragraphs.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text.strip()) if p.strip()]
    pairs: List[Dict[str, str]] = []
    pending_q: Optional[str] = None
    pending_a: List[str] = []

    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        first_line = lines[0] if lines else ""
        # Check if paragraph starts with a question sentence ending with '?'
        if first_line.endswith("?") and len(first_line) >= 8:
            if pending_q or pending_a:
                pairs.append({"question": pending_q or "", "response": "\n".join(pending_a).strip()})
                pending_a = []
            pending_q = first_line
            if len(lines) > 1:
                pending_a.append("\n".join(lines[1:]))
        else:
            pending_a.append(para)

    if pending_q or pending_a:
        pairs.append({"question": pending_q or "", "response": "\n".join(pending_a).strip()})

    # Keep only pairs that actually discovered at least one question; otherwise let caller handle single block
    if any(p["question"] for p in pairs):
        return pairs
    return []


def parse_document_qa(
    filename: str,
    raw_bytes: Optional[bytes] = None,
    text_content: Optional[str] = None,
) -> Dict[str, Any]:
    """
    End-to-end document extraction and Question/Response separation.
    """
    raw_text = extract_text_from_upload(filename=filename, raw_bytes=raw_bytes, text_content=text_content)
    if not raw_text:
        raise ValueError("Uploaded document is empty or no readable text could be extracted.")

    ext = Path(filename or "document.txt").suffix.lower()
    format_detected = "labeled_text"
    warnings: List[str] = []
    raw_pairs: List[Dict[str, str]] = []

    # 1. Structured JSON / JSONL
    json_res = _parse_structured_json(raw_text)
    if json_res:
        format_detected, raw_pairs = json_res

    # 2. CSV with Q&A columns
    if not raw_pairs and (ext == ".csv" or "," in raw_text.splitlines()[0]):
        csv_pairs = _parse_csv(raw_text)
        if csv_pairs:
            format_detected = "csv_qa"
            raw_pairs = csv_pairs

    # 3. Explicit Labeled Q&A (Question:/Prompt: ... Answer:/Response: ...)
    if not raw_pairs:
        labeled_pairs = _parse_labeled_blocks(raw_text)
        if labeled_pairs and any(p["question"] and p["response"] for p in labeled_pairs):
            format_detected = "labeled_qa"
            raw_pairs = labeled_pairs

    # 4. Heuristic question-mark paragraph separation
    if not raw_pairs:
        heuristic_pairs = _parse_heuristic_qa(raw_text)
        if heuristic_pairs:
            format_detected = "heuristic_qa"
            raw_pairs = heuristic_pairs
            warnings.append(
                "No explicit 'Question:' / 'Response:' labels found; separated automatically using '?' question boundaries. Please verify before analyzing."
            )

    # 5. Final single-block fallback
    if not raw_pairs:
        format_detected = "unstructured_response_only"
        raw_pairs = [{"question": "", "response": raw_text}]
        warnings.append(
            "Could not auto-detect Question vs Response separators. Loaded document text into Response so you can enter or adjust the Question manually."
        )

    enriched_pairs = []
    for idx, p in enumerate(raw_pairs, start=1):
        cls_input = p["question"] or p["response"]
        dom_info = classifier.classify(cls_input)
        enriched_pairs.append({
            "pair_id": f"DOC-Q{idx}",
            "question": p["question"],
            "response": p["response"],
            "detected_domain": dom_info["domain"],
            "domain_name": dom_info["domain_name"],
            "domain_confidence": dom_info["confidence"],
            "domain_rationale": dom_info["rationale"],
        })

    return {
        "filename": filename,
        "format_detected": format_detected,
        "char_count": len(raw_text),
        "raw_text": raw_text,
        "pairs_count": len(enriched_pairs),
        "pairs": enriched_pairs,
        "warnings": warnings,
    }
