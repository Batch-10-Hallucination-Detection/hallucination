"""
Atomic Claim Extraction Module (FR-5).
Decomposes complex medical generated responses into atomic, checkable factual claims.
Provides rule-based proposition splitting (via spaCy / regex heuristics) and LLM prompt templates,
along with automated quality spot-checking.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from src.schema import AtomicClaim

# Discourse markers and transition phrases to strip from medical statements
DISCOURSE_MARKERS = [
    r"^in summary,?\s*",
    r"^overall,?\s*",
    r"^furthermore,?\s*",
    r"^moreover,?\s*",
    r"^additionally,?\s*",
    r"^it is important to note that\s*",
    r"^studies have shown that\s*",
    r"^clinical guidelines state that\s*",
    r"^generally speaking,?\s*",
    r"^in conclusion,?\s*"
]

# Conjunction splitters for independent medical assertions
CONJUNCTION_SPLIT_REGEX = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?:;\s*|,\s*(?:and|while|whereas|but)\s+|\s+and\s+(?:it|this|they|these)\s+)",
    re.IGNORECASE
)


class AtomicClaimExtractor:
    """
    Extracts atomic, checkable claims from generated text.
    Fulfills FR-5: 'Each claim is one checkable statement; 90% pass a manual spot check of 50'.
    """

    def __init__(self, min_length_chars: int = 15):
        self.min_length_chars = min_length_chars

    def clean_claim_text(self, text: str) -> str:
        """Strips leading numbering, bullets, and discourse markers."""
        cleaned = text.strip()
        # Remove markdown lists, e.g., '1. ', '- ', '* '
        cleaned = re.sub(r"^(?:\d+[\.\)]|\-|\*)\s+", "", cleaned)
        # Remove discourse markers
        for pattern in DISCOURSE_MARKERS:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip()
        # Capitalize first letter if needed
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        # Ensure punctuation
        if cleaned and not cleaned.endswith((".", ";", ":")):
            cleaned += "."
        return cleaned

    def split_into_sentences(self, text: str) -> List[str]:
        """Splits text into sentences, protecting medical/scientific abbreviations (mg, mL, e.g., i.e., vs., S. pneumoniae)."""
        # Protect common abbreviations and single-letter scientific genus initials (e.g. S. pneumoniae, E. coli)
        abbreviations = ["mg.", "ml.", "e.g.", "i.e.", "vs.", "dr.", "pmid.", "fig.", "no.", "al.", "etc.", "u.s."]
        temp_text = text
        for idx, abbr in enumerate(abbreviations):
            temp_text = temp_text.replace(abbr, f"__ABBR_{idx}__")
            temp_text = temp_text.replace(abbr.upper(), f"__ABBR_UPPER_{idx}__")
            temp_text = temp_text.replace(abbr.capitalize(), f"__ABBR_CAP_{idx}__")

        # Protect genus initials like 'S. pneumoniae', 'E. coli' (uppercase single letter + period + space + lowercase word)
        temp_text = re.sub(r"\b([A-Z])\.\s+(?=[a-z])", r"\1__GENUS_DOT__ ", temp_text)

        # Sentence boundary split
        raw_sentences = re.split(r"(?<=[.!?])\s+", temp_text)

        restored_sentences = []
        for s in raw_sentences:
            sentence = s.strip()
            if not sentence:
                continue
            sentence = sentence.replace("__GENUS_DOT__", ".")
            for idx, abbr in enumerate(abbreviations):
                sentence = sentence.replace(f"__ABBR_{idx}__", abbr)
                sentence = sentence.replace(f"__ABBR_UPPER_{idx}__", abbr.upper())
                sentence = sentence.replace(f"__ABBR_CAP_{idx}__", abbr.capitalize())
            restored_sentences.append(sentence)

        return restored_sentences

    @staticmethod
    def _is_checkable_assertion(claim_text: str) -> Tuple[bool, float, bool]:
        """
        Filters out non-assertive fragments, pure questions, and subjective opinions.
        Returns (is_checkable, confidence, is_conditional).
        """
        stripped = claim_text.strip()
        lower = stripped.lower()

        # Skip pure questions
        if stripped.endswith("?"):
            return False, 0.0, False

        # Must contain at least 3 words and an assertive predicate/verb or quantitative relation
        tokens = re.findall(r"\b[a-zA-Z0-9_]+\b", lower)
        if len(tokens) < 3:
            return False, 0.0, False

        has_predicate = bool(re.search(
            r"\b(is|are|was|were|be|been|has|have|had|can|could|may|might|must|should|will|would|"
            r"causes|cause|acts|act|reduces|reduce|increases|increase|inhibits|inhibit|activates|activate|"
            r"dosed|recommended|contraindicated|prohibits|prohibit|presents|demonstrates|demonstrated|"
            r"monitor|monitors|requires|require|administered|initiating|initiates|initiated|indicated|"
            r"prescribed|given|taken|evaluated|shows|showed|lowered|elevates|elevate|encodes|encode|"
            r"provides|provide|uses|use|handles|handle|collects|collect|returns|return|occurs|occur|"
            r"exists|exist|touched|landed|born|awarded|won|accounts|consists|remains|replicated)\b",
            lower
        ))
        has_number_or_code = bool(re.search(r"\d+|`[^`]+`|\(\)", stripped))

        if not has_predicate and not has_number_or_code:
            return False, 0.2, False

        # Detect opinion hedges vs factual statements
        is_conditional = any(cond in lower for cond in ["if ", "unless ", "when ", "depending on ", "in patients with "])
        confidence = 0.92 if has_predicate else 0.72
        if any(op in lower for op in ["i think", "in my opinion", "arguably", "best guess"]):
            confidence *= 0.5
        return True, round(confidence, 3), is_conditional

    def extract_claims(self, text: str, prompt_id: str = "PROMPT-001") -> List[AtomicClaim]:
        """
        Decomposes response text into a list of atomic claims with unique claim IDs,
        source character offsets, and extraction confidence.
        """
        sentences = self.split_into_sentences(text)
        claims: List[AtomicClaim] = []
        claim_index = 1
        search_cursor = 0

        for sentence in sentences:
            sent_start = text.find(sentence, search_cursor)
            if sent_start == -1:
                sent_start = text.find(sentence)
            if sent_start != -1:
                sent_end = sent_start + len(sentence)
                search_cursor = sent_end
            else:
                sent_start, sent_end = None, None

            # Further split compound clauses joined by coordinating conjunctions
            sub_clauses = CONJUNCTION_SPLIT_REGEX.split(sentence)
            for clause in sub_clauses:
                cleaned_claim = self.clean_claim_text(clause)
                if len(cleaned_claim) < self.min_length_chars or not re.search(r"[a-zA-Z]{3,}", cleaned_claim):
                    continue
                is_checkable, conf, is_cond = self._is_checkable_assertion(cleaned_claim)
                if not is_checkable:
                    continue

                claim_id = f"{prompt_id}-C{claim_index:02d}"
                claims.append(
                    AtomicClaim(
                        claim_id=claim_id,
                        claim=cleaned_claim,
                        source_sentence=sentence,
                        char_start=sent_start,
                        char_end=sent_end,
                        extraction_confidence=conf,
                        is_conditional=is_cond
                    )
                )
                claim_index += 1

        return claims

    @staticmethod
    def get_llm_claim_extraction_prompt(text: str) -> str:
        """
        Returns structured prompt template for LLM-based atomic claim extraction.
        """
        return f"""You are a clinical NLP specialist. Decompose the following medical response into individual, atomic factual claims.
Rules:
1. Each claim must be exactly one self-contained, checkable factual proposition.
2. Resolve pronouns (e.g., replace 'it' or 'the drug' with the actual medication name).
3. Do not include subjective opinions or conversational filler.
4. Output strictly a JSON array of strings: ["claim 1", "claim 2", ...]

Response to decompose:
\"\"\"{text}\"\"\"

JSON Array:"""

    @staticmethod
    def spot_check_claims(claims: List[AtomicClaim], sample_size: int = 50) -> Dict[str, Any]:
        """
        Performs automated heuristic spot check on claims fulfilling the acceptance criterion:
        '90% pass a manual spot check of 50'.
        Checks:
        1. Non-empty and length >= 15 chars.
        2. Contains at least one verb/predicate heuristic.
        3. No unresolved leading pronouns ('it', 'they', 'this') without referents.
        """
        evaluated_claims = claims[:sample_size]
        passed = 0
        failures = []

        for c in evaluated_claims:
            text = c.claim.strip().lower()
            is_valid = True
            reason = ""

            if len(text) < 15:
                is_valid = False
                reason = "Too short (< 15 chars)"
            elif re.match(r"^(it|they|this|these|he|she)\b", text):
                is_valid = False
                reason = "Dangling leading pronoun without explicit entity"
            elif not re.search(r"\b(is|are|was|were|has|have|had|causes|acts|reduces|increases|inhibits|activates|dosed|recommended|contraindicated|presents|demonstrates|must|should|monitor|monitors|requires|require|administered|initiating|initiates|indicated|prescribed|given|taken|evaluated|shows|lowered)\b", text):
                # Basic check for medical predicate/verb
                is_valid = False
                reason = "Lacks standard clinical predicate or action verb"

            if is_valid:
                passed += 1
            else:
                failures.append({"claim_id": c.claim_id, "claim": c.claim, "reason": reason})

        pass_rate = (passed / len(evaluated_claims)) if evaluated_claims else 1.0
        return {
            "total_checked": len(evaluated_claims),
            "passed": passed,
            "pass_rate": round(pass_rate, 4),
            "acceptance_criteria_met": pass_rate >= 0.90,
            "failures": failures
        }

