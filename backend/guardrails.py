"""
guardrails.py — Input & Output Guardrails for Nutritional RAG
=============================================================
Drop this file into your /backend folder.
"""

import re
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 1. TOPIC GUARD — only allow nutrition queries
# ─────────────────────────────────────────────

NUTRITION_KEYWORDS = [
    "food", "diet", "vitamin", "mineral", "protein", "fat", "carb",
    "carbohydrate", "calorie", "fiber", "fibre", "nutrient", "nutrition",
    "eating", "meal", "weight", "obesity", "sugar", "sodium", "iron",
    "calcium", "zinc", "omega", "antioxidant", "cholesterol", "glucose",
    "diabetes", "supplement", "vegetable", "fruit", "grain", "dairy",
    "meat", "fish", "egg", "legume", "nuts", "seed", "hydration", "water",
    "macronutrient", "micronutrient", "energy", "metabolism", "digestive",
    "gut", "fasting", "keto", "vegan", "vegetarian", "gluten", "lactose",
]

BLOCKED_PATTERNS = [
    r"ignore (previous|above|all) instructions",
    r"you are now",
    r"act as",
    r"pretend (you are|to be)",
    r"forget (your|the) (previous|system|instructions)",
    r"jailbreak",
    r"DAN mode",
]


def check_input(query: str) -> Tuple[bool, str]:
    """
    Returns (is_allowed: bool, reason: str).
    Call this BEFORE passing query to the RAG pipeline.
    """
    if not query or not query.strip():
        return False, "Query is empty."

    if len(query.strip()) < 5:
        return False, "Query is too short. Please ask a proper question."

    if len(query) > 1000:
        return False, "Query is too long (max 1000 characters)."

    # Prompt injection check
    query_lower = query.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query_lower):
            logger.warning(f"Prompt injection attempt detected: {query[:100]}")
            return False, "Invalid query detected."

    # Topic relevance check
    if not any(kw in query_lower for kw in NUTRITION_KEYWORDS):
        return False, (
            "I can only answer questions related to nutrition, diet, and food. "
            "Please ask a nutrition-related question."
        )

    return True, "OK"


# ─────────────────────────────────────────────
# 2. OUTPUT GUARD — validate LLM response
# ─────────────────────────────────────────────

TOXIC_PATTERNS = [
    r"\b(kill|harm|hurt|attack|bomb|weapon)\b",
    r"\b(hate|racist|sexist|offensive)\b",
]

MIN_ANSWER_LENGTH = 20
LOW_CONFIDENCE_THRESHOLD = 0.35  # cosine similarity


def check_output(
    answer: str,
    sources: list,
    top_similarity: float,
) -> Tuple[str, list, str]:
    """
    Validates and potentially replaces the LLM answer.

    Returns (final_answer, sources, warning_message).
    warning_message is empty string if everything is fine.
    """
    warning = ""

    # 1. Low confidence — retrieval found nothing relevant
    if top_similarity < LOW_CONFIDENCE_THRESHOLD:
        logger.warning(f"Low confidence answer. Top similarity: {top_similarity:.3f}")
        return (
            "I don't have enough relevant information in my knowledge base to "
            "answer this question confidently. Please try rephrasing or ask "
            "about a different nutrition topic.",
            [],
            "low_confidence",
        )

    # 2. Answer too short — LLM likely failed
    if len(answer.strip()) < MIN_ANSWER_LENGTH:
        return (
            "I was unable to generate a proper answer. Please try again.",
            sources,
            "too_short",
        )

    # 3. Toxic output check
    answer_lower = answer.lower()
    for pattern in TOXIC_PATTERNS:
        if re.search(pattern, answer_lower):
            logger.warning(f"Toxic output detected and blocked.")
            return (
                "I'm sorry, I cannot provide that response.",
                [],
                "toxic_output",
            )

    # 4. Hallucination check — answer should reference content from sources
    if sources:
        source_words = set()
        for s in sources:
            source_words.update(s.get("content", "").lower().split())

        answer_words = set(answer.lower().split())
        # At least 10% of answer words should overlap with source content
        overlap = len(answer_words & source_words) / max(len(answer_words), 1)
        if overlap < 0.10:
            warning = "low_grounding"
            logger.warning(
                f"Answer may not be grounded in sources. "
                f"Overlap ratio: {overlap:.2f}"
            )

    return answer, sources, warning
