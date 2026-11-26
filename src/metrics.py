import json
import re
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics import precision_recall_fscore_support
from sentence_transformers import SentenceTransformer
from src.runner import LLMRunner
from src.schemas import JudgeRubricOutput, HallucinationOutput

# Load lightweight local embedding model once
_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()

def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0

def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = set(normalize_text(prediction).split())
    ref_tokens = set(normalize_text(reference).split())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = pred_tokens & ref_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)

def embedding_similarity(prediction: str, reference: str) -> float:
    embs = _EMBEDDER.encode([prediction, reference], normalize_embeddings=True)
    return round(float(np.dot(embs[0], embs[1])), 4)

def classification_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "clf_precision": round(float(precision), 4),
        "clf_recall": round(float(recall), 4),
        "clf_f1": round(float(f1), 4),
    }

def llm_as_judge(
    runner: LLMRunner,
    question: str,
    reference: str,
    prediction: str,
    judge_model: str = "gpt-4o-mini",
) -> JudgeRubricOutput:
    system_prompt = (
        "Extract every factual claim from the Candidate Answer and verify if it is strictly supported by the Context.\n"
        "IMPORTANT: If the Candidate Answer states that the information is not provided or not stated in the context, "
        "do NOT treat that abstention as an unsupported claim; return claims=[], unsupported_claims=[], faithfulness_score=1.0.\n"
        "Return ONLY valid JSON with keys:\n"
        "- claims: list of strings\n"
        "- unsupported_claims: list of strings (claims NOT backed by context)\n"
        "- faithfulness_score: float from 0.0 to 1.0 (supported_claims / total_claims; 1.0 if no claims)."
    )
    user_prompt = f"Question: {question}\nReference Answer: {reference}\nCandidate Answer: {prediction}"
    res = runner.generate(
        model=judge_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return JudgeRubricOutput(**json.loads(res["text"]))

def measure_hallucination(
    runner: LLMRunner,
    context: str,
    prediction: str,
    judge_model: str = "gpt-4o-mini",
) -> HallucinationOutput:
    """Decomposes prediction into claims and checks each against the provided context."""
    system_prompt = (
        "Extract every factual claim from the Candidate Answer and verify if it is strictly supported by the Context.\n"
        "Return ONLY valid JSON with keys:\n"
        "- claims: list of strings\n"
        "- unsupported_claims: list of strings (claims NOT backed by context)\n"
        "- faithfulness_score: float from 0.0 to 1.0 (supported_claims / total_claims; 1.0 if no claims)."
    )
    user_prompt = f"Context:\n{context}\n\nCandidate Answer:\n{prediction}"
    res = runner.generate(
        model=judge_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return HallucinationOutput(**json.loads(res["text"]))