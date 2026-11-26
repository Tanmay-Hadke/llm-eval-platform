import json
import random
from typing import List, Dict
from sklearn.metrics import cohen_kappa_score
from src.runner import LLMRunner

def blind_pairwise_judge(
    runner: LLMRunner,
    question: str,
    output_a: str,
    output_b: str,
    judge_model: str = "gpt-4o-mini",
) -> Dict:
    """Randomizes presentation order to prevent position bias, then maps winner back to real model."""
    swap = random.choice([True, False])
    first, second = (output_b, output_a) if swap else (output_a, output_b)

    system_prompt = (
        "Compare Response 1 and Response 2 for accuracy and helpfulness. "
        "Return JSON: {\"winner\": \"1\" | \"2\" | \"tie\", \"reason\": \"...\"}"
    )
    user_prompt = f"Question: {question}\n\nResponse 1:\n{first}\n\nResponse 2:\n{second}"
    res = runner.generate(
        model=judge_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    parsed = json.loads(res["text"])
    raw_winner = parsed["winner"]

    if raw_winner == "tie":
        mapped_winner = "tie"
    elif (raw_winner == "1" and not swap) or (raw_winner == "2" and swap):
        mapped_winner = "model_a"
    else:
        mapped_winner = "model_b"

    return {
        "winner": mapped_winner,
        "swapped_order": int(swap),
        "reason": parsed.get("reason", ""),
    }

def compute_inter_rater_agreement(rater_1: List[int], rater_2: List[int]) -> Dict[str, float]:
    """Computes raw agreement and quadratically weighted Cohen's Kappa (ideal for 1-5 ordinal rubrics)."""
    if len(rater_1) != len(rater_2) or len(rater_1) < 2:
        return {"raw_agreement": 0.0, "cohens_kappa": 0.0}
    raw_agree = sum(a == b for a, b in zip(rater_1, rater_2)) / len(rater_1)
    kappa = cohen_kappa_score(rater_1, rater_2, weights="quadratic")
    return {
        "raw_agreement": round(raw_agree, 4),
        "cohens_kappa": round(float(kappa), 4),
    }