from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

class EvalExample(BaseModel):
    id: str
    question: str
    context: str                      # Grounding passage (for hallucination checks)
    reference_answer: str             # Gold standard text answer
    expected_label: Optional[str] = None  # For classification tasks (e.g., "REFUND", "TECH_SUPPORT")

class RunResult(BaseModel):
    experiment_name: str
    run_id: str
    example_id: str
    repeat_idx: int
    model: str
    temperature: float
    prompt_version: str
    output: str
    predicted_label: Optional[str] = None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float

class JudgeRubricOutput(BaseModel):
    correctness: int = Field(..., ge=1, le=5, description="Factual accuracy vs reference (1-5)")
    completeness: int = Field(..., ge=1, le=5, description="Covers all key points (1-5)")
    conciseness: int = Field(..., ge=1, le=5, description="No fluff or filler (1-5)")
    reasoning: str

class HallucinationOutput(BaseModel):
    claims: List[str]
    unsupported_claims: List[str]
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)