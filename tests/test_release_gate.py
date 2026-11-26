import os
import pytest
from src.release_gate import (
    evaluate_release_gate,
    GateThresholds,
    get_latest_human_review,
    generate_markdown_report,
)

def test_candidate_passes_release_gate():
    baseline = os.getenv("BASELINE_EXP", "baseline_zeroshot")
    candidate = os.getenv("CANDIDATE_EXP", "prompt_b_strict")
    result = evaluate_release_gate(baseline, candidate, GateThresholds())
    generate_markdown_report(baseline, candidate, result)

    if result["status"] == "INCONCLUSIVE":
        review = get_latest_human_review(baseline, candidate)
        if review and review.decision == "APPROVED":
            return  # Unblocked by documented human sign-off
        if review and review.decision == "REJECTED":
            pytest.fail(f"RELEASE REJECTED by {review.reviewer_id}: {review.rationale}")
        pytest.fail(
            f"RELEASE HELD FOR HUMAN REVIEW (INCONCLUSIVE): {result['inconclusive_flags']}\n"
            f"Action: Submit sign-off in Streamlit Tab 4 before merging."
        )

    assert result["status"] == "PASS", f"RELEASE BLOCKED: {result['failures']}"