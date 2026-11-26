import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple
from datetime import timezone, datetime
from pathlib import Path
from typing import List, Tuple, Optional
from src.db import SessionLocal, EvaluationRecord, ReleaseGateReview, init_db

@dataclass
class GateThresholds:
    min_judge_delta: float = -0.10     # Candidate cannot drop > 0.10 pts vs baseline
    min_faithfulness: float = 0.90     # Hard floor on groundedness
    max_p95_latency_ms: float = 2500.0
    max_cost_increase_ratio: float = 1.50  # Max 50% cost increase over baseline

def paired_bootstrap_ci(
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    deltas = candidate_scores - baseline_scores
    n = len(deltas)
    boot_means = [np.mean(rng.choice(deltas, size=n, replace=True)) for _ in range(n_resamples)]
    ci_low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    ci_high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(deltas)), ci_low, ci_high

def load_experiment_df(experiment_name: str) -> pd.DataFrame:
    db = SessionLocal()
    rows = db.query(EvaluationRecord).filter(EvaluationRecord.experiment_name == experiment_name).all()
    db.close()
    data = []
    for r in rows:
        m = r.metrics_json or {}
        data.append({
            "example_id": r.example_id,
            "judge_correctness": m.get("judge_correctness", 0.0),
            "faithfulness": m.get("faithfulness", 0.0),
            "latency_ms": r.latency_ms,
            "cost_usd": r.cost_usd,
        })
    # Aggregate repeated runs per example_id for paired comparison
    return pd.DataFrame(data).groupby("example_id", as_index=False).mean()

def evaluate_release_gate(
    baseline_exp: str,
    candidate_exp: str,
    thresholds: GateThresholds = GateThresholds(),
) -> dict:
    base_df = load_experiment_df(baseline_exp)
    cand_df = load_experiment_df(candidate_exp)
    merged = pd.merge(base_df, cand_df, on="example_id", suffixes=("_base", "_cand"))

    if merged.empty:
        return {"status": "FAIL", "reasons": ["No overlapping example_ids between baseline and candidate."]}

    mean_delta, ci_low, ci_high = paired_bootstrap_ci(
        merged["judge_correctness_base"].values,
        merged["judge_correctness_cand"].values,
    )

    cand_faith = float(merged["faithfulness_cand"].mean())
    cand_p95_lat = float(np.percentile(merged["latency_ms_cand"], 95))
    cost_ratio = float(merged["cost_usd_cand"].sum() / max(merged["cost_usd_base"].sum(), 1e-9))

    failures, inconclusive = [], []

    # 1. Quality Check with 95% CI
    if ci_high < thresholds.min_judge_delta:
        failures.append(f"Statistically significant quality regression: delta={mean_delta:.3f} (95% CI [{ci_low:.3f}, {ci_high:.3f}])")
    elif ci_low < thresholds.min_judge_delta <= ci_high:
        inconclusive.append(f"Quality CI straddles threshold ({thresholds.min_judge_delta}): 95% CI [{ci_low:.3f}, {ci_high:.3f}]. Escalate to human review.")

    # 2. Hard Guardrails (Hallucination, Latency, Cost)
    if cand_faith < thresholds.min_faithfulness:
        failures.append(f"Faithfulness {cand_faith:.3f} < floor {thresholds.min_faithfulness}")
    if cand_p95_lat > thresholds.max_p95_latency_ms:
        failures.append(f"p95 latency {cand_p95_lat:.1f}ms > limit {thresholds.max_p95_latency_ms}ms")
    if cost_ratio > thresholds.max_cost_increase_ratio:
        failures.append(f"Cost ratio {cost_ratio:.2f}x > limit {thresholds.max_cost_increase_ratio}x")

    if failures:
        status = "FAIL"
    elif inconclusive:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "status": status,
        "quality_delta_mean": round(mean_delta, 4),
        "quality_delta_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "candidate_faithfulness": round(cand_faith, 4),
        "candidate_p95_latency_ms": round(cand_p95_lat, 1),
        "cost_ratio": round(cost_ratio, 2),
        "failures": failures,
        "inconclusive_flags": inconclusive,
    }

def get_latest_human_review(baseline_exp: str, candidate_exp: str) -> Optional[ReleaseGateReview]:
    """Checks PostgreSQL for the most recent human sign-off on this baseline/candidate pair."""
    init_db()
    db = SessionLocal()
    review = (
        db.query(ReleaseGateReview)
        .filter(
            ReleaseGateReview.baseline_exp == baseline_exp,
            ReleaseGateReview.candidate_exp == candidate_exp,
        )
        .order_by(ReleaseGateReview.created_at.desc())
        .first()
    )
    db.close()
    return review

def generate_markdown_report(
    baseline_exp: str,
    candidate_exp: str,
    result: dict,
    out_path: str = "reports/regression_report.md",
) -> str:
    """Builds a PR-ready Markdown regression report and writes it to disk."""
    base_df = load_experiment_df(baseline_exp)
    cand_df = load_experiment_df(candidate_exp)
    merged = pd.merge(base_df, cand_df, on="example_id", suffixes=("_base", "_cand"))
    merged["delta"] = merged["judge_correctness_cand"] - merged["judge_correctness_base"]
    worst = merged.sort_values("delta").head(5)

    review = get_latest_human_review(baseline_exp, candidate_exp)
    review_line = (
        f"**{review.decision}** by `{review.reviewer_id}` on {review.created_at:%Y-%m-%d %H:%M} UTC — _{review.rationale}_"
        if review else "_None recorded_"
    )

    ci_low, ci_high = result.get("quality_delta_ci95", [0.0, 0.0])
    lines = [
        f"# LLM Regression Report: `{candidate_exp}` vs `{baseline_exp}`",
        f"_Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC_",
        "",
        f"## Verdict: `{result['status']}`",
        f"- **Human Sign-Off:** {review_line}",
        "",
        "## Aggregate Metrics & Guardrails",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Quality Delta (Mean) | `{result.get('quality_delta_mean', 0.0):+.4f}` |",
        f"| Quality Delta (95% Bootstrap CI) | `[{ci_low:+.4f}, {ci_high:+.4f}]` |",
        f"| Candidate Faithfulness | `{result.get('candidate_faithfulness', 0.0):.4f}` |",
        f"| Candidate p95 Latency | `{result.get('candidate_p95_latency_ms', 0.0):.1f} ms` |",
        f"| Cost Ratio (Cand / Base) | `{result.get('cost_ratio', 0.0):.2f}x` |",
        "",
    ]

    if result.get("failures"):
        lines.append("## Hard Failures")
        lines.extend([f"- {f}" for f in result["failures"]])
        lines.append("")

    if result.get("inconclusive_flags"):
        lines.append("## Inconclusive Flags (Requires Review)")
        lines.extend([f"- {flag}" for flag in result["inconclusive_flags"]])
        lines.append("")

    lines.extend([
        "## Top Example-Level Regressions",
        "| Example ID | Baseline Judge | Candidate Judge | Delta | Cand Faithfulness |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for _, r in worst.iterrows():
        lines.append(
            f"| `{r['example_id']}` | {r['judge_correctness_base']:.2f} | "
            f"{r['judge_correctness_cand']:.2f} | {r['delta']:+.2f} | {r['faithfulness_cand']:.2f} |"
        )

    md_text = "\n".join(lines) + "\n"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(md_text)
    return md_text

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", default="reports/regression_report.md")
    args = parser.parse_args()

    res = evaluate_release_gate(args.baseline, args.candidate)
    generate_markdown_report(args.baseline, args.candidate, res, args.out)
    print(f"Status: {res['status']} | Report saved to {args.out}")