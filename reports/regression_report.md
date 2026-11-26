# LLM Regression Report: `prompt_b_strict` vs `baseline_zeroshot`
_Generated: 2026-11-26 08:12 UTC_

## Verdict: `FAIL`
- **Human Sign-Off:** _None recorded_

## Aggregate Metrics & Guardrails
| Metric | Value |
| :--- | :--- |
| Quality Delta (Mean) | `-0.1667` |
| Quality Delta (95% Bootstrap CI) | `[-1.5000, +1.1667]` |
| Candidate Faithfulness | `0.5833` |
| Candidate p95 Latency | `555.6 ms` |
| Cost Ratio (Cand / Base) | `0.91x` |

## Hard Failures
- Faithfulness 0.583 < floor 0.9

## Inconclusive Flags (Requires Review)
- Quality CI straddles threshold (-0.1): 95% CI [-1.500, 1.167]. Escalate to human review.

## Top Example-Level Regressions
| Example ID | Baseline Judge | Candidate Judge | Delta | Cand Faithfulness |
| :--- | :---: | :---: | :---: | :---: |
| `q16` | 5.00 | 1.00 | -4.00 | 0.00 |
| `q29` | 5.00 | 1.00 | -4.00 | 0.00 |
| `q26` | 5.00 | 3.00 | -2.00 | 1.00 |
| `q12` | 5.00 | 5.00 | +0.00 | 1.00 |
| `q18` | 5.00 | 5.00 | +0.00 | 1.00 |
