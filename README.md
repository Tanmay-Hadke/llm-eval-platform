# LLM Evaluation & Experimentation Platform

A scientific evaluation and experimentation framework for LLM applications. Built to replace "vibe-checking" with versioned datasets, layered automated and human metrics, controlled experimentation, and a statistical CI/CD release gate.

---

## Key Capabilities

* **Leak-Free, Versioned Datasets:** Deterministic, stratified `train` / `val` / `test` splits with SHA-256 dataset hashing (`manifest.json`) to guarantee apples-to-apples comparisons.
* **Layered Evaluation Pyramid:**
  * *Deterministic:* Exact Match, Token F1, and macro Precision/Recall/F1 for classification.
  * *Semantic:* Local embedding cosine similarity (`all-MiniLM-L6-v2`).
  * *LLM-as-a-Judge:* Strict JSON-schema rubrics (correctness, completeness, conciseness, reasoning).
  * *Hallucination & Faithfulness:* Claim-level decomposition verified strictly against grounding context.
* **Operational Telemetry:** Per-request latency (`p50`/`p95`), prompt/completion token counts, and USD cost tracking with automatic rate-limit backoff.
* **Blind Pairwise A/B & Inter-Rater Agreement:** Randomized left/right presentation to eliminate position bias, win-rate leaderboard, and Quadratically Weighted Cohen's Kappa ($\kappa$) for both **LLM-vs-Human** and **Human-vs-Human** alignment.
* **Statistical Release Gate (CI/CD):** Paired bootstrap 95% confidence intervals (`n=2000` resamples) with hard guardrails for faithfulness, latency, and cost. Blocks regressions in `pytest`, exports PR-ready Markdown regression reports, and routes `INCONCLUSIVE` results to a persistent Human Sign-Off queue.

---

## Architecture & Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Inference** | Groq API (`openai` SDK) | Fast OpenAI-compatible inference (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) |
| **Experiment Tracking** | MLflow | Logs parameters, dataset hashes, and aggregate metrics |
| **Granular Storage** | PostgreSQL + SQLAlchemy | Stores per-example predictions, human annotations, blind votes, and gate sign-offs |
| **Evaluation & Stats** | Pydantic, Scikit-learn, Sentence-Transformers, NumPy | Typed schemas, embeddings, P/R/F1, Cohen's Kappa, paired bootstrap CIs |
| **CI/CD Gating** | `pytest` | Blocks merges on statistically significant regressions or guardrail breaches |
| **Dashboard** | Streamlit + Plotly | 5-tab UI for comparisons, annotation/Kappa, blind A/B, release gate, and error analysis |

### Project Structure

```text
llm-eval-platform/
├── docker-compose.yml            # PostgreSQL database container
├── pytest.ini                    # Pytest path configuration
├── requirements.txt              # Python dependencies
├── configs/
│   └── experiments.yaml          # Declarative definitions for controlled experiments
├── data/
│   ├── raw/sample_qa.jsonl       # 30-row benchmark (BILLING, TECHNICAL, SALES + hallucination traps)
│   └── splits/                   # Deterministic train/val/test splits + hash manifest
├── reports/
│   └── regression_report.md      # Auto-generated PR regression report
├── src/
│   ├── schemas.py                # Pydantic data contracts
│   ├── db.py                     # SQLAlchemy models (runs, annotations, votes, gate reviews)
│   ├── dataset.py                # Stratified splitting and SHA-256 dataset hashing
│   ├── runner.py                 # Instrumented Groq LLM runner (latency, tokens, cost, backoff)
│   ├── metrics.py                # Exact match, P/R/F1, embeddings, LLM judge, hallucination check
│   ├── pairwise_and_human.py     # Blind pairwise judging (position-swap) & Cohen's Kappa
│   ├── experiment.py             # Experiment orchestrator & MLflow logger
│   └── release_gate.py           # Paired bootstrap CIs, PASS/FAIL/INCONCLUSIVE gate, MD exporter
├── tests/
│   └── test_release_gate.py      # Automated CI release gate test
└── dashboard/
    └── app.py                    # 5-tab Streamlit evaluation & error-analysis UI