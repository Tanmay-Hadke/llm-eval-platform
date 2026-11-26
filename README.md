# LLM Evaluation & Experimentation Platform

A framework for evaluating LLM-powered support assistants that answer questions from supplied context and classify them as `BILLING`, `TECHNICAL`, or `SALES`. Compare prompts, models, and sampling settings on the same benchmark, inspect individual failures, and use a statistical release gate to decide whether a candidate is ready.

![Animated walkthrough from benchmark splits to a release decision. The architecture flowchart below shows the same workflow.](docs/assets/evaluation-workflow.gif)

## Key Capabilities

- **Reproducible benchmark splits.** The 30-example support benchmark includes questions designed to test abstention. A fixed seed produces 6 training, 12 validation, and 12 holdout examples, with label stratification when class counts permit. The split manifest stores the first 12 hex characters of each file's SHA-256 hash. Few-shot examples come from `train`.
- **Layered evaluation.** Normalized exact match, token-set F1, and macro classification precision, recall, and F1 measure agreement with references and labels. Local `all-MiniLM-L6-v2` embeddings provide cosine similarity. The rubric schema expects 1–5 scores for correctness, completeness, and conciseness, plus written reasoning. A separate judge checks individual claims against the supplied context and records unsupported claims.
- **Operational telemetry.** The runner captures generation latency, prompt and completion tokens, and estimated USD cost using its pricing table. It retries rate-limit errors with exponential backoff. Experiment summaries include p50 and p95 generation latency and generation cost.
- **Human review and pairwise A/B.** Streamlit collects human ratings and pairwise votes, varies response placement, and shows a win-rate leaderboard. It reports raw agreement and quadratically weighted Cohen's kappa for LLM–human and human–human ratings. A separate callable helper randomizes response order for automated pairwise judging.
- **Statistical release decisions.** A pytest check evaluates correctness with paired bootstrap confidence intervals, enforces operational guardrails, and writes a Markdown regression report. Inconclusive comparisons can be resolved with a recorded human sign-off.

## Architecture & Stack

```mermaid
flowchart TD
    Raw["30 support Q&A examples"] --> Split["Seeded splits and hash manifest"]
    Split --> Train["Train: few-shot examples"]
    Split --> Val["Validation: compare configurations"]
    Split --> Test["Test: final holdout"]
    Train --> Run["Experiment runner"]
    Val --> Run
    Test --> Run
    Config["YAML experiment configuration"] --> Run
    Run --> Groq["Groq: answers and labels"]
    Groq --> Score["Reference metrics, rubric and claim checks"]
    Score --> MLflow["MLflow: aggregate metrics and parameters"]
    Score --> DB["PostgreSQL: example records and telemetry"]
    DB --> UI["Streamlit: comparison, annotation, blind A/B and errors"]
    DB --> Gate["Release gate: paired bootstrap and guardrails"]
    UI -->|Votes, annotations and sign-offs| DB
    Gate --> Report["pytest result and Markdown report"]
```

| Layer | Technology | Role |
| --- | --- | --- |
| Inference | Groq via the OpenAI SDK | Runs `openai/gpt-oss-20b` and `openai/gpt-oss-120b` |
| Experiment tracking | MLflow | Logs configuration parameters, split hashes, and aggregate metrics |
| Record storage | PostgreSQL, SQLAlchemy | Persists predictions, telemetry, annotations, votes, and gate reviews |
| Evaluation and statistics | Pydantic, scikit-learn, Sentence Transformers, NumPy | Validates judge outputs and computes metrics, agreement, and confidence intervals |
| Release check | pytest | Checks stored results and writes the regression report |
| Dashboard | Streamlit, Plotly | Hosts experiment comparison, human annotation and kappa, blind pairwise A/B, release gate, and error analysis |

### Project Structure

```text
llm-eval-platform/
├── .env.example                  # Environment file template
├── docker-compose.yml            # PostgreSQL and MLflow service definitions
├── pytest.ini                    # Pytest path configuration
├── requirements.txt              # Python dependencies
├── configs/experiments.yaml      # Experiment presets and defaults
├── data/
│   ├── raw/sample_qa.jsonl        # Support Q&A benchmark
│   └── splits/                   # Train, validation, test, and hash manifest
├── dashboard/app.py              # Five-tab Streamlit dashboard
├── docs/assets/                   # README workflow animation
├── reports/regression_report.md   # Generated release gate report
├── src/
│   ├── schemas.py                 # Pydantic data contracts
│   ├── db.py                      # SQLAlchemy models and database setup
│   ├── dataset.py                 # Split generation and hashing
│   ├── runner.py                  # Inference, telemetry, and retries
│   ├── metrics.py                 # Reference, rubric, and faithfulness metrics
│   ├── pairwise_and_human.py       # Automated pairwise helper and rater agreement
│   ├── experiment.py              # Experiment CLI and MLflow logging
│   └── release_gate.py            # Bootstrap gate and Markdown report
└── tests/test_release_gate.py     # pytest release check
```

## Essential Experiments

The presets default to `val` and use the same judge, `openai/gpt-oss-120b`. Compare results on the same split and confirm the dataset hashes match in MLflow.

| Experiment | Config key or entry point | Setting | What to inspect |
| --- | --- | --- | --- |
| Zero-shot vs. few-shot | `baseline_zeroshot` vs. `fewshot_3` | `few_shot_k` changes from 0 to 3 | Classification F1, `PARSE_ERROR` labels, and prompt tokens |
| Temperature and variability | `baseline_zeroshot` vs. `temp_high_variance` | Temperature changes from 0.0 to 0.9 and repeats from 1 to 5 | Correctness and output variability. Match `n_runs` in separate presets to isolate temperature. |
| Repeated model runs | `temp_high_variance` | Five generations per example | Per-example spread across `repeat_idx`. The logged `judge_correctness_std` summarizes all scored predictions in the run. |
| Small vs. large model | `baseline_zeroshot` vs. `large_model` | 20B vs. 120B inference model | Correctness, p95 latency, and estimated generation cost |
| Prompt A vs. Prompt B | `baseline_zeroshot` vs. `prompt_b_strict` | Stricter instructions to cite details and abstain when context is insufficient | Faithfulness, correctness, and abstention on unsupported questions |
| LLM vs. human judge | Streamlit → Human Annotation & Kappa | Automated and human correctness ratings | Raw agreement and quadratic Cohen's kappa on matched records |

## Statistical Release Gate

The gate averages stored records per experiment and example, then pairs the baseline and candidate on overlapping example IDs. It resamples candidate-minus-baseline correctness deltas 2,000 times to estimate a 95% confidence interval. The default regression floor is **−0.10 correctness points**. Candidate mean faithfulness must be at least **0.90**, candidate p95 latency must be at most **2,500 ms**, and the candidate-to-baseline generation cost ratio must be at most **1.50×**. The guardrails use the paired examples and their per-example averages.

```mermaid
flowchart TD
    Pair["Pair stored scores by example ID"] --> Check{"Overlap and all guardrails pass?"}
    Check -->|No| Fail["FAIL"]
    Check -->|Yes| High{"CI upper bound below the floor?"}
    High -->|Yes| Fail
    High -->|No| Low{"CI lower bound at or above the floor?"}
    Low -->|Yes| Pass["PASS"]
    Low -->|No| Review["INCONCLUSIVE"]
    Review --> Signoff{"Latest written sign-off"}
    Signoff -->|Approved| Proceed["pytest passes"]
    Signoff -->|Rejected or missing| Held["pytest fails"]
    Pass --> Proceed
    Fail --> Held
```

Record an `APPROVED` or `REJECTED` decision with a reviewer ID and written rationale in the dashboard's **Release Gate** tab. The pytest check writes [the regression report](reports/regression_report.md) with the verdict, guardrails, sign-off, and example-level regressions when the experiment data is available. The repository includes the pytest check for use in CI. Merge enforcement requires a CI workflow and a required check in the hosting service.

**Keep comparisons scoped to the intended runs.** The gate currently queries by experiment name and matches example IDs. It combines stored rows across run IDs, splits, and dataset hashes under the same name. Use distinct experiment keys or an isolated database when comparing a specific run pair or recording holdout results.

## Running Locally

Run these commands from the repository root.

### 1. Install dependencies and configure the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'psycopg[binary]'
```

Add the following to `.env` and replace the Groq key placeholder. The checked-in `.env.example` is currently empty.

```dotenv
GROQ_API_KEY=gsk_your_groq_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
DATABASE_URL=postgresql+psycopg://eval_user:eval_password@localhost:5432/eval_platform
MLFLOW_TRACKING_URI=http://localhost:5001
```

### 2. Start PostgreSQL and MLflow

```bash
docker compose up -d postgres
docker compose exec postgres pg_isready -h 127.0.0.1 -U eval_user -d eval_platform
```

When PostgreSQL accepts connections, start MLflow in a separate terminal with the virtual environment active.

```bash
python -m mlflow server \
  --backend-store-uri postgresql+psycopg://eval_user:eval_password@localhost:5432/eval_platform \
  --default-artifact-root ./mlruns \
  --host 127.0.0.1 \
  --port 5001
```

### 3. Generate splits and run validation experiments

```bash
python -c "from src.dataset import create_fixed_splits; print(create_fixed_splits())"
python -m src.experiment --exp baseline_zeroshot
python -m src.experiment --exp fewshot_3
python -m src.experiment --exp temp_high_variance
python -m src.experiment --exp large_model
python -m src.experiment --exp prompt_b_strict
```

**Current run blocker.** In [`src/metrics.py`](src/metrics.py), `llm_as_judge()` asks for claim and faithfulness fields, then parses the response as `JudgeRubricOutput`. A response that follows the prompt fails validation. Fresh end-to-end runs require the rubric prompt to request `correctness`, `completeness`, `conciseness`, and `reasoning` before they can reliably populate the database.

### 4. Run the release check and open the dashboard

After both validation experiments have stored results, run the release check and launch Streamlit. The MLflow UI runs on port `5001`.

```bash
BASELINE_EXP=baseline_zeroshot CANDIDATE_EXP=prompt_b_strict python -m pytest -v
PYTHONPATH=. python -m streamlit run dashboard/app.py
```

### 5. Evaluate the selected configuration on the holdout

Select the configuration using validation results. For the final test evaluation, copy the winning preset to a dedicated key such as `prompt_b_strict_holdout` in `configs/experiments.yaml` so the gate's validation records stay separate. Run the holdout once after selection.

```bash
python -m src.experiment --exp prompt_b_strict_holdout --split test
```

## Production Follow-ups

- Add a GitHub Actions workflow that runs the baseline and candidate against the same split and publishes the pytest regression report.
- Review the existing [`.gitignore`](.gitignore) as local artifacts and credentials are added.
- Expose the automated pairwise judge as a CLI that evaluates matching validation examples and persists votes for the Streamlit leaderboard.
