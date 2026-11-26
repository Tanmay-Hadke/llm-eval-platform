import argparse
import json
import os
import yaml
import mlflow
import numpy as np
from dotenv import load_dotenv
from src.db import init_db, SessionLocal, EvaluationRecord
from src.dataset import load_split
from src.runner import LLMRunner
from src.metrics import (
    exact_match, token_f1, embedding_similarity,
    classification_metrics, llm_as_judge, measure_hallucination,
)

load_dotenv()
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

def build_few_shot_block(k: int) -> str:
    if k <= 0:
        return ""
    train_examples, _ = load_split("train")
    blocks = []
    for ex in train_examples[:k]:
        blocks.append(
            f"Context: {ex.context}\nQuestion: {ex.question}\n"
            f"Output: {json.dumps({'answer': ex.reference_answer, 'label': ex.expected_label})}"
        )
    return "Examples:\n" + "\n---\n".join(blocks) + "\n\nNow answer:\n"

def run_experiment(exp_name: str, split_override: str = None):
    init_db()
    cfg = yaml.safe_load(open("configs/experiments.yaml"))
    defaults = cfg["defaults"]
    exp = {**defaults, **cfg["experiments"][exp_name]}
    split = split_override or exp["split"]

    examples, ds_hash = load_split(split)
    runner = LLMRunner()
    few_shot_prefix = build_few_shot_block(exp.get("few_shot_k", 0))

    mlflow.set_experiment("llm_eval_platform")
    with mlflow.start_run(run_name=exp_name) as mlrun:
        mlflow.log_params({
            "experiment_name": exp_name,
            "model": exp["model"],
            "temperature": exp["temperature"],
            "few_shot_k": exp.get("few_shot_k", 0),
            "prompt_version": exp["prompt_version"],
            "n_runs": exp["n_runs"],
            "split": split,
            "dataset_hash": ds_hash,
        })

        db = SessionLocal()
        all_em, all_f1, all_cos, all_judge, all_faith = [], [], [], [], []
        all_lat, all_cost = [], []
        y_true, y_pred = [], []

        for repeat_idx in range(exp["n_runs"]):
            for ex in examples:
                user_prompt = f"{few_shot_prefix}Context: {ex.context}\nQuestion: {ex.question}"
                res = runner.generate(
                    model=exp["model"],
                    system_prompt=exp["system_prompt"],
                    user_prompt=user_prompt,
                    temperature=exp["temperature"],
                    response_format={"type": "json_object"},
                )
                try:
                    parsed = json.loads(res["text"])
                    pred_answer = parsed.get("answer", res["text"])
                    pred_label = parsed.get("label", "UNKNOWN")
                except json.JSONDecodeError:
                    pred_answer, pred_label = res["text"], "PARSE_ERROR"

                em = exact_match(pred_answer, ex.reference_answer)
                tf1 = token_f1(pred_answer, ex.reference_answer)
                cos = embedding_similarity(pred_answer, ex.reference_answer)
                judge = llm_as_judge(runner, ex.question, ex.reference_answer, pred_answer, exp["judge_model"])
                halluc = measure_hallucination(runner, ex.context, pred_answer, exp["judge_model"])

                metrics = {
                    "exact_match": em,
                    "token_f1": tf1,
                    "cosine_sim": cos,
                    "judge_correctness": judge.correctness,
                    "judge_completeness": judge.completeness,
                    "judge_conciseness": judge.conciseness,
                    "judge_reasoning": judge.reasoning,
                    "faithfulness": halluc.faithfulness_score,
                    "unsupported_claims": halluc.unsupported_claims,
                }

                db.add(EvaluationRecord(
                    experiment_name=exp_name,
                    mlflow_run_id=mlrun.info.run_id,
                    dataset_hash=ds_hash,
                    split=split,
                    example_id=ex.id,
                    repeat_idx=repeat_idx,
                    model=exp["model"],
                    temperature=exp["temperature"],
                    prompt_version=exp["prompt_version"],
                    question=ex.question,
                    context=ex.context,
                    reference_answer=ex.reference_answer,
                    output=pred_answer,
                    expected_label=ex.expected_label,
                    predicted_label=pred_label,
                    latency_ms=res["latency_ms"],
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    cost_usd=res["cost_usd"],
                    metrics_json=metrics,
                ))

                all_em.append(em); all_f1.append(tf1); all_cos.append(cos)
                all_judge.append(judge.correctness); all_faith.append(halluc.faithfulness_score)
                all_lat.append(res["latency_ms"]); all_cost.append(res["cost_usd"])
                if ex.expected_label:
                    y_true.append(ex.expected_label); y_pred.append(pred_label)

        db.commit()
        db.close()

        summary = {
            "exact_match_mean": float(np.mean(all_em)),
            "token_f1_mean": float(np.mean(all_f1)),
            "cosine_sim_mean": float(np.mean(all_cos)),
            "judge_correctness_mean": float(np.mean(all_judge)),
            "judge_correctness_std": float(np.std(all_judge)),
            "faithfulness_mean": float(np.mean(all_faith)),
            "latency_p50_ms": float(np.percentile(all_lat, 50)),
            "latency_p95_ms": float(np.percentile(all_lat, 95)),
            "total_cost_usd": float(np.sum(all_cost)),
        }
        if y_true:
            summary.update(classification_metrics(y_true, y_pred))

        mlflow.log_metrics(summary)
        print(f"[{exp_name}] Completed. Summary:\n{json.dumps(summary, indent=2)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="Experiment key from configs/experiments.yaml")
    parser.add_argument("--split", default=None, help="Override split (train/val/test)")
    args = parser.parse_args()
    run_experiment(args.exp, args.split)