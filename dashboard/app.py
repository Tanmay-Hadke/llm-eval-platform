import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import random
import pandas as pd
import plotly.express as px
import streamlit as st
from src.db import (
    SessionLocal, EvaluationRecord, HumanAnnotation,
    PairwiseVote, ReleaseGateReview, init_db
)
from src.release_gate import evaluate_release_gate, generate_markdown_report
from src.pairwise_and_human import compute_inter_rater_agreement
# from src.release_gate import evaluate_release_gate

init_db()
st.set_page_config(page_title="LLM Eval Platform", layout="wide")
st.title("LLM Evaluation & Experimentation Platform")

db = SessionLocal()
records = db.query(EvaluationRecord).all()

if not records:
    st.warning("No evaluation runs found yet. Run `python -m src.experiment --exp baseline_zeroshot` first.")
    st.stop()

df = pd.DataFrame([{
    "record_id": r.id,
    "experiment": r.experiment_name,
    "model": r.model,
    "temperature": r.temperature,
    "example_id": r.example_id,
    "repeat_idx": r.repeat_idx,
    "question": r.question,
    "context": r.context,
    "reference": r.reference_answer,
    "output": r.output,
    "expected_label": r.expected_label,
    "predicted_label": r.predicted_label,
    "latency_ms": r.latency_ms,
    "cost_usd": r.cost_usd,
    "exact_match": (r.metrics_json or {}).get("exact_match", 0),
    "cosine_sim": (r.metrics_json or {}).get("cosine_sim", 0),
    "judge_correctness": (r.metrics_json or {}).get("judge_correctness", 0),
    "judge_reasoning": (r.metrics_json or {}).get("judge_reasoning", ""),
    "faithfulness": (r.metrics_json or {}).get("faithfulness", 0),
    "unsupported_claims": (r.metrics_json or {}).get("unsupported_claims", []),
} for r in records])

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Experiment Comparison",
    "2. Human Annotation & Kappa",
    "3. Blind Pairwise A/B",
    "4. Release Gate",
    "5. Error Analysis",
])

with tab1:
    summary = df.groupby("experiment", as_index=False).agg(
        judge_mean=("judge_correctness", "mean"),
        judge_std=("judge_correctness", "std"),
        faithfulness=("faithfulness", "mean"),
        cosine_sim=("cosine_sim", "mean"),
        latency_p95=("latency_ms", lambda s: s.quantile(0.95)),
        total_cost=("cost_usd", "sum"),
    )
    st.dataframe(summary, use_container_width=True)
    fig = px.scatter(
        summary, x="total_cost", y="judge_mean", size="latency_p95",
        color="experiment", title="Quality vs Cost (Bubble Size = p95 Latency)"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Human Annotation Queue & Inter-Rater Agreement")
    annotator = st.text_input("Annotator ID", value="engineer_1")

    # Let annotators pick a specific record_id so two raters can overlap easily
    record_ids = df["record_id"].tolist()
    selected_rec_id = st.selectbox("Select Record ID to Annotate (or share ID with a 2nd rater)", record_ids)
    sample_row = df[df["record_id"] == selected_rec_id].iloc[0]

    st.markdown(f"**Question:** {sample_row['question']}")
    st.info(f"**Context:** {sample_row['context']}")
    st.markdown(f"**Reference:** {sample_row['reference']}")
    st.success(f"**Model Output ({sample_row['experiment']}):** {sample_row['output']}")

    score = st.slider("Human Correctness Score (1-5)", 1, 5, 4)
    halluc = st.checkbox("Contains unsupported claim / hallucination?")
    if st.button("Save Annotation"):
        db.add(HumanAnnotation(
            record_id=int(sample_row["record_id"]),
            annotator_id=annotator.strip(),
            correctness_score=score,
            is_hallucinated=int(halluc),
        ))
        db.commit()
        st.toast(f"Annotation saved for {annotator}!")

    st.divider()
    anns = db.query(HumanAnnotation).all()
    if len(anns) >= 2:
        ann_df = pd.DataFrame([{
            "record_id": a.record_id,
            "annotator_id": a.annotator_id,
            "human_score": a.correctness_score,
        } for a in anns])

        col_k1, col_k2 = st.columns(2)

        # A. LLM Judge vs. Human Agreement
        with col_k1:
            st.markdown("#### LLM Judge vs. Human")
            merged_llm = ann_df.merge(df[["record_id", "judge_correctness"]], on="record_id")
            agree_llm = compute_inter_rater_agreement(
                merged_llm["human_score"].tolist(),
                merged_llm["judge_correctness"].astype(int).tolist(),
            )
            st.metric("Quadratic Cohen's Kappa", agree_llm["cohens_kappa"])
            st.metric("Exact Agreement Rate", f"{agree_llm['raw_agreement']*100:.1f}%")

        # B. Human vs. Human Agreement
        with col_k2:
            st.markdown("#### Human vs. Human")
            annotators = sorted(ann_df["annotator_id"].unique().tolist())
            if len(annotators) >= 2:
                r1 = st.selectbox("Rater 1", annotators, index=0, key="h2h_r1")
                r2 = st.selectbox("Rater 2", annotators, index=1, key="h2h_r2")
                # Keep latest score per (annotator, record_id)
                d1 = ann_df[ann_df["annotator_id"] == r1].drop_duplicates("record_id", keep="last")
                d2 = ann_df[ann_df["annotator_id"] == r2].drop_duplicates("record_id", keep="last")
                overlap = d1.merge(d2, on="record_id", suffixes=("_1", "_2"))

                if len(overlap) >= 2:
                    agree_hh = compute_inter_rater_agreement(
                        overlap["human_score_1"].tolist(),
                        overlap["human_score_2"].tolist(),
                    )
                    st.metric(
                        f"Human-vs-Human Kappa (n={len(overlap)})",
                        agree_hh["cohens_kappa"],
                    )
                    st.metric("Exact Agreement Rate", f"{agree_hh['raw_agreement']*100:.1f}%")
                else:
                    st.info("Annotate at least 2 overlapping Record IDs with both raters to compute Kappa.")
            else:
                st.info("Add annotations under a second Annotator ID (e.g., `engineer_2`) on the same Record IDs.")

with tab3:
    st.subheader("Blind Side-by-Side Comparison")
    exps = df["experiment"].unique().tolist()
    if len(exps) >= 2:
        col_ab1, col_ab2 = st.columns(2)
        exp_a = col_ab1.selectbox("Model A", exps, index=0)
        exp_b = col_ab2.selectbox("Model B", exps, index=1)
        common_ids = sorted(list(
            set(df[df["experiment"] == exp_a]["example_id"])
            & set(df[df["experiment"] == exp_b]["example_id"])
        ))
        if common_ids:
            ex_id = st.selectbox("Example ID", common_ids)
            out_a = df[(df["experiment"] == exp_a) & (df["example_id"] == ex_id)].iloc[0]["output"]
            out_b = df[(df["experiment"] == exp_b) & (df["example_id"] == ex_id)].iloc[0]["output"]

            swap = hash(f"{ex_id}_{exp_a}_{exp_b}") % 2 == 1
            left, right = (out_b, out_a) if swap else (out_a, out_b)
            col1, col2 = st.columns(2)
            col1.markdown("### Response 1"); col1.write(left)
            col2.markdown("### Response 2"); col2.write(right)

            choice = st.radio("Which response is better?", ["Response 1", "Response 2", "Tie"], horizontal=True)
            if st.button("Submit Blind Vote"):
                winner = "tie" if choice == "Tie" else (
                    "model_a"
                    if ((choice == "Response 1" and not swap) or (choice == "Response 2" and swap))
                    else "model_b"
                )
                db.add(PairwiseVote(
                    example_id=ex_id,
                    model_a=exp_a,
                    model_b=exp_b,
                    winner=winner,
                    judge_type="human",
                    swapped_order=int(swap),
                ))
                db.commit()
                st.success(f"Vote recorded! (Revealed winner: {winner})")

    st.divider()
    st.subheader("Blind Pairwise Win-Rate Leaderboard")
    votes = db.query(PairwiseVote).all()
    if not votes:
        st.caption("No pairwise votes recorded yet. Submit votes above to populate the leaderboard.")
    else:
        stats = {}
        for v in votes:
            for m in (v.model_a, v.model_b):
                stats.setdefault(m, {"wins": 0, "losses": 0, "ties": 0, "matches": 0})
            stats[v.model_a]["matches"] += 1
            stats[v.model_b]["matches"] += 1

            if v.winner == "model_a":
                stats[v.model_a]["wins"] += 1
                stats[v.model_b]["losses"] += 1
            elif v.winner == "model_b":
                stats[v.model_b]["wins"] += 1
                stats[v.model_a]["losses"] += 1
            else:
                stats[v.model_a]["ties"] += 1
                stats[v.model_b]["ties"] += 1

        lb_rows = []
        for model_name, s in stats.items():
            # Standard win rate: (wins + 0.5 * ties) / matches
            win_rate = (s["wins"] + 0.5 * s["ties"]) / max(s["matches"], 1)
            lb_rows.append({
                "experiment": model_name,
                "matches": s["matches"],
                "wins": s["wins"],
                "ties": s["ties"],
                "losses": s["losses"],
                "win_rate_%": round(win_rate * 100, 1),
            })

        lb_df = pd.DataFrame(lb_rows).sort_values("win_rate_%", ascending=False)
        st.dataframe(lb_df, use_container_width=True)
        fig_lb = px.bar(
            lb_df,
            x="experiment",
            y="win_rate_%",
            color="experiment",
            title="Blind Pairwise Win Rate (%) — Ties Count as 0.5",
        )
        st.plotly_chart(fig_lb, use_container_width=True)

with tab4:
    st.subheader("Statistical Release Gate & Human Sign-Off Queue")
    exps = df["experiment"].unique().tolist()
    if len(exps) >= 2:
        col_g1, col_g2 = st.columns(2)
        b_exp = col_g1.selectbox("Baseline", exps, index=0, key="gate_base")
        c_exp = col_g2.selectbox("Candidate", exps, index=1, key="gate_cand")

        if st.button("Run Release Gate Check"):
            st.session_state["gate_result"] = evaluate_release_gate(b_exp, c_exp)
            st.session_state["gate_pair"] = (b_exp, c_exp)

        if "gate_result" in st.session_state and st.session_state.get("gate_pair") == (b_exp, c_exp):
            res = st.session_state["gate_result"]
            ci_low, ci_high = res.get("quality_delta_ci95", [0.0, 0.0])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Verdict", res["status"])
            m2.metric("Quality Delta (95% CI)", f"{res['quality_delta_mean']:+.3f}", f"[{ci_low:+.3f}, {ci_high:+.3f}]")
            m3.metric("Faithfulness", f"{res['candidate_faithfulness']:.3f}")
            m4.metric("Cost Ratio", f"{res['cost_ratio']:.2f}x")

            if res["status"] == "PASS":
                st.success("PASS — Candidate meets quality, reliability, and cost guardrails.")
            elif res["status"] == "INCONCLUSIVE":
                st.warning(f"INCONCLUSIVE — Escalated to Human Review: {res['inconclusive_flags']}")
            else:
                st.error(f"FAIL — Release blocked: {res['failures']}")

            # Export / Download Markdown Report
            md_report = generate_markdown_report(b_exp, c_exp, res)
            st.download_button(
                label="Download Markdown Regression Report",
                data=md_report,
                file_name=f"regression_{c_exp}_vs_{b_exp}.md",
                mime="text/markdown",
            )

            # Human Sign-Off Form for INCONCLUSIVE results
            if res["status"] == "INCONCLUSIVE":
                st.markdown("### Human Review Sign-Off")
                with st.form("review_signoff_form"):
                    reviewer = st.text_input("Reviewer ID", value="lead_engineer")
                    decision = st.radio("Decision", ["APPROVED", "REJECTED"], horizontal=True)
                    rationale = st.text_area("Written Rationale (required for audit trail)")
                    if st.form_submit_button("Submit Sign-Off"):
                        if not rationale.strip():
                            st.error("Please provide a written rationale before submitting.")
                        else:
                            db.add(ReleaseGateReview(
                                baseline_exp=b_exp,
                                candidate_exp=c_exp,
                                gate_status=res["status"],
                                reviewer_id=reviewer,
                                decision=decision,
                                rationale=rationale.strip(),
                            ))
                            db.commit()
                            st.success(f"Sign-off recorded ({decision}). Re-run pytest to apply.")

        # Audit Log of Past Human Sign-Offs
        st.markdown("### Sign-Off Audit Log")
        reviews = db.query(ReleaseGateReview).order_by(ReleaseGateReview.created_at.desc()).all()
        if reviews:
            st.dataframe(pd.DataFrame([{
                "timestamp": r.created_at,
                "baseline": r.baseline_exp,
                "candidate": r.candidate_exp,
                "reviewer": r.reviewer_id,
                "decision": r.decision,
                "rationale": r.rationale,
            } for r in reviews]), use_container_width=True)
        else:
            st.caption("No human sign-offs recorded yet.")

with tab5:
    st.subheader("Error Analysis & Hallucination Inspector")

    # 1. Slice Filters
    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    selected_exps = col_f1.multiselect(
        "Experiments",
        options=df["experiment"].unique().tolist(),
        default=df["experiment"].unique().tolist(),
    )
    max_judge = col_f2.slider("Max Judge Correctness", 1, 5, 3)
    max_faith = col_f3.slider("Max Faithfulness", 0.0, 1.0, 0.99, step=0.05)
    only_hallucinations = col_f4.checkbox("Only with unsupported claims", value=False)
    only_label_mismatch = col_f4.checkbox("Only label mismatches", value=False)

    # 2. Apply Filters (OR logic between low judge score & low faithfulness)
    filtered = df[df["experiment"].isin(selected_exps)].copy()
    filtered = filtered[
        (filtered["judge_correctness"] <= max_judge) | (filtered["faithfulness"] <= max_faith)
    ]
    if only_hallucinations:
        filtered = filtered[filtered["unsupported_claims"].apply(lambda x: len(x) > 0)]
    if only_label_mismatch:
        filtered = filtered[filtered["expected_label"] != filtered["predicted_label"]]

    st.metric(
        "Flagged Rows",
        f"{len(filtered)} / {len(df[df['experiment'].isin(selected_exps)])}",
    )

    if filtered.empty:
        st.success("No rows match the current failure filters.")
    else:
        # 3. Compact Overview Table
        st.dataframe(
            filtered[[
                "experiment", "example_id", "judge_correctness",
                "faithfulness", "expected_label", "predicted_label"
            ]],
            use_container_width=True,
        )

        # 4. Side-by-Side Deep-Dive Cards
        st.markdown("### Detailed Failure Inspection")
        for _, row in filtered.iterrows():
            header = (
                f"[{row['experiment']}] {row['example_id']} — "
                f"Judge: {row['judge_correctness']}/5 | Faithfulness: {row['faithfulness']:.2f}"
            )
            with st.expander(header):
                st.markdown(f"**Question:** {row['question']}")
                st.info(f"**Context:** {row['context']}")

                left, right = st.columns(2)
                with left:
                    st.markdown("**Reference Answer**")
                    st.success(row["reference"])
                    st.caption(f"Expected Label: `{row['expected_label']}`")
                with right:
                    st.markdown("**Model Output**")
                    st.warning(row["output"])
                    st.caption(f"Predicted Label: `{row['predicted_label']}`")

                st.markdown("**LLM Judge Reasoning**")
                st.write(row["judge_reasoning"] or "_No reasoning recorded._")

                if row["unsupported_claims"]:
                    st.error(f"**Unsupported Claims Detected:** {row['unsupported_claims']}")

db.close()