import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./eval_platform.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class EvaluationRecord(Base):
    __tablename__ = "evaluation_records"
    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_name = Column(String, index=True)
    mlflow_run_id = Column(String, index=True)
    dataset_hash = Column(String)
    split = Column(String)
    example_id = Column(String, index=True)
    repeat_idx = Column(Integer, default=0)
    model = Column(String)
    temperature = Column(Float)
    prompt_version = Column(String)
    question = Column(Text)
    context = Column(Text)
    reference_answer = Column(Text)
    output = Column(Text)
    expected_label = Column(String, nullable=True)
    predicted_label = Column(String, nullable=True)
    latency_ms = Column(Float)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    cost_usd = Column(Float)
    metrics_json = Column(JSON)  # Stores exact_match, cosine_sim, judge_score, faithfulness, etc.
    created_at = Column(DateTime, default=datetime.utcnow)

class HumanAnnotation(Base):
    __tablename__ = "human_annotations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    record_id = Column(Integer, index=True)
    annotator_id = Column(String, index=True)
    correctness_score = Column(Integer)  # 1-5 scale matching LLM judge
    is_hallucinated = Column(Integer)    # 0 or 1
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class PairwiseVote(Base):
    __tablename__ = "pairwise_votes"
    id = Column(Integer, primary_key=True, autoincrement=True)
    example_id = Column(String)
    model_a = Column(String)
    model_b = Column(String)
    winner = Column(String)  # "model_a", "model_b", or "tie"
    judge_type = Column(String)  # "human" or "llm"
    swapped_order = Column(Integer)  # 1 if B was shown first (tracks position bias)
    created_at = Column(DateTime, default=datetime.utcnow)

class ReleaseGateReview(Base):
    __tablename__ = "release_gate_reviews"
    id = Column(Integer, primary_key=True, autoincrement=True)
    baseline_exp = Column(String, index=True)
    candidate_exp = Column(String, index=True)
    gate_status = Column(String)        # "INCONCLUSIVE"
    reviewer_id = Column(String)
    decision = Column(String)           # "APPROVED" or "REJECTED"
    rationale = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

def init_db():
    Base.metadata.create_all(bind=engine)