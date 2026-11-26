import hashlib
import json
from pathlib import Path
from typing import List, Tuple
from sklearn.model_selection import train_test_split
from src.schemas import EvalExample

def compute_file_hash(filepath: Path) -> str:
    return hashlib.sha256(filepath.read_bytes()).hexdigest()[:12]

def create_fixed_splits(
    raw_path: str = "data/raw/sample_qa.jsonl",
    out_dir: str = "data/splits",
    seed: int = 42,
) -> dict:
    """Splits raw JSONL into deterministic 20% train (few-shot pool), 40% val, 40% test."""
    raw_file = Path(raw_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in raw_file.read_text().splitlines() if line.strip()]
    labels = [r.get("expected_label", "DEFAULT") for r in rows]

    # Stratify if every class has >= 3 samples, else random deterministic split
    stratify_1 = labels if min(labels.count(l) for l in set(labels)) >= 3 else None
    train_rows, temp_rows = train_test_split(rows, test_size=0.8, random_state=seed, stratify=stratify_1)

    temp_labels = [r.get("expected_label", "DEFAULT") for r in temp_rows]
    stratify_2 = temp_labels if min(temp_labels.count(l) for l in set(temp_labels)) >= 2 else None
    val_rows, test_rows = train_test_split(temp_rows, test_size=0.5, random_state=seed, stratify=stratify_2)

    hashes = {}
    for split_name, split_data in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        path = out / f"{split_name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in split_data) + "\n")
        hashes[split_name] = compute_file_hash(path)

    (out / "manifest.json").write_text(json.dumps({"seed": seed, "hashes": hashes}, indent=2))
    return hashes

def load_split(split: str = "val", splits_dir: str = "data/splits") -> Tuple[List[EvalExample], str]:
    path = Path(splits_dir) / f"{split}.jsonl"
    examples = [EvalExample(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    return examples, compute_file_hash(path)