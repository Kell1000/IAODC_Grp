import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "train": ROOT / "data" / "train.jsonl",
    "val": ROOT / "data" / "val.jsonl",
    "test": ROOT / "data" / "test.jsonl",
}

def load(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            obj = json.loads(line)
            for key in ("id", "instruction", "input", "output"):
                assert key in obj, f"{path.name}:{n}: champ manquant {key}"
            json.loads(obj["output"])  # output must itself be valid JSON
            rows.append(obj)
    return rows

sets = {}
all_ids = []
for name, path in FILES.items():
    rows = load(path)
    sets[name] = {re.sub(r"\s+", " ", r["input"].strip().lower()) for r in rows}
    all_ids.extend(r["id"] for r in rows)
    print(f"{name}: {len(rows)} exemples")

assert len(all_ids) == len(set(all_ids)), "IDs dupliqués détectés"
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    overlap = sets[a] & sets[b]
    print(f"Intersection {a}/{b}: {len(overlap)}")
    assert not overlap, f"Fuite détectée entre {a} et {b}"

print("AUDIT OK : JSON valide, IDs uniques, aucun input identique entre les splits.")
