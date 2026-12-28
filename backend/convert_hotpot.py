import json
import os
from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

out = []
for ex in ds:
    out.append({
        "_id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "type": ex["type"],
        "level": ex["level"],
        "supporting_facts": [[t, i] for t, i in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"])],
        "context": [[t, s] for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])],
    })

os.makedirs("benchmarks/data", exist_ok=True)
with open("benchmarks/data/hotpot_dev_distractor_v1.json", "w", encoding="utf-8") as f:
    json.dump(out, f)
print("wrote", len(out), "examples")