"""Seed a zh_hant_run.py directory with the 12-09 training data plus more replay prompts.

Writes ROOT/prompts.jsonl (the 12-09 prompts that survived the Simplified filter, plus EXTRA new
prompts for each replay language) and ROOT/regen.raw.jsonl (the 12-09 answers). zh_hant_run.py then
skips its prompts stage, and regenerate-responses --resume answers only the new prompts, so the
zh-Hant rows and the old replay rows are byte-identical to the 1e-4 / 3e-4 runs.

    python3 replay_prompts.py /content/zh-r200 150    # 50 -> 200 replay prompts per language
"""

import json
import random
import sys
import urllib.request
from pathlib import Path

import pyarrow.dataset as ds
from huggingface_hub import HfFileSystem, hf_hub_download

root, extra = Path(sys.argv[1]), int(sys.argv[2])
BASE = "https://huggingface.co/lik93/Qwen3-8B-eagle3-multilingual-zh-hant/resolve/main/data"
REV = "09069079fad96ad9c7f8781be8c1d70471dfa768"  # same Aya revision as zh_hant_run.py
LANGS = {("zho", "Hans"): "zh-Hans", ("jpn", "Jpan"): "ja", ("kor", "Hang"): "ko", ("hin", "Deva"): "hi", ("tam", "Taml"): "ta",
         ("tha", "Thai"): "th", ("arb", "Arab"): "ar", ("heb", "Hebr"): "he", ("rus", "Cyrl"): "ru"}


def jsonl(url: str) -> list[dict]:
    return [json.loads(line) for line in urllib.request.urlopen(url).read().decode().splitlines() if line.strip()]


regen = jsonl(f"{BASE}/regen.jsonl")
kept = {r["primary_id"] for r in regen}
prompts = [p for p in jsonl(f"{BASE}/prompts.jsonl") if p["id"] in kept]
used = {p["messages"][0]["content"] for p in prompts}

d = ds.dataset([f"datasets/CohereLabs/aya_collection@{REV}/translated_dolly/train-0000{i}-of-00002.parquet" for i in range(2)],
               filesystem=HfFileSystem())
t = d.to_table(columns=["inputs", "language", "script"], filter=ds.field("language").isin([l for l, _ in LANGS])).to_pylist()
by = {tag: [r["inputs"] for r in t if (r["language"], r["script"]) == key and r["inputs"] and len(r["inputs"]) <= 1200
            and "<unk>" not in r["inputs"]] for key, tag in LANGS.items()}
en = [json.loads(l) for l in open(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"))]
by["en"] = [r["instruction"] + (f"\nContext:{r['context']}" if r["context"] else "") for r in en if len(r["instruction"]) + len(r["context"]) <= 1200]

rng, new = random.Random(20261210), []
for tag, texts in by.items():
    fresh = [x for x in dict.fromkeys(texts) if x not in used]
    new += [{"id": f"{tag}-x{i}", "messages": [{"role": "user", "content": x}]} for i, x in enumerate(rng.sample(fresh, extra))]
rows = prompts + new
rng.shuffle(rows)

root.mkdir(parents=True, exist_ok=True)
(root / "prompts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
(root / "regen.raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in regen))
assert len({r["id"] for r in rows}) == len(rows) and kept <= {r["id"] for r in rows}
print(f"prompts {len(rows)} (kept {len(prompts)} + new {len(new)}), seeded answers {len(regen)}")
