"""Token counts per language from Aya translated_dolly answers (proxy for draft output)."""
import collections, json, sys
import pyarrow.dataset as ds
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

REV = "09069079fad96ad9c7f8781be8c1d70471dfa768"  # same revision head B's prompts came from
LANGS = {("zho", "Hans"): "zh-Hans", ("zho", "Hant"): "zh-Hant", ("jpn", "Jpan"): "ja", ("kor", "Hang"): "ko", ("hin", "Deva"): "hi",
         ("tam", "Taml"): "ta", ("tha", "Thai"): "th", ("arb", "Arab"): "ar", ("heb", "Hebr"): "he", ("rus", "Cyrl"): "ru"}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
fs = HfFileSystem()

def count(texts):
    c = collections.Counter()
    for i in range(0, len(texts), 2000):
        for ids in tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"]:
            c.update(ids)
    return c

out = {}
d = ds.dataset([f"datasets/CohereLabs/aya_collection@{REV}/translated_dolly/train-0000{i}-of-00002.parquet" for i in range(2)], filesystem=fs)
t = d.to_table(columns=["targets", "language", "script"], filter=ds.field("language").isin([l for l, _ in LANGS]))
keys, texts = list(zip(t["language"].to_pylist(), t["script"].to_pylist())), t["targets"].to_pylist()
for key, tag in LANGS.items():
    out[tag] = count([x for k, x in zip(keys, texts) if k == key and x])
    print(tag, sum(out[tag].values()), len(out[tag]), flush=True)
json.dump({k: dict(v) for k, v in out.items()}, open(sys.argv[1], "w"))
