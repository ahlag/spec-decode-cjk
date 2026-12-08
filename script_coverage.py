"""Per-language token cost and draft-vocabulary coverage on FLORES-200 devtest (parallel text).

For each language: Qwen3-8B tokens per sentence (vs English), share of CJK characters the
tokenizer splits into >1 token, and the share of target tokens each draft head's pruned
vocabulary (t2d) can propose. Also: zh-Hant tokens never seen in zh-Hans text, and how much
of that slice each head covers. Reads only t2d from each head (HTTP range reads, no weights).

    python script_coverage.py      # needs transformers, numpy; FLORES under data/flores
"""

import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

D = Path(__file__).parent / "data/flores/flores200_dataset/devtest"
HEADS = {"RedHat": "RedHatAI/Qwen3-8B-speculator.eagle3",
         "B": "samal92/Qwen3-8B-eagle3-multilingual-language-vocab"}
LANGS = [("en", "eng_Latn"), ("zh-Hans", "zho_Hans"), ("zh-Hant", "zho_Hant"), ("ja", "jpn_Jpan"), ("ko", "kor_Hang")]


def t2d(repo: str) -> np.ndarray:
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
    rd = lambda a, b: urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})).read()
    n = struct.unpack("<Q", rd(0, 7))[0]
    m = json.loads(rd(8, 7 + n))["t2d"]
    a, b = m["data_offsets"]
    return np.frombuffer(rd(8 + n + a, 8 + n + b - 1), dtype=np.uint8 if m["dtype"] in ("BOOL", "U8") else np.int64).astype(bool)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    heads = {k: t2d(v) for k, v in HEADS.items()}
    lines = {lang: (D / f"{code}.devtest").read_text("utf-8").splitlines() for lang, code in LANGS}
    ids = {lang: [i for x in s for i in tok(x)["input_ids"]] for lang, s in lines.items()}
    en = len(ids["en"]) / len(lines["en"])
    print(f"{'lang':8} {'tok/sent':>8} {'vs en':>6} {'multi-tok chars':>15} " + " ".join(f"{'in ' + k:>9}" for k in heads))
    for lang, s in lines.items():
        per = len(ids[lang]) / len(s)
        chars = [c for x in s for c in x if ord(c) > 0x2E80]
        multi = sum(len(tok(c)["input_ids"]) > 1 for c in chars) / max(1, len(chars))
        cov = [np.mean([v[i] for i in ids[lang]]) for v in heads.values()]
        print(f"{lang:8} {per:8.1f} {per / en:5.2f}x {multi:15.1%} " + " ".join(f"{c:9.1%}" for c in cov))
    only = [i for i in ids["zh-Hant"] if i not in set(ids["zh-Hans"])]
    print(f"zh-Hant tokens never seen in zh-Hans text: {len(only) / len(ids['zh-Hant']):.1%}; "
          + ", ".join(f"covered by {k} {np.mean([v[i] for i in only]):.1%}" for k, v in heads.items()))
