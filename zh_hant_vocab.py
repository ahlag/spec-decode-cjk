"""Swap N draft-vocabulary tokens of an EAGLE-3 head for the most frequent zh-Hant tokens it lacks.

Adds the top-N zh-Hant tokens missing from the head, and drops the N head tokens with the lowest
pooled frequency over the head's own languages. Never dropped: special tokens, and tokens that are
also in RedHat's vocabulary (kept as a stand-in for English and chat/markdown output, which the
count corpus does not contain). Prints held-out FLORES devtest coverage for several N and writes
d2t.npy / t2d.npy in the Speculators format (sorted ids, d2t = ids - arange).

    python dolly_token_counts.py counts.json     # or per-language counts from regenerated answers
    python zh_hant_vocab.py counts.json 1000 out_dir
"""

import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from script_coverage import HEADS, D, t2d

FLORES = {"en": "eng_Latn", "zh-Hans": "zho_Hans", "zh-Hant": "zho_Hant", "ja": "jpn_Jpan", "ko": "kor_Hang", "hi": "hin_Deva",
          "ta": "tam_Taml", "th": "tha_Thai", "ar": "arb_Arab", "he": "heb_Hebr", "ru": "rus_Cyrl"}
FIRST_SPECIAL = 151643  # Qwen3: <|endoftext|> and everything after it


def swap(base: np.ndarray, keep: np.ndarray, counts: dict[str, dict[int, int]], n: int) -> np.ndarray:
    """Return a new t2d mask: `base` plus the top-n missing zh-Hant tokens, minus n low-use tokens."""
    hant = counts["zh-Hant"]
    add = [t for t in sorted(hant, key=lambda t: (-hant[t], t)) if not base[t]][:n]
    # Pooled relative frequency, so languages with more text do not outvote the others.
    pooled = np.zeros(len(base))
    for c in counts.values():
        total = sum(c.values())
        for t, k in c.items():
            pooled[t] += k / total
    cand = [t for t in np.flatnonzero(base) if not keep[t] and t < FIRST_SPECIAL]
    drop = sorted(cand, key=lambda t: (pooled[t], t))[: len(add)]
    new = base.copy()
    new[add] = True
    new[drop] = False
    assert new.sum() == base.sum() and new[FIRST_SPECIAL:].sum() == base[FIRST_SPECIAL:].sum()
    return new


if __name__ == "__main__":
    counts = {lang: {int(t): k for t, k in c.items()} for lang, c in json.load(open(sys.argv[1])).items()}
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    base, keep = t2d(HEADS["B"]), t2d(HEADS["RedHat"])
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    heldout = {lang: [i for x in (D / f"{code}.devtest").read_text("utf-8").splitlines() for i in tok(x)["input_ids"]] for lang, code in FLORES.items()}
    sizes = sorted({0, 500, 1000, 2000, 4000, n})
    masks = {k: swap(base, keep, counts, k) for k in sizes}
    print("held-out FLORES devtest token coverage by number of swapped tokens")
    print(f"{'lang':8}" + "".join(f"{k:>8}" for k in sizes))
    for lang, ids in heldout.items():
        print(f"{lang:8}" + "".join(f"{np.mean(masks[k][ids]):8.1%}" for k in sizes))
    if len(sys.argv) > 3:
        out = Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        ids = np.flatnonzero(masks[n])
        np.save(out / "d2t.npy", ids - np.arange(len(ids)))
        np.save(out / "t2d.npy", masks[n])
        print(f"wrote {out}/d2t.npy and t2d.npy ({len(ids)} tokens, {n} swapped)")
