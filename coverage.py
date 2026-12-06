"""Draft-vocabulary coverage of EAGLE-3 heads per language (method of vllm#71515).

An EAGLE-3 head only proposes tokens in its pruned draft vocabulary (d2t). For each
language, on FLORES-200 devtest tokenized with the target tokenizer:

  tokens       share of target tokens that are in the draft vocabulary
  char-starts  same, over tokens that begin a non-ASCII character
  ceiling      tokens per verification step for an oracle drafter limited to the
               draft vocabulary, k draft tokens per step (full vocab ~= k+1)

Reference text stands in for model output, so this is an upper bound on acceptance,
not a measurement of it.

    uv run --python 3.12 --with tokenizers --with numpy coverage.py
"""

import json
import struct
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).parent
DATA = HERE / "data"
TARGET = "Qwen/Qwen3-8B"
HEADS = ["RedHatAI/Qwen3-8B-speculator.eagle3", "SwitchXDDD/multilingual-eagle3-qwen3-8b"]
LANGS = {  # label -> FLORES-200 code; hi/ta are controls against vllm#71515
    "en": "eng_Latn", "zh-Hans": "zho_Hans", "zh-Hant": "zho_Hant", "yue-Hant": "yue_Hant",
    "ja": "jpn_Jpan", "ko": "kor_Hang", "hi": "hin_Deva", "ta": "tam_Taml",
    "th": "tha_Thai", "ar": "arb_Arab", "he": "heb_Hebr", "ru": "rus_Cyrl",
}
DTYPES = {"I64": "<i8", "I32": "<i4", "BOOL": "?", "U8": "u1", "I8": "i1", "I16": "<i2"}


def fetch(url: str, rng: tuple[int, int] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "coverage-check"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def remote_tensors(repo: str, names: list[str]) -> dict[str, np.ndarray]:
    """Read named tensors out of a remote model.safetensors with range requests."""
    cache = DATA / f"{repo.replace('/', '__')}.npz"
    if cache.exists():
        return dict(np.load(cache))
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
    n = struct.unpack("<Q", fetch(url, (0, 7)))[0]
    header = json.loads(fetch(url, (8, 8 + n - 1)))
    out = {}
    for name in names:
        key = next((k for k in header if k == name or k.endswith("." + name)), None)
        if key is None:
            raise KeyError(f"{repo}: no tensor {name}; have {[k for k in header if 'd' in k][:20]}")
        meta = header[key]
        lo, hi = meta["data_offsets"]
        raw = fetch(url, (8 + n + lo, 8 + n + hi - 1))
        out[name] = np.frombuffer(raw, dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"])
    np.savez(cache, **out)
    return out


def draft_ids(repo: str) -> set[int]:
    """Target ids in the draft vocabulary. d2t holds offsets: target = draft + d2t[draft]."""
    t = remote_tensors(repo, ["d2t", "t2d"])
    d2t, t2d = t["d2t"].astype(np.int64).ravel(), t["t2d"].astype(bool).ravel()
    ids = np.arange(d2t.size) + d2t
    if not np.array_equal(ids, np.nonzero(t2d)[0]):  # do not guess the convention
        raise ValueError(f"{repo}: d2t offsets do not reproduce nonzero(t2d)")
    return set(ids.tolist())


def byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-level alphabet used by byte-level BPE vocabularies."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def script(ch: str) -> str | None:
    cp = ord(ch)
    if 0x3040 <= cp <= 0x30FF:
        return "kana"
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
        return "hangul"
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return "han"
    return None


def classify(tokenizer_json: Path) -> tuple[set[int], dict[int, set[str]]]:
    """(ids of tokens that begin a non-ASCII character, id -> scripts it contains)."""
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    dec = byte_decoder()
    special = {t["id"] for t in data.get("added_tokens", [])}
    starts, scripts = set(), {}
    for tok, i in data["model"]["vocab"].items():
        if i in special or any(c not in dec for c in tok):
            continue
        b = bytes(dec[c] for c in tok)
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            # byte fragment: a start only if it opens a character (no leading continuation byte)
            if not 0x80 <= b[0] <= 0xBF and not any(x in (0xC0, 0xC1) or x >= 0xF5 for x in b):
                starts.add(i)
            continue
        body = [c for c in s if not c.isspace()]
        if any(ord(c) > 127 and unicodedata.category(c)[0] not in "PS" for c in body):
            starts.add(i)
            scripts[i] = {sc for c in body if (sc := script(c))}
    return starts, scripts


def oracle_steps(in_vocab: list[bool], k: int) -> list[int]:
    """Tokens emitted per step: accepted drafts (run of in-vocab tokens, max k) + 1 bonus."""
    out, i, n = [], 0, len(in_vocab)
    while i < n:
        run = 0
        while run < k and i + run < n and in_vocab[i + run]:
            run += 1
        out.append(min(run + 1, n - i))
        i += run + 1
    return out


def flores(code: str) -> list[str]:
    p = DATA / "flores" / "flores200_dataset" / "devtest" / f"{code}.devtest"
    return [s for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def main(k: int = 3) -> None:
    DATA.mkdir(exist_ok=True)
    tj = DATA / "qwen3-8b-tokenizer.json"
    if not tj.exists():
        tj.write_bytes(fetch(f"https://huggingface.co/{TARGET}/resolve/main/tokenizer.json"))
    tok = Tokenizer.from_file(str(tj))
    starts, scripts = classify(tj)
    seqs = {l: [tok.encode(s, add_special_tokens=False).ids for s in flores(c)] for l, c in LANGS.items()}
    rows = []
    for head in HEADS:
        dv = draft_ids(head)
        print(f"\n## {head}: draft vocabulary {len(dv)} of {tok.get_vocab_size()}")
        print(f"{'lang':9}{'tok/sent':>9}{'tokens':>8}{'char-st':>9}{'han':>7}{'kana':>7}{'hangul':>8}{'ceiling':>9}{'full':>6}")
        for lang, ss in seqs.items():
            toks = [t for s in ss for t in s]
            st = [t for t in toks if t in starts]
            cov = lambda xs: sum(t in dv for t in xs) / len(xs) if xs else float("nan")
            by = {sc: cov([t for t in toks if sc in scripts.get(t, ())]) for sc in ("han", "kana", "hangul")}
            ceil = float(np.mean([np.mean(oracle_steps([t in dv for t in s], k)) for s in ss]))
            full = float(np.mean([np.mean(oracle_steps([True] * len(s), k)) for s in ss]))
            row = dict(head=head, lang=lang, k=k, tokens_per_sentence=len(toks) / len(ss),
                       token_coverage=cov(toks), char_start_coverage=cov(st), **by,
                       ceiling=ceil, full_vocab_ceiling=full)
            rows.append(row)
            f = lambda x: "    -  " if x != x else f"{x:7.1%}"
            print(f"{lang:9}{row['tokens_per_sentence']:9.1f}{f(row['token_coverage']):>8}"
                  f"{f(row['char_start_coverage']):>9}{f(by['han'])}{f(by['kana'])}{f(by['hangul']):>8}"
                  f"{ceil:9.2f}{full:6.2f}")
            miss = Counter(t for t in st if t not in dv).most_common(12)
            row["top_missing"] = [(tok.decode([t]), c) for t, c in miss]
        for r in rows[-len(seqs):]:
            if r["lang"] in ("zh-Hans", "zh-Hant", "ja", "ko"):
                print(f"  missing {r['lang']}: " + " ".join(f"{s}×{c}" for s, c in r["top_missing"]))
    (HERE / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
