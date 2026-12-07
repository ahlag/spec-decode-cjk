"""Measured speculative-decoding acceptance per output language, against a running server.

For each language: send N chat requests (FLORES-200 sentence + "continue this text" in
that language, greedy, thinking off), and diff the server's spec-decode counters before
and after. Mean acceptance length = 1 + accepted / drafts (the +1 is the bonus token).

    python3 accept.py <tag> [n_prompts]     # server on 127.0.0.1:8000, model name "bench"
"""

import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
BASE = os.environ.get("BASE", "http://127.0.0.1:8000")
CONC = int(os.environ.get("CONC", "4"))  # client threads
LANGS = {  # label -> (FLORES code, instruction written in that language)
    "en": ("eng_Latn", "Write a short paragraph that continues the following text."),
    "zh-Hans": ("zho_Hans", "请续写下面这段文字，写一小段。"),
    "zh-Hant": ("zho_Hant", "請續寫下面這段文字，寫一小段。"),
    "ja": ("jpn_Jpan", "次の文章の続きを短い段落で書いてください。"),
    "ko": ("kor_Hang", "다음 글에 이어지는 짧은 단락을 써 주세요."),
    "hi": ("hin_Deva", "नीचे दिए गए पाठ को आगे बढ़ाते हुए एक छोटा अनुच्छेद लिखिए।"),
    "th": ("tha_Thai", "เขียนย่อหน้าสั้น ๆ ที่ต่อจากข้อความต่อไปนี้"),
}
if os.environ.get("LANGS"):  # e.g. LANGS=en,ja; default is every language above
    LANGS = {k: LANGS[k] for k in os.environ["LANGS"].split(",")}
# Rough output-language checks: share of characters per script, and Simplified vs
# Traditional by a few high-frequency characters that differ between the two.
SIMP, TRAD = set("为会与国这对们说时个来学发经开关样还过"), set("為會與國這對們說時個來學發經開關樣還過")


def counters() -> dict[str, float]:
    text = urllib.request.urlopen(f"{BASE}/metrics", timeout=30).read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"vllm:spec_decode_(\w+?)(?:_total)?(\{[^}]*\})? ([0-9.e+]+)$", line)
        if m and not m[1].endswith("_created"):
            pos = re.search(r'position="(\d+)"', m[2] or "")
            out[m[1] + (f"[{pos[1]}]" if pos else "")] = out.get(m[1], 0.0) * 0 + float(m[3])
    return out


def ask(prompt: str) -> tuple[str, int]:
    body = {"model": "bench", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["choices"][0]["message"]["content"] or "", r["usage"]["completion_tokens"]


def share(text: str, lo: int, hi: int) -> float:
    cs = [c for c in text if not c.isspace()]
    return sum(lo <= ord(c) <= hi for c in cs) / max(1, len(cs))


def main(tag: str, n: int) -> None:
    rows = []
    for lang, (code, instr) in LANGS.items():
        sents = (HERE / f"data/flores/flores200_dataset/devtest/{code}.devtest").read_text("utf-8").splitlines()[:n]
        before = counters()
        t0 = time.time()
        with ThreadPoolExecutor(CONC) as ex:
            res = list(ex.map(ask, [f"{instr}\n\n{s}" for s in sents]))
        secs = time.time() - t0
        outs, ntok = [r[0] for r in res], sum(r[1] for r in res)
        d = {k: v - before.get(k, 0.0) for k, v in counters().items()}
        text = "".join(outs)
        drafts = d.get("num_drafts") or float("nan")  # no counters when speculation is off
        pos = [d[k] / drafts for k in sorted(d) if k.startswith("num_accepted_tokens_per_pos[")]
        row = {
            "tag": tag, "lang": lang, "n": len(outs), "conc": CONC, "drafts": d.get("num_drafts", 0),
            "tok_per_s": ntok / secs,
            "mean_accept_len": 1 + d.get("num_accepted_tokens", 0) / drafts,
            "draft_accept_rate": d.get("num_accepted_tokens", 0) / (d.get("num_draft_tokens") or float("nan")),
            "per_pos": [round(p, 3) for p in pos],
            "han": share(text, 0x4E00, 0x9FFF), "kana": share(text, 0x3040, 0x30FF),
            "hangul": share(text, 0xAC00, 0xD7AF), "ascii": share(text, 0x21, 0x7E),
            "deva": share(text, 0x0900, 0x097F), "thai": share(text, 0x0E00, 0x0E7F),
            "simp_vs_trad": [sum(c in SIMP for c in text), sum(c in TRAD for c in text)],
        }
        rows.append(row)
        print(f"{lang:8} {row['tok_per_s']:7.1f} tok/s  accept_len {row['mean_accept_len']:.2f}  rate {row['draft_accept_rate']:.1%}  "
              f"per-pos {row['per_pos']}  han {row['han']:.0%} kana {row['kana']:.0%} "
              f"hangul {row['hangul']:.0%} ascii {row['ascii']:.0%}  S/T {row['simp_vs_trad']}", flush=True)
        (HERE / f"outputs-{tag}-{lang}.jsonl").write_text(
            "\n".join(json.dumps({"prompt": s, "output": o}, ensure_ascii=False) for s, o in zip(sents, outs)), "utf-8")
    (HERE / f"accept-{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)
