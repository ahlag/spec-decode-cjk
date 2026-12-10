"""Speedup over target-only for one fixed draft vs the best draft per language, from l4-heads.tsv.

Mixes assume equal output tokens per language, so the mix speedup is the harmonic mean of the
per-language speedups. Upper bound: each language was measured alone, not in a mixed batch.
"""
import csv
from pathlib import Path

rows = [r for r in csv.reader((Path(__file__).parent / "l4-heads.tsv").open(), delimiter="\t")
        if r and not r[0].startswith("#") and r[0] != "config"]
tok_s = {(c, int(n), lang): float(s) for c, n, lang, s, *_ in rows}
HEADS, LANGS = ["redhat", "headA", "headB"], ["en", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "th"]

for conc in (1, 16):
    sp = lambda h, lang: tok_s[(h, conc, lang)] / tok_s[("none", conc, lang)]
    hmean = lambda xs: len(xs) / sum(1 / x for x in xs)
    print(f"concurrency {conc}: " + ", ".join(f"{l} " + "/".join(f"{sp(h, l):.2f}" for h in HEADS) for l in LANGS))
    for name, langs in [("7 languages", LANGS), ("en + ja", ["en", "ja"])]:
        fixed = ", ".join(f"{h} {hmean([sp(h, l) for l in langs]):.2f}x" for h in HEADS)
        best = hmean([max(sp(h, l) for h in HEADS) for l in langs])
        print(f"  {name}: fixed {fixed}; best draft per language {best:.2f}x")
