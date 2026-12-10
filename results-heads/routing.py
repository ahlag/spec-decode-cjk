"""Speedup over target-only for one fixed draft vs the best draft per language, from l4-heads.tsv.

Mixes assume equal output tokens per language: speedup = total target-only time / total draft time,
where time per language = 1 / tok_s. Upper bound: each language was measured alone, not in a mixed batch.
"""
import csv
from pathlib import Path

rows = [r for r in csv.reader((Path(__file__).parent / "l4-heads.tsv").open(), delimiter="\t")
        if r and not r[0].startswith("#") and r[0] != "config"]
tok_s = {(c, int(n), lang): float(s) for c, n, lang, s, *_ in rows}
HEADS, LANGS = ["redhat", "headA", "headB"], ["en", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "th"]

for conc in (1, 16):
    sp = lambda h, lang: tok_s[(h, conc, lang)] / tok_s[("none", conc, lang)]
    mix = lambda pick, langs: (sum(1 / tok_s[("none", conc, l)] for l in langs)
                               / sum(1 / pick(l) for l in langs))
    print(f"concurrency {conc}: " + ", ".join(f"{l} " + "/".join(f"{sp(h, l):.2f}" for h in HEADS) for l in LANGS))
    for name, langs in [("7 languages", LANGS), ("en + ja", ["en", "ja"])]:
        fixed = ", ".join(f"{h} {mix(lambda l: tok_s[(h, conc, l)], langs):.2f}x" for h in HEADS)
        best = mix(lambda l: max(tok_s[(h, conc, l)] for h in HEADS), langs)
        print(f"  {name}: fixed {fixed}; best draft per language {best:.2f}x")
