"""Colab L4: per-request speculative-decoding opt-out on a mixed en+ja workload.

vLLM main bc6b89ad6 (per-commit wheel) + prs-core.patch (vllm/ only: requests with
extra_args disable_spec_decode skip drafts). Qwen3-8B BF16, RedHat EAGLE-3, K=3.
Modes: target-only; spec for all; spec with ja requests opted out (vllm_xargs).
Workloads: short (1 FLORES sentence) and long (~30 sentences of context).

    python mixed.py        # in a dir that also holds prs-core.patch; results in ./results.json
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = os.environ.get("MIX_VENV", "/tmp/venv")
SHA = "bc6b89ad68217d7efa9e9a59631aebc1a04464a5"
ENV = {**os.environ, "HF_HOME": "/tmp/hf"}
BASE = "http://127.0.0.1:8000"
EAGLE3 = {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3}
LANGS = {"en": ("eng_Latn", "Write a short paragraph that continues the following text."),
         "ja": ("jpn_Jpan", "次の文章の続きを短い段落で書いてください。")}
N, MAX_TOKENS = int(os.environ.get("N", "64")), 256
# CONCS="16,4" KINDS=long OPT_OUT=0: the long-prompt check (does spec decode lose to preemption?)
CONCS = [int(c) for c in os.environ.get("CONCS", "16").split(",")]
KINDS, OPT_OUT = os.environ.get("KINDS", "short,long").split(","), os.environ.get("OPT_OUT", "1") == "1"


def sh(cmd: str, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, env=ENV)
    if check and r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {cmd}")
    return r.returncode


def counters() -> dict[str, float]:
    text = urllib.request.urlopen(f"{BASE}/metrics", timeout=30).read().decode()
    out = {}
    for line in text.splitlines():
        m = re.match(r"vllm:(?:spec_decode_)?(num_drafts|num_draft_tokens|num_accepted_tokens|num_preemptions)(?:_total)?(?:\{[^}]*\})? ([0-9.e+]+)$", line)
        if m:
            out[m[1]] = out.get(m[1], 0.0) + float(m[2])
    return out


def ask(job: tuple[str, str, bool]) -> dict:
    lang, prompt, off = job
    body = {"model": "bench", "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
            "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    if off:
        body["vllm_xargs"] = {"disable_spec_decode": 1}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1200))
    return {"lang": lang, "secs": time.time() - t0, "tok": r["usage"]["completion_tokens"]}


def prompts(kind: str) -> list[tuple[str, str]]:
    jobs = []
    for lang, (code, instr) in LANGS.items():
        sents = (HERE / f"flores/flores200_dataset/devtest/{code}.devtest").read_text("utf-8").splitlines()
        for i in range(N):
            ctx = sents[i] if kind == "short" else " ".join(sents[(i * 7 + j) % len(sents)] for j in range(30))
            jobs.append((lang, f"{instr}\n\n{ctx}"))
    return [j for pair in zip(jobs[:N], jobs[N:]) for j in pair]  # interleave en, ja


def run(name: str, kind: str, off_langs: set[str], conc: int = CONCS[0]) -> dict:
    jobs = [(lang, p, lang in off_langs) for lang, p in prompts(kind)]
    before, t0 = counters(), time.time()
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(ask, jobs))
    secs = time.time() - t0
    d = {k: v - before.get(k, 0.0) for k, v in counters().items()}
    row = {"mode": name, "kind": kind, "conc": conc, "preemptions": d.get("num_preemptions", 0), "secs": round(secs, 1), "tok_per_s": round(sum(r["tok"] for r in res) / secs, 1),
           "drafts": d.get("num_drafts", 0), "accept_len": round(1 + d.get("num_accepted_tokens", 0) / d["num_drafts"], 3) if d.get("num_drafts") else None}
    for lang in LANGS:
        rs = [r for r in res if r["lang"] == lang]
        row[f"{lang}_req_tok_per_s"] = round(sum(r["tok"] / r["secs"] for r in rs) / len(rs), 2)
    print("ROW", json.dumps(row), flush=True)
    return row


def serve(spec: dict | None) -> subprocess.Popen:
    flag = f"--speculative-config '{json.dumps(spec)}'" if spec else ""
    p = subprocess.Popen(
        f"{VENV}/bin/vllm serve Qwen/Qwen3-8B --port 8000 --served-model-name bench --dtype bfloat16 "
        f"--max-model-len 4096 --max-num-seqs {max(CONCS)} --gpu-memory-utilization 0.92 --no-enable-prefix-caching "
        f"--generation-config vllm {flag} > {HERE}/server-{'spec' if spec else 'none'}.log 2>&1",
        shell=True, env=ENV, start_new_session=True)
    for _ in range(180):
        time.sleep(10)
        if p.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=5)
            sh(f"grep -m2 -E 'KV cache size|Maximum concurrency' {HERE}/server-{'spec' if spec else 'none'}.log", check=False)
            return p
        except Exception:
            pass
    sh(f"tail -40 {HERE}/server-{'spec' if spec else 'none'}.log", check=False)
    sys.exit("server failed")


sh(f"mkdir -p {HERE}/flores && cd {HERE}/flores && curl -sLO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar -xzf flores200_dataset.tar.gz")
sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && uv pip install -q --python {VENV}/bin/python \"vllm==0.35.0rc1.dev466+gbc6b89ad6\" --prerelease=allow "
   f"--extra-index-url https://wheels.vllm.ai/{SHA} --torch-backend=auto")
site = subprocess.check_output([f"{VENV}/bin/python", "-c", "import vllm, os; print(os.path.dirname(vllm.__path__[0]))"], text=True).strip()
sh(f"{VENV}/bin/python -c 'import vllm; print(vllm.__version__)'")
sh(f"cd {site} && patch -p1 --forward < {HERE}/prs-core.patch && grep -c spec_decode_disabled vllm/v1/request.py vllm/v1/core/sched/*.py")

rows = []
for spec, modes in [(None, [("none", set())]), (EAGLE3, [("spec-all", set())] + [("spec-ja-off", {"ja"})] * OPT_OUT)]:
    server = serve(spec)
    run("warmup", "short", set())
    for kind in KINDS:
        for conc in CONCS:
            for name, off in modes:
                rows.append(run(name, kind, off, conc))
    os.killpg(server.pid, signal.SIGTERM)
    time.sleep(30)
(HERE / "results.json").write_text(json.dumps(rows, indent=1))
print("RESULTS", json.dumps(rows))
