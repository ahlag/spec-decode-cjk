"""Colab L4: where the time goes in one engine step, with and without EAGLE-3.

vLLM nightly, Qwen3-8B BF16, RedHat EAGLE-3, K=3, short FLORES prompts (en and ja run
separately because their acceptance differs), 16 clients and 1 client.
Appends timers to vllm/v1/worker/gpu/model_runner.py (no line-number patch) and reports
the median milliseconds per phase over steady decode steps (no prefill, full batch):

    prep         prepare_inputs + prepare_attn
    target_fwd   rest of execute_model (verify forward over 1+K tokens per request)
    sample       logits + rejection sampling
    draft_first  drafter pass 1 (propose minus the multi-step decode)
    draft_rest   drafter passes 2..K
    post         rest of sample_tokens
    outside      step period minus the two runner calls (scheduler, IPC, output)

STEP_PROF=sync calls torch.cuda.synchronize() around every timer, so GPU time lands in
the phase that queued it; it also removes the overlap vLLM gets from async work, so each
arm runs again with STEP_PROF=wall (period only) to show how much the timers cost.

    colab run --gpu L4 --timeout 0 kaggle/step_profile.py
    python kaggle/step_profile.py selftest      # no GPU: checks the summary arithmetic
"""

import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

VENV, OUT = "/tmp/venv", "/tmp/step-prof"
ENV = {**os.environ, "HF_HOME": "/tmp/hf"}
BASE = "http://127.0.0.1:8000"
EAGLE3 = {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3}
LANGS = {"en": ("eng_Latn", "Write a short paragraph that continues the following text."),
         "ja": ("jpn_Jpan", "次の文章の続きを短い段落で書いてください。")}
MAX_TOKENS = 256
RUNS = ((16, 64), (1, 8))  # (clients, requests per language)
TIMED = ("prepare_inputs", "prepare_attn", "sample", "sample_tokens", "propose", "draft_rest", "execute_model", "period")

PROF = r'''

# --- step_profile.py: per-step phase timers (STEP_PROF=sync|wall) ---
import os as _os

if _os.environ.get("STEP_PROF"):
    import json as _json
    import time as _time

    _SYNC = _os.environ["STEP_PROF"] == "sync"
    _out = open(_os.environ["STEP_PROF_OUT"], "a", buffering=1)
    _cur: dict = {}

    def _timed(cls, name, key):
        fn = getattr(cls, name)

        def w(*a, **k):
            if _SYNC:
                torch.cuda.synchronize()
            t = _time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                if _SYNC:
                    torch.cuda.synchronize()
                _cur[key] = _cur.get(key, 0.0) + _time.perf_counter() - t

        setattr(cls, name, w)

    for _n in ("prepare_inputs", "prepare_attn", "sample", "sample_tokens"):
        _timed(GPUModelRunner, _n, _n)
    _exec = GPUModelRunner.execute_model

    def _execute_model(self, *a, **k):
        spec = getattr(self, "speculator", None)
        if spec is not None and not getattr(type(spec), "_step_prof", False):
            type(spec)._step_prof = True
            _timed(type(spec), "propose", "propose")
            if hasattr(type(spec), "_run_multi_step_decode"):
                _timed(type(spec), "_run_multi_step_decode", "draft_rest")
        now = _time.perf_counter()
        if "t0" in _cur:  # the previous step ends where this one starts
            _cur["period"] = now - _cur.pop("t0")
            _out.write(_json.dumps(_cur) + "\n")
        _cur.clear()
        _cur["t0"], _cur["wall"] = now, _time.time()
        if _SYNC:
            torch.cuda.synchronize()
        t = _time.perf_counter()
        r = _exec(self, *a, **k)
        if _SYNC:
            torch.cuda.synchronize()
        _cur["execute_model"] = _time.perf_counter() - t
        st = self.execute_model_state
        if st is not None:
            b = st.input_batch
            _cur.update(nreqs=int(b.num_reqs), ntok=int(b.num_tokens), prefill=bool(b.has_prefill),
                        dummy=bool(k.get("dummy_run", a[2] if len(a) > 2 else False)))
        return r

    GPUModelRunner.execute_model = _execute_model
'''


def summarize(rows: list[dict], conc: int) -> dict:
    """Median ms per phase over steady decode steps: no prefill, every client in the batch."""
    steady = [r for r in rows if not r.get("dummy") and not r.get("prefill") and r.get("nreqs") == conc]
    if not steady:
        return {"steps": 0}
    m = {k: statistics.median(r.get(k, 0.0) for r in steady) * 1e3 for k in TIMED}
    return {
        "steps": len(steady),
        "tok_per_req": statistics.median(r["ntok"] / r["nreqs"] for r in steady),
        "period": round(m["period"], 2),
        "prep": round(m["prepare_inputs"] + m["prepare_attn"], 2),
        "target_fwd": round(m["execute_model"] - m["prepare_inputs"] - m["prepare_attn"], 2),
        "sample": round(m["sample"], 2),
        "draft_first": round(m["propose"] - m["draft_rest"], 2),
        "draft_rest": round(m["draft_rest"], 2),
        "post": round(m["sample_tokens"] - m["sample"] - m["propose"], 2),
        "outside": round(m["period"] - m["execute_model"] - m["sample_tokens"], 2),
    }


if sys.argv[1:] == ["selftest"]:
    compile(PROF, "prof", "exec")
    row = {"prepare_inputs": .001, "prepare_attn": .001, "execute_model": .020, "sample": .002, "propose": .009,
           "draft_rest": .006, "sample_tokens": .013, "period": .036, "nreqs": 16, "ntok": 64, "prefill": False}
    s = summarize([row, {**row, "prefill": True, "period": 9.0}, {**row, "nreqs": 3, "period": 9.0}], 16)
    assert s == {"steps": 1, "tok_per_req": 4.0, "period": 36.0, "prep": 2.0, "target_fwd": 18.0, "sample": 2.0,
                 "draft_first": 3.0, "draft_rest": 6.0, "post": 2.0, "outside": 3.0}, s
    sys.exit("selftest ok")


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
        m = re.match(r"vllm:(?:spec_decode_)?(num_drafts|num_accepted_tokens|num_preemptions)(?:_total)?(?:\{[^}]*\})? ([0-9.e+]+)$", line)
        if m:
            out[m[1]] = out.get(m[1], 0.0) + float(m[2])
    return out


def ask(prompt: str) -> int:
    body = {"model": "bench", "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
            "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1200))["usage"]["completion_tokens"]


def run(arm: str, lang: str, conc: int, n: int) -> dict:
    code, instr = LANGS[lang]
    sents = open(f"/tmp/flores/flores200_dataset/devtest/{code}.devtest", encoding="utf-8").read().splitlines()
    before, w0, t0 = counters(), time.time(), time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        toks = sum(ex.map(ask, [f"{instr}\n\n{s}" for s in sents[:n]]))
    secs, w1 = time.perf_counter() - t0, time.time()
    d = {k: v - before.get(k, 0.0) for k, v in counters().items()}
    time.sleep(1)  # the last step's row is written when the next step starts
    rows = [json.loads(line) for line in open(f"{OUT}/{arm}.jsonl")]
    row = {"arm": arm, "lang": lang, "conc": conc, "tok_per_s": round(toks / secs, 1), "preemptions": d.get("num_preemptions", 0),
           "accept_len": round(1 + d.get("num_accepted_tokens", 0) / d["num_drafts"], 3) if d.get("num_drafts") else None,
           **summarize([r for r in rows if w0 <= r["wall"] <= w1], conc)}
    print("STEP", json.dumps(row), flush=True)
    return row


def serve(arm: str, spec: dict | None, mode: str) -> subprocess.Popen:
    flag = f"--speculative-config '{json.dumps(spec)}'" if spec else ""
    log = f"{OUT}/server-{arm}.log"
    p = subprocess.Popen(
        f"{VENV}/bin/vllm serve Qwen/Qwen3-8B --port 8000 --served-model-name bench --dtype bfloat16 "
        f"--max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.92 --no-enable-prefix-caching "
        f"--generation-config vllm {flag} > {log} 2>&1",
        shell=True, env={**ENV, "STEP_PROF": mode, "STEP_PROF_OUT": f"{OUT}/{arm}.jsonl"}, start_new_session=True)
    for _ in range(180):
        time.sleep(10)
        if p.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=5)
            sh(f"grep -m2 -E 'KV cache size|Maximum concurrency' {log}", check=False)
            return p
        except Exception:
            pass
    sh(f"tail -40 {log}", check=False)
    sys.exit("server failed")


sh(f"mkdir -p {OUT} /tmp/flores && cd /tmp/flores && curl -sLO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar -xzf flores200_dataset.tar.gz")
sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && uv pip install -q --python {VENV}/bin/python vllm "
   "--prerelease=allow --extra-index-url https://wheels.vllm.ai/nightly --torch-backend=auto")
sh(f"{VENV}/bin/python -c 'import vllm; print(\"VLLM\", vllm.__version__)' && nvidia-smi --query-gpu=name,memory.total --format=csv")
site = subprocess.check_output([f"{VENV}/bin/python", "-c", "import vllm, os; print(os.path.dirname(vllm.__file__))"], text=True).strip()
with open(f"{site}/v1/worker/gpu/model_runner.py", "a") as f:
    f.write(PROF)

results = []
for arm, spec, mode in (("none-sync", None, "sync"), ("eagle3-sync", EAGLE3, "sync"), ("none-wall", None, "wall"), ("eagle3-wall", EAGLE3, "wall")):
    server = serve(arm, spec, mode)
    run(arm, "en", 16, 16)  # warm-up
    for conc, n in RUNS:
        for lang in LANGS:
            results.append(run(arm, lang, conc, n))
    os.killpg(server.pid, signal.SIGTERM)
    time.sleep(30)
print("RESULTS", json.dumps(results))
