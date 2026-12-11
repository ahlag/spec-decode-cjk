"""Colab L4: where the KV cache goes when an EAGLE-3 drafter is loaded.

Starts the mixed.py server (no drafter, RedHat EAGLE-3, and EAGLE-3 with the drafter's
own embed_tokens skipped so it shares the verifier's) at DEBUG log level, prints vLLM's
startup memory accounting and the acceptance length on 64 short FLORES prompts, then
compares the drafter's embed_tokens and lm_head with the verifier's on CPU.
LONG=1 also runs the long-prompt workload of mixed.py at 16 clients (does sharing cut preemptions?).
Each drafter arm starts twice, with the torch.compile cache cleared and then warm,
because the profiling peak (and so the KV cache size) depends on it.

    colab run --gpu L4 --timeout 0 kaggle/kv_budget.py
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

VENV, SHA = "/tmp/venv", "bc6b89ad68217d7efa9e9a59631aebc1a04464a5"
ENV = {**os.environ, "HF_HOME": "/tmp/hf", "VLLM_LOGGING_LEVEL": "DEBUG"}
DRAFT = "RedHatAI/Qwen3-8B-speculator.eagle3"
EAGLE3 = {"method": "eagle3", "model": DRAFT, "num_speculative_tokens": 3}
KEEP = ("Model loading took|Memory profiling takes|Initial free memory|Free memory after profiling|"
        "Available KV cache memory|CUDA graph memory|KV cache size|worker requested memory|init memory snapshot|KVBUDGET")
ARMS = (("none", True), ("none", False), ("eagle3", True), ("eagle3", False), ("eagle3-shared", True),
        ("eagle3-shared", False))  # (name, cold cache)
ARMS = [a for a in ARMS if f"{a[0]}:{'cold' if a[1] else 'warm'}" in os.environ.get("ARMS", "none:cold,none:warm,eagle3:cold,eagle3:warm,eagle3-shared:cold")]
BASE = "http://127.0.0.1:8000"
LONG = os.environ.get("LONG") == "1"
LANGS = (("eng_Latn", "Write a short paragraph that continues the following text."),
         ("jpn_Jpan", "次の文章の続きを短い段落で書いてください。"))
SKIP = '''            if "embed_tokens" in name and os.environ.get("SKIP_DRAFT_EMBED"):
                print("KVBUDGET skipped draft", name, flush=True)
                continue
'''
BEFORE = '''    import gc, weakref
    old_embed = weakref.ref(draft_inner.embed_tokens.weight)
    old_module = weakref.ref(draft_inner.embed_tokens)
'''
SHARED = '''    gc.collect()
    print("KVBUDGET draft embed is target embed:", draft_inner.embed_tokens is target_inner.embed_tokens,
          "old draft embedding still alive:", old_embed() is not None,
          "allocated GiB:", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)
    import types
    def describe(r, obj):
        if isinstance(r, dict):
            return "dict keys=" + str([str(k)[:60] for k, v in r.items() if v is obj][:3])
        if isinstance(r, (list, tuple, set)):
            return f"{type(r).__name__} len={len(r)}"
        if isinstance(r, types.FunctionType):
            return "function " + r.__module__ + "." + r.__qualname__
        if isinstance(r, types.CellType):
            return "closure cell"
        return f"{type(r).__module__}.{type(r).__qualname__}"
    def walk(obj, depth, seen):
        if obj is None or depth > 7:
            return
        mine = [r for r in gc.get_referrers(obj) if id(r) not in seen and not isinstance(r, types.FrameType)]
        for r in mine[:6]:
            seen.add(id(r))
            print("KVBUDGET", "  " * depth, describe(r, obj), flush=True)
            walk(r, depth + 1, seen)
    print("KVBUDGET old embedding module alive:", old_module() is not None, flush=True)
    walk(old_module(), 0, {id(locals())})
'''


def sh(cmd: str | list[str], check: bool = True) -> None:
    # The Colab kernel only forwards what Python prints, so capture and print.
    r = subprocess.run(cmd, shell=isinstance(cmd, str), env=ENV, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
    if check and r.returncode:
        sys.exit(f"FAILED: {cmd}")


# NIGHTLY=0 pins the 12-08 build of the earlier runs, which predates #54209 and #72722.
if os.environ.get("NIGHTLY", "1") == "1":
    sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && uv pip install -q --python {VENV}/bin/python vllm "
       "--prerelease=allow --extra-index-url https://wheels.vllm.ai/nightly --torch-backend=auto")
else:
    sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && uv pip install -q --python {VENV}/bin/python "
       f"\"vllm==0.35.0rc1.dev466+gbc6b89ad6\" --prerelease=allow --extra-index-url https://wheels.vllm.ai/{SHA} --torch-backend=auto")
sh(f"{VENV}/bin/python -c 'import vllm; print(\"VLLM\", vllm.__version__)'")

site = subprocess.check_output([f"{VENV}/bin/python", "-c", "import vllm, os; print(os.path.dirname(vllm.__file__))"], text=True).strip()
src = f"{site}/model_executor/models/llama_eagle3.py"
code, anchor = open(src).read(), '            if "t2d" in name:\n'
assert code.count(anchor) == 1
open(src, "w").write(code.replace(anchor, SKIP + anchor).replace("import torch\n", "import os\n\nimport torch\n", 1))
src = f"{site}/v1/worker/gpu/spec_decode/eagle/utils.py"
code, anchor = open(src).read(), "    maybe_share_target_embed(eagle_model, draft_inner, target_inner)\n"
assert code.count(anchor) == 1
open(src, "w").write(code.replace(anchor, BEFORE + anchor + SHARED))
sh("mkdir -p /tmp/flores && cd /tmp/flores && curl -sLO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar -xzf flores200_dataset.tar.gz")


def counters() -> dict[str, float]:
    out = {}
    for line in urllib.request.urlopen(f"{BASE}/metrics", timeout=30).read().decode().splitlines():
        m = re.match(r"vllm:(?:spec_decode_)?(num_drafts|num_accepted_tokens|num_preemptions)(?:_total)?(?:\{[^}]*\})? ([0-9.e+]+)$", line)
        if m:
            out[m[1]] = out.get(m[1], 0.0) + float(m[2])
    return out


def ask(prompt: str, max_tokens: int = 128) -> int:
    body = {"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1200))["usage"]["completion_tokens"]


def accept_len() -> None:
    for code, instr in LANGS:
        sents = open(f"/tmp/flores/flores200_dataset/devtest/{code}.devtest", encoding="utf-8").read().splitlines()[:32]
        before, t0 = counters(), time.time()
        with ThreadPoolExecutor(8) as ex:
            tok = sum(ex.map(ask, [f"{instr}\n\n{s}" for s in sents]))
        d = {k: v - before.get(k, 0.0) for k, v in counters().items()}
        print("ACCEPT", code, "tok/s", round(tok / (time.time() - t0), 1),
              "accept_len", round(1 + d["num_accepted_tokens"] / d["num_drafts"], 3) if d.get("num_drafts") else None, flush=True)


def long_run(conc: int = 16) -> None:
    jobs = []
    for code, instr in LANGS:
        sents = open(f"/tmp/flores/flores200_dataset/devtest/{code}.devtest", encoding="utf-8").read().splitlines()
        jobs.append([f"{instr}\n\n" + " ".join(sents[(i * 7 + j) % len(sents)] for j in range(30)) for i in range(64)])
    prompts = [p for pair in zip(*jobs) for p in pair]  # interleave en, ja
    before, t0 = counters(), time.time()
    with ThreadPoolExecutor(conc) as ex:
        tok = sum(ex.map(lambda p: ask(p, 256), prompts))
    d = {k: v - before.get(k, 0.0) for k, v in counters().items()}
    print("LONG conc", conc, "tok/s", round(tok / (time.time() - t0), 1), "preemptions", d.get("num_preemptions", 0),
          "accept_len", round(1 + d["num_accepted_tokens"] / d["num_drafts"], 3) if d.get("num_drafts") else None, flush=True)


for name, cold in ARMS:
    spec = None if name == "none" else EAGLE3
    if cold:
        sh("rm -rf ~/.cache/vllm/torch_compile_cache")
    ENV.pop("SKIP_DRAFT_EMBED", None)
    if name == "eagle3-shared":
        ENV["SKIP_DRAFT_EMBED"] = "1"
    flag = f"--speculative-config '{json.dumps(spec)}'" if spec else ""
    log = f"/tmp/server-{name}.log"
    p = subprocess.Popen(
        f"{VENV}/bin/vllm serve Qwen/Qwen3-8B --port 8000 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 16 "
        f"--gpu-memory-utilization 0.92 --no-enable-prefix-caching --generation-config vllm {flag} > {log} 2>&1",
        shell=True, env=ENV, start_new_session=True)
    for _ in range(180):
        time.sleep(10)
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            break
        except Exception:
            if p.poll() is not None:
                sh(f"tail -60 {log}")
                sys.exit("server failed")
    print(f"\n=== {name} {'cold' if cold else 'warm'} compile cache", flush=True)
    sh(f"grep -E '{KEEP}' {log} | grep -v Capturing | cut -c1-700; nvidia-smi --query-gpu=memory.used,memory.total --format=csv", check=False)
    if cold:
        accept_len()
    if LONG:
        long_run()
    os.killpg(p.pid, signal.SIGTERM)
    time.sleep(30)

check = f"""
import glob, torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
def get(pattern, key):
    for f in glob.glob(pattern, recursive=True):
        with safe_open(f, "pt") as s:
            if key in s.keys():
                return s.get_tensor(key)
hub = "/tmp/hf/hub/models--"
draft = get(hub + "{DRAFT.replace('/', '--')}/**/*.safetensors", "embed_tokens.weight")
target = get(hub + "Qwen--Qwen3-8B/**/*.safetensors", "model.embed_tokens.weight")
d, t = draft.float(), target.float()
rows = (d != t).any(dim=1)
ratio = d.norm(dim=1) / t.norm(dim=1)
print("ROW NORM RATIO quantiles 0/1/50/99/100%:", [round(ratio.quantile(q).item(), 4) for q in (0, .01, .5, .99, 1)],
      "rows with cosine < 0.999:", (torch.nn.functional.cosine_similarity(d, t, dim=1) < 0.999).sum().item())
print("EMBED", draft.shape, draft.dtype, "equal:", torch.equal(draft, target), "max abs diff:", (d - t).abs().max().item(),
      "rows that differ:", rows.sum().item(), "of", len(rows),
      "mean row cosine:", torch.nn.functional.cosine_similarity(d, t, dim=1).mean().item(),
      "norm ratio draft/target:", (d.norm() / t.norm()).item())
head = get(hub + "{DRAFT.replace('/', '--')}/**/*.safetensors", "lm_head.weight")
d2t = get(hub + "{DRAFT.replace('/', '--')}/**/*.safetensors", "d2t")
tied = get(hub + "Qwen--Qwen3-8B/**/*.safetensors", "lm_head.weight")
tied = target if tied is None else tied
ref = tied[d2t if d2t.max() >= len(d2t) else torch.arange(len(d2t)) + d2t].float()
print("LM_HEAD", head.shape, "equal to target rows:", torch.equal(head.float(), ref),
      "mean row cosine:", torch.nn.functional.cosine_similarity(head.float(), ref, dim=1).mean().item())
for repo, file in (("samal92/Qwen3-8B-eagle3-multilingual-language-vocab", "model.safetensors"),
                   ("lik93/Qwen3-8B-eagle3-multilingual-zh-hant", "model.safetensors")):
    with safe_open(hf_hub_download(repo, file), "pt") as f:
        d = f.get_tensor("embed_tokens.weight").float()
    ratio = d.norm(dim=1) / t.norm(dim=1)
    print("EMBED", repo, "equal to verifier:", torch.equal(d, t),
          "row norm ratio min/median/max:", [round(ratio.quantile(q).item(), 4) for q in (0, .5, 1)])
"""
if not LONG:
    sh([f"{VENV}/bin/python", "-c", check], check=False)
