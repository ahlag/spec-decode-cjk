"""Colab (one A100): extend samstealth's multilingual EAGLE-3 head B to zh-Hant, then benchmark.

Recipe (Megan Flynn, #sig-spec-decode): add the new language's top tokens to the trained head's
vocabulary, fine-tune on a small amount of data. Stages, each skipped if its output exists:

  prompts  Aya translated_dolly (zho, Hant) + a few replay prompts per language head B knows
  regen    Qwen3-8B answers them, thinking off (head B's own settings)
  prep     speculators prepare-data
  hs       verifier hidden states, offline (server is stopped before training)
  init     head B + new d2t/t2d + lm_head reloaded for the new mapping (speculators#1502) = "swap"
  train    3 epochs from init at lr 1e-5 = "ft"
  bench    accept.py at 16 clients: none / head B / swap / ft

    LR=1e-4 ANSWERS=3 python zh_hant_run.py   # 3 answers per prompt x 1 epoch, vs 1 answer x 3 epochs
    python zh_hant_run.py      # run from a checkout of ahlag/spec-decode-cjk, in /content
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent  # spec-decode-cjk checkout: accept.py, zh-hant/*.npy
# ANSWERS=3: sample 3 answers per prompt and train 1 epoch, i.e. the same number of passes as 1 answer x 3 epochs.
# Own ROOT, because the stages skip when their output exists. Hidden states are ~3x larger (~100 GiB).
ANSWERS = int(os.environ.get("ANSWERS", "1"))
EPOCHS = int(os.environ.get("EPOCHS", "3" if ANSWERS == 1 else "1"))
TAG = "" if ANSWERS == 1 else f"-ans{ANSWERS}-ep{EPOCHS}"
ROOT, VENV, SPEC = Path(os.environ.get("ZH_ROOT", f"/content/zh{TAG}")), os.environ.get("ZH_VENV", "/tmp/venv"), "/content/speculators"
SPEC_SHA = "6dca1b351bd08ee0aba220cc4d40eb477af4ff6d"
MODEL, HEAD_B = "Qwen/Qwen3-8B", "samal92/Qwen3-8B-eagle3-multilingual-language-vocab"
N_HANT, N_REPLAY = int(os.environ.get("N_HANT", "1500")), int(os.environ.get("N_REPLAY", "50"))
# FlashInfer sampler off: its JIT build fails on Colab (venv nvcc vs CUDA toolkit headers); PyTorch sampling instead
ENV = {**os.environ, "HF_HOME": "/tmp/hf", "PATH": f"{VENV}/bin:{os.environ['PATH']}", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
PY = f"{VENV}/bin/python"
D2T, T2D = REPO / "zh-hant/d2t.npy", REPO / "zh-hant/t2d.npy"
LR = os.environ.get("LR", "1e-5")  # LR=1e-4 adds a second fine-tune arm next to the default one
FT = "ft" if LR == "1e-5" else f"ft-lr{LR}"
PREP, HS, INIT, CKPT = ROOT / "prep", ROOT / "prep/hidden_states", ROOT / "init", ROOT / ("ckpt" if FT == "ft" else f"ckpt-{LR}")
if os.environ.get("NOSWAP") == "1":  # control arm: same fine-tune on head B's own vocabulary (run after the default arms)
    FT, INIT, CKPT = f"ft-noswap-lr{LR}", ROOT / "init-noswap", ROOT / f"ckpt-noswap-{LR}"
    D2T, T2D = ROOT / "b-d2t.npy", ROOT / "b-t2d.npy"
FT += TAG
SERVE = (f"--port 8000 --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.90")


def sh(cmd: str, check: bool = True, **env: str) -> int:
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, env={**ENV, **env}, executable="/bin/bash")
    if check and r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {cmd}")
    return r.returncode


def py(code: str) -> None:
    f = ROOT / "_step.py"
    f.write_text(code)
    sh(f"{PY} {f}")


class Server:
    """A vLLM server in the background; stopped (and its GPU memory released) on exit."""

    def __init__(self, cmd: str, log: Path):
        self.cmd, self.log = cmd, log

    def __enter__(self):
        print(f"\n$ {self.cmd} > {self.log}", flush=True)
        self.p = subprocess.Popen(f"{self.cmd} > {self.log} 2>&1", shell=True, env=ENV, start_new_session=True)
        for _ in range(180):
            time.sleep(10)
            if self.p.poll() is not None:
                break
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                print("server up", flush=True)
                return self
            except Exception:
                pass
        sh(f"grep -n -i -E 'error|traceback|out of memory|unrecognized' {self.log} | cut -c1-300 | tail -30; tail -5 {self.log}", check=False)
        self.__exit__()
        sys.exit(f"FAILED: server did not start ({self.log})")

    def __exit__(self, *a):
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        time.sleep(25)


def stage(name: str, done: Path, _last=[""]) -> bool:
    if _last[0] and _last[0] == os.environ.get("STOP_AFTER"):  # e.g. STOP_AFTER=prompts to test one stage
        sys.exit(0)
    _last[0] = name
    if done.exists():
        print(f"\n===== {name}: already done ({done}) =====", flush=True)
        return False
    print(f"\n===== {name} =====", flush=True)
    return True


ROOT.mkdir(parents=True, exist_ok=True)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1")
gpu_mib = int(subprocess.run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0])
if gpu_mib < 20000:  # Colab falls back to a T4 when the chosen GPU is unavailable; Qwen3-8B BF16 needs ~16.4 GB
    sys.exit(f"FAILED: GPU has {gpu_mib} MiB, need an L4 or A100")
if stage("setup", Path(VENV) / "bin/speculators"):
    sh(f"test -d {SPEC} || (git clone -q https://github.com/vllm-project/speculators {SPEC} && git -C {SPEC} checkout -q {SPEC_SHA})")
    sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && "
       f"uv pip install -q --python {PY} vllm==0.34.0 {SPEC} --torch-backend=auto")
if stage("flores", REPO / "data/flores/flores200_dataset/devtest"):
    sh(f"mkdir -p {REPO}/data/flores && cd {REPO}/data/flores && "
       "curl -sLO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar -xzf flores200_dataset.tar.gz "
       "&& rm flores200_dataset.tar.gz")

if stage("prompts", ROOT / "prompts.jsonl"):
    py(f'''
import json, random
import pyarrow.dataset as ds
from huggingface_hub import HfFileSystem, hf_hub_download
REV = "09069079fad96ad9c7f8781be8c1d70471dfa768"  # the revision head B's prompts came from
LANGS = {{("zho", "Hant"): "zh-Hant", ("zho", "Hans"): "zh-Hans", ("jpn", "Jpan"): "ja", ("kor", "Hang"): "ko", ("hin", "Deva"): "hi",
         ("tam", "Taml"): "ta", ("tha", "Thai"): "th", ("arb", "Arab"): "ar", ("heb", "Hebr"): "he", ("rus", "Cyrl"): "ru"}}
d = ds.dataset([f"datasets/CohereLabs/aya_collection@{{REV}}/translated_dolly/train-0000{{i}}-of-00002.parquet" for i in range(2)], filesystem=HfFileSystem())
t = d.to_table(columns=["inputs", "language", "script"], filter=ds.field("language").isin([l for l, _ in LANGS])).to_pylist()
by = {{tag: [r["inputs"] for r in t if (r["language"], r["script"]) == key and r["inputs"] and len(r["inputs"]) <= 1200 and "<unk>" not in r["inputs"]] for key, tag in LANGS.items()}}
en = [json.loads(l) for l in open(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"))]
by["en"] = [r["instruction"] + (f"\\nContext:{{r['context']}}" if r["context"] else "") for r in en if len(r["instruction"]) + len(r["context"]) <= 1200]
rng, rows = random.Random(20261208), []
for tag, texts in by.items():
    for i, x in enumerate(rng.sample(texts, {N_HANT} if tag == "zh-Hant" else {N_REPLAY})):
        for k in range({ANSWERS}):  # same prompts in every arm; each copy gets its own sampled answer
            rows.append({{"id": f"{{tag}}-{{i}}" + (f"-a{{k}}" if k else ""), "messages": [{{"role": "user", "content": x}}]}})
rng.shuffle(rows)
open("{ROOT}/prompts.jsonl", "w").write("\\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\\n")
print("prompts:", len(rows), {{k: len(v) for k, v in by.items()}})
''')

if stage("regen", ROOT / "regen.jsonl"):
    with Server(f"vllm serve {MODEL} {SERVE} --generation-config vllm", ROOT / "server-regen.log"):
        sampling = json.dumps({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
        sh(f"speculators regenerate-responses --endpoint http://127.0.0.1:8000/v1/chat/completions --dataset {ROOT}/prompts.jsonl "
           f"--max-tokens 768 --concurrency 64 --seed 0 --sampling-params '{sampling}' --outfile {ROOT}/regen.raw.jsonl --resume")
    py(f'''
import json
SIMP, TRAD = set("为会与国这对们说时个来学发经开关样还过"), set("為會與國這對們說時個來學發經開關樣還過")
rows = [json.loads(l) for l in open("{ROOT}/regen.raw.jsonl")]
def simplified(r):  # a zh-Hant prompt answered in Simplified teaches the wrong script
    a = r["text"].split("<|im_start|>assistant")[-1]
    return r["primary_id"].startswith("zh-Hant-") and sum(c in SIMP for c in a) > sum(c in TRAD for c in a)
keep = [r for r in rows if not simplified(r)]
open("{ROOT}/regen.jsonl", "w").write("\\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\\n")
ntok = sum(len(r["input_ids"]) for r in keep)
print(f"REGEN distinct rows {{len({{tuple(r['input_ids']) for r in keep}})}} / {{len(keep)}}")
print(f"REGEN rows {{len(rows)}}, dropped as Simplified {{len(rows) - len(keep)}}, kept tokens {{ntok}}, hidden states ~{{ntok * 32 / 2**20:.0f}} GiB")
''')

if stage("prep", PREP / "token_freq.pt"):
    sh(f"speculators prepare-data --model {MODEL} --data {ROOT}/regen.jsonl --output {PREP} --seq-length 4096 --no-skip-token-freq")
    sh(f"ls {PREP} | head -20")

if stage("hs", ROOT / "hs.done"):
    with Server(f"{PY} {SPEC}/scripts/launch_vllm.py {MODEL} -- {SERVE}", ROOT / "server-hs.log"):
        sh(f"speculators generate-offline-data --preprocessed-data {PREP} --endpoint http://localhost:8000/v1 "
           f"--output {HS} --concurrency 32 --validate-outputs")
    sh(f"ls {HS} | wc -l; du -sh {HS}; touch {ROOT}/hs.done")

if os.environ.get("NOSWAP") == "1" and stage("init-noswap", INIT / "config.json"):
    py(f'''
import numpy as np
from speculators.models.eagle3 import Eagle3DraftModel
cfg = Eagle3DraftModel.config_class.from_pretrained("{HEAD_B}")
cfg.transformer_layer_config._attn_implementation = "eager"
m = Eagle3DraftModel.from_pretrained("{HEAD_B}", config=cfg)
np.save("{D2T}", m.d2t.cpu().numpy()); np.save("{T2D}", m.t2d.cpu().numpy())
m.save_pretrained("{INIT}")
print("INIT-NOSWAP d2t", m.d2t.shape, m.d2t.dtype, "t2d", m.t2d.shape, m.t2d.dtype, int(m.t2d.sum()))
''')

if stage("init", INIT / "config.json"):
    py(f'''
import numpy as np, torch
from speculators.models.eagle3 import Eagle3DraftModel
t2d, d2t = torch.from_numpy(np.load("{T2D}")), torch.from_numpy(np.load("{D2T}"))
cfg = Eagle3DraftModel.config_class.from_pretrained("{HEAD_B}")
cfg.transformer_layer_config._attn_implementation = "eager"
m = Eagle3DraftModel.from_pretrained("{HEAD_B}", config=cfg, t2d=t2d, d2t=d2t)
stale = int((m.lm_head.weight != m.verifier_lm_head.weight).any(dim=1).sum())
m._load_verifier_weights(overwrite_lm_head=True)  # speculators#1502: lm_head otherwise keeps the old mapping's rows
assert torch.equal(m.lm_head.weight, m.verifier_lm_head.weight) and torch.equal(m.t2d.cpu(), t2d)
m.save_pretrained("{INIT}")
print(f"INIT lm_head rows on the old mapping before the reload: {{stale}} / {{len(d2t)}}")
''')

TRAINED = ROOT / ("train.done" if FT == "ft" else f"train-{FT}.done")
if stage(f"train {FT}", TRAINED):
    sh(f"{PY} -m speculators.train --verifier-name-or-path {MODEL} --from-pretrained {INIT} --data-path {PREP} "
       f"--hidden-states-path {HS} --on-missing raise --save-path {CKPT} --no-resume-from-checkpoint "
       f"--draft-vocab-size 32000 --d2t-path {D2T} --t2d-path {T2D} "
       f"--epochs {EPOCHS} --lr {LR} --scheduler-type cosine --scheduler-warmup-ratio 0.04 --total-seq-len 4096 --num-workers 4 "
       f"2>&1 | tee {ROOT}/train-{FT}.log | grep -v -E '^\\s*$' | tail -60")
    sh(f"find {CKPT} -name config.json | xargs ls -la; touch {TRAINED}")

ft = max(CKPT.rglob("config.json"), key=lambda p: p.stat().st_mtime).parent
print(f"\nfine-tuned checkpoint: {ft}", flush=True)
langs = json.load(urllib.request.urlopen(f"https://huggingface.co/{HEAD_B}/resolve/main/config.json"))["speculators_config"]["languages"]
for d, declared in ((INIT, langs), (ft, [*langs, "zh-Hant"])):  # upstream speculators does not write the field yet (#1494)
    c = json.loads((d / "config.json").read_text())
    c["speculators_config"]["languages"] = declared
    (d / "config.json").write_text(json.dumps(c, indent=2))

ARMS = {"none": None, "headB": HEAD_B, "swap": str(INIT), FT: str(ft)}
# EXTRA_ARMS="name=path,...": already-trained heads benched on the same GPU, so their ratios compare with this run's
ARMS.update(a.split("=", 1) for a in os.environ.get("EXTRA_ARMS", "").split(",") if a)
BENCH_LANGS = os.environ.get("BENCH_LANGS", "zh-Hant,zh-Hans,ja,ko,en")
for name, head in ARMS.items():
    if not stage(f"bench {name}", REPO / f"accept-zhhant-{name}-c16.json"):
        continue
    spec = json.dumps({"method": "eagle3", "model": head, "num_speculative_tokens": 3})
    flag = f"--speculative-config '{spec}'" if head else ""
    with Server(f"vllm serve {MODEL} {SERVE.replace('0.90', '0.92')} --served-model-name bench --max-num-seqs 16 "
                f"--no-enable-prefix-caching --generation-config vllm {flag}", ROOT / f"server-{name}.log"):
        sh(f"cd {REPO} && {PY} accept.py warmup-{name} 8", check=False, CONC="16", LANGS=BENCH_LANGS)
        sh(f"cd {REPO} && {PY} accept.py zhhant-{name}-c16 100", check=False, CONC="16", LANGS=BENCH_LANGS)

res = {n: {r["lang"]: r for r in json.loads((REPO / f"accept-zhhant-{n}-c16.json").read_text())} for n in dict.fromkeys(["none", "headB", "swap", "ft", *ARMS])
       if (REPO / f"accept-zhhant-{n}-c16.json").exists()}
print("\nSUMMARY speedup vs none (accept_len)")
for lang in BENCH_LANGS.split(","):
    base = res["none"][lang]["tok_per_s"]
    print(f"{lang:8}" + "".join(f"  {n} {res[n][lang]['tok_per_s'] / base:.2f}x ({res[n][lang]['mean_accept_len']:.2f})" for n in res if n != "none"))
print("RESULTS", json.dumps({n: [{k: r[k] for k in ("lang", "tok_per_s", "mean_accept_len", "per_pos", "simp_vs_trad")} for r in v.values()] for n, v in res.items()}, ensure_ascii=False))
sh(f"du -sh {ft} {INIT}", check=False)
print("RUN_DONE")
