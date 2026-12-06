"""Kaggle GPU T4 x2: Qwen3-8B (FP16, tensor-parallel 2) with no speculation, the EAGLE-3
head and the DFlash draft, K=3. For each: accept.py at concurrency 1 (20 prompts per
language) and 16 (100 prompts per language). Results land in /kaggle/working/run.

Built by kaggle/push.sh, which embeds accept.py (a Kaggle script kernel is one file)."""

import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ACCEPT_B64 = "@ACCEPT@"
VENV, RUN = "/tmp/venv", Path("/kaggle/working/run")
ENV = {**os.environ, "HF_HOME": "/tmp/hf"}
CONFIGS = {
    "none": None,
    "eagle3": {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3},
    "dflash": {"method": "dflash", "model": "RedHatAI/Qwen3-8B-speculator.dflash", "num_speculative_tokens": 3},
}


def sh(cmd: str, check: bool = True, **env: str) -> int:
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, env={**ENV, **env})
    if check and r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {cmd}")
    return r.returncode


RUN.mkdir(parents=True)
(RUN / "accept.py").write_bytes(base64.b64decode(ACCEPT_B64))
sh(f"mkdir -p {RUN}/data/flores && cd {RUN}/data/flores && "
   "curl -sLO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar -xzf flores200_dataset.tar.gz "
   "&& rm flores200_dataset.tar.gz")
sh(f"pip install -q uv && uv venv {VENV} --python 3.12 -q && "
   f"uv pip install -q --python {VENV}/bin/python vllm==0.34.0 --torch-backend=auto")

status = {}
for name, spec in CONFIGS.items():
    log = RUN / f"server-{name}.log"
    flag = f"--speculative-config '{json.dumps(spec)}'" if spec else ""
    server = subprocess.Popen(
        f"{VENV}/bin/vllm serve Qwen/Qwen3-8B --port 8000 --served-model-name bench --tensor-parallel-size 2 "
        f"--dtype half --max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.92 "
        f"--no-enable-prefix-caching --generation-config vllm {flag} > {log} 2>&1",
        shell=True, env=ENV, start_new_session=True)
    ok = False
    for _ in range(180):
        time.sleep(10)
        if server.poll() is not None:
            break
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            ok = True
            break
        except Exception:
            pass
    print(f"\n===== {name}: server {'up' if ok else 'FAILED'} =====", flush=True)
    if ok:
        py = f"cd {RUN} && {VENV}/bin/python accept.py"
        rc = [sh(f"{py} warmup-{name} 8", check=False, CONC="16"),  # triggers the JIT compiles
              sh(f"{py} t4x2-{name}-c1 20", check=False, CONC="1"),
              sh(f"{py} t4x2-{name}-c16 100", check=False, CONC="16")]
        status[name] = "ok" if not any(rc) else f"accept.py exit codes {rc}"
    else:
        status[name] = "server failed"
        sh(f"grep -n -i -E 'error|traceback|out of memory' {log} | cut -c1-300 | tail -30", check=False)
    os.killpg(server.pid, signal.SIGTERM)
    time.sleep(30)  # let both cards release memory before the next server
    sh("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader", check=False)

sh(f"rm -rf {RUN}/data {RUN}/*warmup*")
print("RESULT:", json.dumps(status))
