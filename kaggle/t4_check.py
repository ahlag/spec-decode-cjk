"""Feasibility check on Kaggle GPU T4 x2: does vLLM 0.34 serve Qwen3-8B split over two
T4s with the EAGLE-3 head? Prints driver/CUDA versions, installs vLLM in a fresh venv,
starts the server, sends one Chinese request and prints the spec-decode counters."""

import json
import os
import subprocess
import sys
import time
import urllib.request

VENV = "/tmp/venv"
LOG = "/kaggle/working/server.log"
ENV = {**os.environ, "HF_HOME": "/tmp/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"}


def sh(cmd: str, check: bool = True) -> None:
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, env=ENV)
    if check and r.returncode:
        sys.exit(f"FAILED ({r.returncode}): {cmd}")


sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
sh("nvidia-smi | head -5; df -h /tmp /kaggle/working | cat; free -g | head -2")
sh("pip install -q uv")
sh(f"uv venv {VENV} --python 3.12 -q")
sh(f"uv pip install -q --python {VENV}/bin/python vllm==0.34.0 --torch-backend=auto")
sh(f"{VENV}/bin/python -c \"import torch, vllm; print('vllm', vllm.__version__, 'torch', torch.__version__, "
   "'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())\"")

spec = json.dumps({"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3})
server = subprocess.Popen(
    f"{VENV}/bin/vllm serve Qwen/Qwen3-8B --port 8000 --served-model-name bench --tensor-parallel-size 2 "
    f"--dtype half --max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.92 "
    f"--no-enable-prefix-caching --generation-config vllm --speculative-config '{spec}' > {LOG} 2>&1",
    shell=True, env=ENV)

ok = False
for i in range(180):  # up to 30 minutes: 18 GB of downloads plus load
    time.sleep(10)
    if server.poll() is not None:
        print("server exited early", server.returncode, flush=True)
        break
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
        ok = True
        print(f"server healthy after {10 * (i + 1)} s", flush=True)
        break
    except Exception:
        if i % 6 == 5:
            sh(f"tail -n 2 {LOG} | cut -c1-200", check=False)

if ok:
    body = {"model": "bench", "max_tokens": 96, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "请用三句话介绍一下东京。"}]}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    out = json.load(urllib.request.urlopen(req, timeout=600))
    print("reply:", out["choices"][0]["message"]["content"])
    print("usage:", out["usage"], "seconds:", round(time.time() - t, 1))
    metrics = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=30).read().decode()
    print("\n".join(l for l in metrics.splitlines() if l.startswith("vllm:spec_decode") and "_created" not in l))
    sh("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv")

print("\n===== server log (errors and tail) =====", flush=True)
sh(f"grep -n -i -E 'error|traceback|not support|unsupported|dtype|out of memory' {LOG} | cut -c1-300 | head -40", check=False)
sh(f"tail -n 40 {LOG} | cut -c1-300", check=False)
server.terminate()
print("RESULT:", "PASS" if ok else "FAIL")
