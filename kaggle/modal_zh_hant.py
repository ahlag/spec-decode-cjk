"""Modal (one L4): run zh_hant_run.py with the training data of the published zh-Hant head, at another LR.

Skips prompts/regen by fetching data/{prompts,regen}.jsonl from the HF repo, so the training data is
identical to the 1e-4 arms. Benches none / head B / swap / the new arm, plus the published 1e-4 head
(EXTRA_ARMS), all on the same GPU. Logs, results and the new checkpoint go to the Volume `zh-hant-runs`.

    modal run --detach kaggle/modal_zh_hant.py --lr 3e-4
    modal volume get zh-hant-runs lr3e-4 ./zh-hant/modal-lr3e-4
"""

import os
import subprocess
from pathlib import Path

import modal

HF_REPO = "lik93/Qwen3-8B-eagle3-multilingual-zh-hant"
LOCAL = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl")
    .uv_pip_install("uv", "huggingface_hub")
    .run_commands("mkdir -p /content", "command -v pip || ln -s \"$(command -v pip3)\" /usr/local/bin/pip", "pip --version")
    .add_local_dir(LOCAL, "/content/spec-decode-cjk", ignore=[".git", "data", "**/__pycache__", "zh-hant/modal-*"])
)
app = modal.App("zh-hant-finetune", image=image)
vol = modal.Volume.from_name("zh-hant-runs", create_if_missing=True)


@app.function(gpu="L4", cpu=8, memory=32768, ephemeral_disk=200 * 1024, timeout=6 * 3600, volumes={"/vol": vol})
def run(lr: str) -> str:
    from huggingface_hub import hf_hub_download, snapshot_download

    root, out = Path("/content/zh"), Path(f"/vol/lr{lr}")
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("prompts.jsonl", "regen.jsonl"):
        (root / f).write_bytes(Path(hf_hub_download(HF_REPO, f"data/{f}")).read_bytes())
    lr4 = snapshot_download(HF_REPO, local_dir="/content/hf/ft-lr1e-4",
                            allow_patterns=["config.json", "model.safetensors"])

    repo = Path("/content/spec-decode-cjk")
    log = out / "run.log"
    with log.open("w") as fh:
        p = subprocess.Popen(["python3", "-u", "kaggle/zh_hant_run.py"], cwd=repo, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "LR": lr, "EXTRA_ARMS": f"ft-lr1e-4={lr4}"})
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        rc = p.wait()

    # keep everything needed for the write-up, even on failure
    subprocess.run(f"cp {repo}/accept-zhhant-*.json {root}/*.log {out}/ 2>/dev/null; "
                   f"ckpt=$(ls -d {root}/ckpt-{lr} 2>/dev/null) && cp -r $ckpt {out}/ckpt; true", shell=True)
    vol.commit()
    summary = log.read_text().split("SUMMARY", 1)[-1] if rc == 0 else f"FAILED rc={rc}, see /vol/lr{lr}/run.log"
    print(summary)
    return summary


@app.local_entrypoint()
def main(lr: str = "3e-4"):
    print(run.remote(lr))
