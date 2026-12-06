#!/bin/sh
# MODE=full (default) or MODE=diag. Build the one-file Kaggle kernel (full_run.py + embedded accept.py) and push it. Private, GPU T4 x2.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
python3 - "$here" "$out" "${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}" "${MODE:-full}" <<'EOF'
import base64, json, pathlib, sys
here, out = map(pathlib.Path, sys.argv[1:3])
b64 = base64.b64encode((here.parent / "accept.py").read_bytes()).decode()
(out / "full_run.py").write_text((here / "full_run.py").read_text("utf-8").replace("@ACCEPT@", b64).replace("@MODE@", sys.argv[4]), "utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": sys.argv[3] + "/spec-decode-cjk-t4-" + sys.argv[4], "title": "spec-decode-cjk-t4-" + sys.argv[4], "code_file": "full_run.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True}))
EOF
kaggle kernels push -p "$out" -t 10800 --accelerator NvidiaTeslaT4
