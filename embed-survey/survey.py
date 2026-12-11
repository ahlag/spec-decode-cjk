"""Compare each RedHatAI speculator's embed_tokens with its verifier's, reading 48 rows by HTTP range."""
import json, struct, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

fs, api = HfFileSystem(), HfApi()
DT = {"BF16": (2, None), "F16": (2, np.float16), "F32": (4, np.float32)}


def header(repo, f):
    with fs.open(f"{repo}/{f}", "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return json.loads(h.read(n)), 8 + n


def weight_files(repo):
    files = [s.rfilename for s in api.model_info(repo, files_metadata=False).siblings]
    idx = [f for f in files if f.endswith(".safetensors.index.json")]
    if idx:
        wm = json.load(open(hf_hub_download(repo, idx[0])))["weight_map"]
        return wm
    return {k: f for f in files if f.endswith(".safetensors") for k in header(repo, f)[0] if k != "__metadata__"}


def rows(repo, f, key, ids):
    hdr, base = header(repo, f)
    t = hdr[key]
    size, npdt = DT[t["dtype"]]
    V, H = t["shape"]
    out = []
    with fs.open(f"{repo}/{f}", "rb") as h:
        for r in ids:
            h.seek(base + t["data_offsets"][0] + r * H * size)
            b = h.read(16 * H * size)
            a = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32) if npdt is None else np.frombuffer(b, npdt).astype(np.float32)
            out.append(a.reshape(16, H))
    return np.concatenate(out), (V, H), t["dtype"]


def pick(wm, prefer):
    ks = [k for k in wm if k.endswith("embed_tokens.weight")] or [k for k in wm if k.endswith(("embed.weight", "embeddings.weight", "wte.weight", "tok_embeddings.weight"))]
    for p in prefer:
        for k in ks:
            if p(k):
                return k
    return ks[0] if ks else None


def check(repo):
    try:
        cfg = json.load(open(hf_hub_download(repo, "config.json")))
        ver = (cfg.get("speculators_config") or {}).get("verifier", {}).get("name_or_path") or cfg.get("verifier_name_or_path")
        dwm = weight_files(repo)
        dk = pick(dwm, [lambda k: True])
        if dk is None or "embed" not in dk:
            return f"{repo}\tno embed_tokens in drafter (shares by construction)\tver={ver}"
        vwm = weight_files(ver)
        vk = pick(vwm, [lambda k: "language_model" in k, lambda k: k == "model.embed_tokens.weight", lambda k: "mtp" not in k])
        _, (V, H), _ = rows(repo, dwm[dk], dk, [0])
        ids = [1000, V // 2, V - 3000]
        d, dshape, ddt = rows(repo, dwm[dk], dk, ids)
        v, vshape, vdt = rows(ver, vwm[vk], vk, ids)
        if dshape != vshape:
            return f"{repo}\tSHAPE drafter {dshape} vs verifier {vshape}\tver={ver}"
        eq = np.array_equal(d.view(np.uint32), v.view(np.uint32))
        nz = np.linalg.norm(v, axis=1) > 0
        ratio = np.linalg.norm(d, axis=1)[nz] / np.linalg.norm(v, axis=1)[nz]
        cos = (d * v).sum(1)[nz] / np.linalg.norm(d, axis=1)[nz] / np.linalg.norm(v, axis=1)[nz]
        return (f"{repo}\t{'BIT-EQUAL' if eq else 'DIFFERS'}\tnorm ratio {ratio.min():.4f}-{ratio.max():.4f}"
                f"\tcos min {cos.min():.4f}\t{ddt} {dshape} ~{dshape[0]*dshape[1]*2/2**30:.2f} GiB\tver={ver}")
    except Exception as e:
        return f"{repo}\tERROR {type(e).__name__}: {str(e)[:150]}"


repos = sys.argv[1:] or [m.id for m in api.list_models(author="RedHatAI", search="speculator")]
with ThreadPoolExecutor(6) as ex:
    for line in ex.map(check, repos):
        print(line, flush=True)
