# spec-decode-cjk

How well do public speculative-decoding drafts for Qwen3-8B work on Chinese,
Japanese and Korean? Two measurements, both on FLORES-200 devtest.

## 1. Draft-vocabulary coverage (EAGLE-3 heads)

EAGLE-3 heads propose only tokens in a pruned draft vocabulary (`d2t`, 32k of
151,669 target tokens). `coverage.py` applies the method of
[vllm#71515](https://github.com/vllm-project/vllm/issues/71515): tokenize
reference text with the target tokenizer and report

- token coverage: share of target tokens that are in the draft vocabulary
- char-start coverage: same, over tokens that begin a non-ASCII character
- ceiling: tokens per verification step for an oracle drafter limited to the
  draft vocabulary, k draft tokens per step

It reads `d2t`/`t2d` from the remote checkpoint with HTTP range requests, so
it needs no GPU and no model download.

```bash
mkdir -p data/flores && cd data/flores
curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
tar -xzf flores200_dataset.tar.gz && cd ../..
uv run --python 3.12 --with tokenizers --with numpy coverage.py      # k=3
```

Results (k=3, 1,012 sentences per language; full table in `coverage-k3.txt`,
raw values in `results.json`):

| head | language | token coverage | char-start coverage | ceiling | full-vocab ceiling |
|---|---|---|---|---|---|
| RedHatAI/Qwen3-8B-speculator.eagle3 | en | 93.3% | 60.7% | 3.41 | 3.78 |
| | zh (Simplified) | 26.0% | 8.7% | 1.26 | 3.77 |
| | zh (Traditional) | 23.4% | 8.5% | 1.24 | 3.79 |
| | ja | 18.5% | 4.8% | 1.19 | 3.84 |
| | ko | 50.1% | 39.5% | 1.81 | 3.86 |
| | th | 5.7% | 0.0% | 1.05 | 3.90 |
| | ar | 14.5% | 6.5% | 1.14 | 3.85 |
| | he | 10.5% | 0.0% | 1.08 | 3.84 |
| | ru | 10.5% | 0.0% | 1.09 | 3.87 |
| SwitchXDDD/multilingual-eagle3-qwen3-8b | en | 98.0% | 82.1% | 3.66 | 3.78 |
| | zh (Simplified) | 27.4% | 8.7% | 1.28 | 3.77 |
| | zh (Traditional) | 25.7% | 9.7% | 1.27 | 3.79 |
| | ja | 29.2% | 15.6% | 1.35 | 3.84 |
| | ko | 30.5% | 15.4% | 1.37 | 3.86 |
| | th | 13.0% | 7.6% | 1.14 | 3.90 |
| | ar | 13.1% | 7.1% | 1.12 | 3.85 |
| | he | 10.6% | 0.0% | 1.08 | 3.84 |
| | ru | 43.0% | 36.2% | 1.65 | 3.87 |

Hindi and Tamil are included as controls; their token coverage (79.5%, 31.3%)
matches the numbers in vllm#71515.

## 2. Measured acceptance (full-vocabulary DFlash draft)

`accept.py` sends 100 chat requests per language to a running server (a
FLORES sentence plus "continue this text" written in that language, greedy,
thinking off, 128 output tokens) and diffs the server's `vllm:spec_decode_*`
counters. Mean acceptance length = 1 + accepted / drafts.

Setup: [vllm-metal](https://github.com/vllm-project/vllm-metal), target
`mlx-community/Qwen3-8B-4bit`, draft `RedHatAI/Qwen3-8B-speculator.dflash`,
3 draft tokens.

```bash
vllm serve mlx-community/Qwen3-8B-4bit --port 8011 --served-model-name bench \
  --max-model-len 4096 --max-num-seqs 4 --no-enable-prefix-caching \
  --generation-config vllm \
  --speculative-config '{"method":"dflash","model":"<path to draft>","num_speculative_tokens":3}'
BASE=http://127.0.0.1:8011 python3 accept.py dflash-redhat-k3 100
```

Results (`accept-dflash-redhat-k3.json`):

| output language | mean acceptance length | acceptance at position 1 / 2 / 3 |
|---|---|---|
| en | 2.15 | 63% / 34% / 19% |
| zh (Simplified) | 1.61 | 37% / 15% / 9% |
| ja | 1.48 | 35% / 10% / 3% |
| zh (Traditional) | 1.39 | 27% / 8% / 3% |
| ko | 1.32 | 25% / 6% / 2% |

## 3. Throughput and acceptance on CUDA, by language

vLLM 0.34.0, `Qwen/Qwen3-8B`, K=3, same prompts as section 2.
`kaggle/full_run.py` starts one server per configuration (no speculation,
`RedHatAI/Qwen3-8B-speculator.eagle3`, `RedHatAI/Qwen3-8B-speculator.dflash`)
and runs `accept.py` at 1 client (20 prompts per language) and 16 clients
(100 prompts per language). Speedup is output tokens per second relative to
the same server with speculation off. Acceptance is from the 16-client pass.

### One L4, BF16 (`accept-l4-*.json`)

| output language | EAGLE-3 accept | 1 client | 16 clients | DFlash accept | 1 client | 16 clients |
|---|---|---|---|---|---|---|
| en | 2.28 | 1.86x | 1.67x | 2.19 | 1.73x | 1.50x |
| zh (Simplified) | 1.17 | 0.96x | 0.92x | 1.59 | 1.20x | 1.14x |
| zh (Traditional) | 1.16 | 0.96x | 0.88x | 1.42 | 1.10x | 1.05x |
| ja | 1.11 | 0.90x | 0.84x | 1.52 | 1.15x | 1.07x |
| ko | 1.16 | 0.97x | 0.88x | 1.37 | 1.09x | 0.97x |

`accept-l4-dflash-zlab-c16.json` is `z-lab/Qwen3-8B-DFlash-b16` on 20 prompts
per language (en 2.03, zh-Hans 1.55, zh-Hant 1.36, ja 1.35, ko 1.19).

```bash
git clone https://github.com/ahlag/spec-decode-cjk && cd spec-decode-cjk
TP=1 DTYPE=bfloat16 TAG=l4 RUN_DIR=/content/run python kaggle/full_run.py
```

This ran in a Colab notebook; the `accept-l4-*.json` files were copied from
its printed output.

### 2x T4, FP16, tensor-parallel 2 (`accept-t4x2-*.json`)

| output language | EAGLE-3 accept | 1 client | 16 clients |
|---|---|---|---|
| en | 2.28 | 1.94x | 1.38x |
| zh (Simplified) | 1.17 | 1.23x | 0.78x |
| zh (Traditional) | 1.17 | 1.22x | 0.79x |
| ja | 1.11 | 1.14x | 0.72x |
| ko | 1.17 | 1.21x | 0.77x |

In this setup the DFlash draft accepted no draft tokens in any language,
English included (`accept-t4x2-dflash-*.json`), although the same checkpoint
works on one L4 in BF16. The cause (FP16 cast or tensor parallelism) is not
isolated, so those files show a broken setup, not DFlash acceptance.

```bash
KAGGLE_USER=<your username> sh kaggle/push.sh
```

## Limits

- Coverage uses reference text as a stand-in for model output, so the ceiling
  is an upper bound on acceptance, not a measurement of it.
- FLORES is news-style text; other workloads may differ.
- The acceptance run is one target, one draft, a 4-bit MLX target and 100
  prompts per language. It measures acceptance only, not throughput.
- Each CUDA table is a single run, with 20 prompts per language at 1 client.
