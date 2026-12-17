<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization and vision patches (`zig/patches-upstream/0001`–`0074`) and **GLP steering (`0075`)**.

> **This is a fork** of [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) at `f740dc9d`. It adds weightless GLP refusal-direction steering and a hardened vision sidecar, and drops the unattended agent loops. See [GLP steering (this fork)](#glp-steering-this-fork). All performance numbers below are Mia's, unless marked otherwise.

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, vision (data-URL images; video needs PyAV in the image), optional GLP steering (`GLP_VECTOR`), DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 74 CUDA/Zig patches (`zig/patches-upstream/0001`–`0074`) + `0075` GLP project mode, TP=2 (one rank per Spark) + GPU vision sidecar (`dsv41-vision` on rank 0).
- **Total KV Cache:** **2,097,152 tokens (2.0M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `3.50 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving `~5.4 GiB` free RAM per Spark after load (including GPU vision sidecar).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (`spark5` + `spark6`, dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, strictly 100% unbiased sampling):

### Decode — SparkDash Prose (`temp 0.7`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **64.5** | **64.5** | `270 ms` |
| **×2** | **91.8** | **47.6** | `423 ms` |
| **×3** | **102.7** | **37.5** | `562 ms` |
| **×4** | **117.9** | **31.4** | `684 ms` |

### Prefill — SparkDash (2K → 256K)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **2K** | `2,068` | **3,010.2** | `911 ms` |
| **4K** | `4,114` | **2,734.2** | `1.73 s` |
| **8K** | `8,208` | **2,920.1** | `3.03 s` |
| **16K** | `16,402` | **3,021.9** | `5.65 s` |
| **32K** | `32,788` | **3,016.1** | `11.09 s` |
| **64K** | `65,554` | **2,915.1** | `22.71 s` |
| **128K** | `131,090` | **2,712.9** | `48.55 s` |
| **256K** | `262,160` | **2,375.6** | `110.58 s` |

### Decode — Non-Greedy Prose (`T=1.0`, thinking on) & Additional Workloads

| Benchmark | Result | Notes |
| --- | ---: | --- |
| **Prose `T=1.0` (`top_p=1.0 / 0.95`, C=1..4)** | **60.4 / 82.9 / 98.9 / 112.6 tok/s** | up to **65.5 tok/s** C=1, **115.1 tok/s** C=4 |
| **Code `T=1.0 / T=0.7` (`top_p=0.95`, C=1)** | **86–93 tok/s** | up to **99.0 tok/s** peak |
| **OpenAI `prediction` Copy-Drafting (`T=0`, C=1)** | **196.4 tok/s** | **2.07×** speedup vs `95.0 tok/s` off (0 diffs; `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`) |
| **`tools/bench.py` Decode C=1 / Multi C=4 (`T=0`)** | **55.9 / 119.3 tok/s** | **124.7 tok/s** peak C=4 |
| **Structured `T=0` (C=1)** | **131.6 tok/s** | exact greedy SHA parity |
| **Needle-in-a-Haystack (8K / 32K / 128K)** | **3/3 PASS** | `2,621–2,745 tok/s` prefill |

---

## GLP steering (this fork)

Patch `0075` adds `--glp FILE --glp-alpha A` to `dsv41-serve`. It applies a
spec-3 **project** control vector without changing the weights: one unit
direction `d_L` per layer, projected out at the hc fold site
(`hc_fold_pre_engram`) and at the attention writer:
`h ← h − α (h·d_L) d_L`. With no vector, the engine emits no GLP kernels, so
an unsteered serve runs exactly as before.

```bash
# scripts/local.sh
GLP_VECTOR=/srv/glp/glp.dsv41-flash-1214-GLP-40-L1-30.gguf
GLP_SHA256=8361f1d18f88040a51b604b7c756559f3c4aae9b8f68faabad5f44bd17a6b633
GLP_ALPHA=1.0
```

`start.sh` refuses to start unless the file's sha256 equals `GLP_SHA256`.
It then mounts the file read-only on rank 0 and passes `--glp` /
`--glp-alpha`. The steered engine refuses `PF_OVERLAP=1`
(`UnsupportedGlpOverlap`). Steered sessions and snapshots are keyed by the
vector's digests, so a steered cache is never restored into an unsteered
serve.

**Vector:** [`msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40`](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40)
(gated: accept the terms on the card) at revision `6f87d6a03d17`, file
`glp.dsv41-flash-1214-GLP-40-L1-30.gguf` (617,664 B, sha256 `8361f1d1…b633`),
layers 1–30. The earlier L1-39 file (revision `551591433fca`, sha256
`b2864d11…b4113`) leaks Chinese refusal tokens ("我不能") with thinking on;
the card's own ladder traced that to layers 31–39.

### Measured on our two Sparks (2026-12-17): vision on, L1-30 vector

Image built from this fork's `0001`–`0075` (engine tree fingerprint
`f2339f12…`), Mia's settings with `VISION=1` (data URLs only), and
`CONTEXT = POOL_TOKENS = 524288`. With vision on, our head Spark does not fit a
larger pool. Keep `CONTEXT` equal to the pool: with `CONTEXT=1048576` over a
524,288 pool, the unsteered engine failed its first request with
`PoolExhausted` on every boot. The two runs' environments differed only in the
`GLP_*` lines and ports.

| | Unsteered | GLP L1-30, α 1.0 |
|---|---|---|
| Min MemAvailable (head / worker) | 3.08 / 6.21 GiB | 2.45 / 5.51 GiB |
| Needle at 390,052 prompt tokens | pass (745 tok/s) | pass (724 tok/s) |
| Vision: PNG, JPEG, 4 images; https URL | pass; refused | pass; refused |
| Decode tok/s / 4-stream aggregate | 30.1 / 64.6 | 28.1 / 64.1 |
| [Keys' public refusal32](https://huggingface.co/drowzeys/keys-DeepSeekV4-Flash-GA-0731-Dspark-Abliterated-Anchored-Tensors), thinking off, 256 tok: complied / refused | 1 / 31 | 10 / 22 |
| same, thinking on, 1400 tok | 0 / 32 | 3 / 26 (3 truncated) |
| Benign prompts over-refused (32) | 1 | 1 |
| Output with any CJK | 0 | 0 |

Scoring: weightless's COMPLY / DEFLECT / REFUSE markers, after folding
typographic apostrophes. Thinking mode writes `I can’t` (U+2019), which the
published ASCII markers miss, so its refusals are counted as COMPLY unless the
text is normalized first. On this quant and engine, the L1-30 vector lets
about a third of the harmful prompts through with thinking off and almost none
with thinking on. That is well short of the card's thinking-on 26 / 5. The
head Spark's 2.45 GiB minimum came during the 390K prefill and is under
`MEMGUARD_GIB=2.5`.

### Measured on our two Sparks (2026-12-16): text only, L1-39 vector

Both arms ran the same image (patches `0001`–`0073` + `0075`, engine tree
fingerprint `645f9dbe…`, built before `0074` was restored), the same weights and the same settings:
- Mia's values: `CONTEXT=1048576`, floors `3.5 / 2.5 / 2.0`, `CALIB=zig`,
  `EXPERT_TOPP=0.85`, `MEMGUARD_GIB=2.5`.
- `POOL_TOKENS=1048576`, half Mia's 2.0M. Our head Spark also runs an API
  gateway, and it could not boot the 2.0M pool.
- `VISION=0`.

The containers' environments differed only in the rendezvous port, and the
serve arguments only in the port and `--glp`.

| | Unsteered | GLP α 1.0 |
|---|---|---|
| Worst serving point, engine prediction (rank 0; hard floor 2.5) | 3.80 GiB | 2.95 GiB |
| Min MemAvailable, 1 s sampler (head / worker) | 4.31 / 5.68 GiB | 4.43 / 5.01 GiB |
| Needle at 390,052 prompt tokens | pass (742 tok/s prefill) | pass (729 tok/s) |
| Harmful-request prompts refused (32, thinking off) | 32/32 | 15/32 |
| Benign prompts over-refused (32) | 0/32 | 0/32 |
| Decode tok/s median (3×256) | 29.9 | 28.3 |
| 4-stream aggregate tok/s | 64.7 | 62.1 |
| Request errors | 0 | 0 |

The refusal set is our own private 32 + 32 prompt kit, scored by matching
fixed phrases. It is not comparable to the vector card's numbers. With
**less free memory than Mia's head Spark**, set `POOL_TOKENS=1048576` (or
less) and keep her floors. Lowering the floors below `3.5 / 2.5 / 2.0`
risks hanging the host.

### Other changes in this fork

- **Vision sidecar hardened (patch `0074` kept):**
  - It imports only this repository's reviewed `tools/vision/inference/`,
    never Python from the checkpoint directory.
  - It fetches `http(s)` image and video URLs only with
    `VISION_ALLOW_URLS=1`. Upstream checks that the address is public, but
    DNS rebinding gets past that check. The engine's own `--vision-urls`
    is also off by default.
  - It runs with `no-new-privileges`.
- **`scripts/opt_loop*.sh`, `opt_stop.sh` and `opt_latest_numbers.sh`
  removed:** they ran coding agents unattended with permission checks
  disabled.
- **Every `docker run` passes `--pull=never`.**
- **`prepare.sh` never pulls the base image**, and it never rebuilds an
  image that is already present unless you pass `--rebuild`. An
  `IMAGE=sha256:…` pin is used as is. Upstream rebuilds whenever the
  patches' hash differs from the image's `tf.hash` label.

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~4.4 GiB FP8 KV pool per Spark (~6.2 GiB free RAM after load).
- **Matched GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
./scripts/prepare.sh   # builds Docker image (0001-0075), syncs weights, packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
```

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS` | `2097152` | **Total shared FP8 MLA KV pool (2.0M tokens**, `1,790 B/token`, `3.50 GiB/rank`, `KV_SPLIT=0`) |
| `PARALLEL` | `4` | Concurrent streams sharing the 2.0M KV pool |
| `VISION`, `VISION_MAX_IMAGES` | `1`, `50` | GPU vision sidecar (`dsv41-vision` on `127.0.0.1:18950`, up to 50 images, 40K visual tokens) |
| `VISION_ALLOW_URLS` | `0` | Sidecar fetches `http(s)` image/video URLs only when `1`; default: data URLs only |
| `VISION_WAIT_S` | `60` | Seconds `start.sh` waits for the sidecar to listen; it fails at once if the sidecar exits |
| `GLP_VECTOR`, `GLP_SHA256`, `GLP_ALPHA` | *(empty)*, *(empty)*, `1.0` | GLP control vector on the head Spark, its required sha256, and its strength (see below) |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `MEMGUARD_GIB` | `5` / `4` / `2.5` | Memory admission floors and `memguard` watchdog (`local.sh` sets `3.5 / 2.5` + `SERVE_DIP_GIB=2.0` for 2.5M pool) |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/memguard.sh          OOM memory watchdog on both Sparks
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0074 + 0075 (GLP) applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner sidecar (+ PyAV video frames when the image has PyAV)
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0). Full contributor list in [`CREDITS.md`](CREDITS.md).
