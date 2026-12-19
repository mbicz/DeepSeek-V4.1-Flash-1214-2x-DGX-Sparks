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

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0110`) and **GLP steering (`0210`)**.

> **This is a fork** of [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) at `fc5cc7f` (v1.4.6). It adds weightless GLP refusal-direction steering and a hardened vision sidecar, and drops the unattended agent loops. See [GLP steering (this fork)](#glp-steering-this-fork). All performance numbers below are Mia's, unless marked otherwise.

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 109 CUDA/Zig patches (`zig/patches-upstream/0001`–`0110`) + `0210` GLP project mode, TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision` on rank 0).
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `2.62 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving `~5.2–6.3 GiB` free RAM per Spark after load (including GPU vision sidecar).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (`spark5` + `spark6`, dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, strictly 100% unbiased sampling):

### Decode — SparkDash Prose (`temp 1.0`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **63.7** | **63.7** | `265 ms` |
| **×2** | **95.6** | **49.6** | `662 ms` |
| **×3** | **112.8** | **39.4** | `579 ms` |
| **×4** | **130.5** | **34.7** | `558 ms` |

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
| **Prose `T=1.0` (`top_k=20`, C=1..4)** | **63.7 / 95.6 / 112.8 / 130.5 tok/s** | `63.7 / 49.6 / 39.4 / 34.7 tok/s` per stream (thinking on) |
| **Code `T=1.0 / T=0.7` (`top_p=0.95`, C=1)** | **86–93 tok/s** | up to **99.0 tok/s** peak |
| **OpenAI `prediction` Copy-Drafting (`T=0`, C=1)** | **196.4 tok/s** | **2.07×** speedup vs `95.0 tok/s` off (0 diffs; `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`) |
| **`tools/bench.py` Decode C=1 / Multi C=4 (`T=0`)** | **55.9 / 119.3 tok/s** | **124.7 tok/s** peak C=4 |
| **Structured `T=0` (C=1)** | **131.6 tok/s** | exact greedy SHA parity |
| **Needle-in-a-Haystack (8K / 32K / 128K)** | **3/3 PASS** | `2,621–2,745 tok/s` prefill |

---

## GLP steering (this fork)

Patch `0210` (numbered `0075` on Mia's v1214, `0094` on v1.4.2 and `0206` on v1.4.3; 0210 is 100 past Mia's highest patch at the time, 0110) adds `--glp FILE --glp-alpha A` to `dsv41-serve`. It applies a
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

Measured before the rebase onto v1.4.2: image built from Mia's `0001`–`0074` at `f740dc9d` plus GLP as `0075` (engine tree fingerprint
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
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
# Download the EXL3 mul1 checkpoint (198 GiB) to MODEL_DIR on the head; prepare.sh does not fetch it, only syncs it to the worker
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
./scripts/prepare.sh   # builds Docker image (0001-0110, 0210), syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test

# Or serve the DERISKED EXL3 variant (reuses the same packed Engram shards):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED=1 ./scripts/prepare.sh && DERISKED=1 ./start.sh
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./start.sh vision                                  # replace only the vision sidecar at the current endpoint
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
python3 tools/vision_order.py                       # optional, requires vision and eight images per request
```

The optional order check sends 22 requests one at a time to the running server. It compares six single-color
controls with two sets of eight rotated galleries, including repeated colors. Use `--url`, `--model` and
`--api-key-file` as needed. No external images or downloads are involved. Each line is JSON. The summary
counts exact mappings by group and how often every slot names the first card's color. Exit status 0 means
all checks passed, 1 means at least one answer failed, and 2 signals a request error. An incorrect order
does not identify which part of the vision path caused it.

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**; independent of `POOL_TOKENS` — lowering `CONTEXT` alone does not free KV pool RAM) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`); lower this explicitly (e.g. `1048576` or `786432`) to reclaim KV memory |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `PREFILL_OLDEST_PCT` | unset (`0`) | Optional minimum share (`0`–`100`) of an eligible prefill round kept for the oldest admitted prompt (try `25` if long prompts starve behind repeated short ones; larger values can delay short prompts; see [#238](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/238)) |
| `SESSIONS`, `SESSION_SLOTS` | `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `256 MiB` RAM + `64 GiB` NVMe `/sessions`) |
| `SESSION_RESIDENT_GIB` | unset | Optional limit in GiB on idle session state kept in the KV pool (unset = unlimited, `0` = none idle; overrides `--prompt-cache-gib`; lower values leave more pool headroom and may increase restores) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES` | `1`, `0`, `50` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames; set `VISION_ON_WORKER=1` to run on the worker over CX7 and balance head/worker RAM; on tight hosts with large multi-image batches, lowering `VISION_MAX_IMAGES=32` bounds peak rank-0 embedding memory) |
| `VISION_WARMUP` | `0` | `1` encodes one synthetic 640×480 image before listening so the engine's startup memory check sees first-use RSS (allow extra time in `VISION_WAIT`) |
| `VISION_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to the vision sidecar only to reduce retained host memory (`0` disables) |
| `VISION_EMBED_CACHE_MIB` | `0` | Opt-in bounded CPU LRU embedding cache in `vision_encoder.py` (`0`–`4096` MiB of BF16 payloads; `0` disables; cleared on idle unload; retained across requests in sidecar process memory) |
| `VISION_IDLE_UNLOAD_S` | `0` | Opt-in idle timeout in seconds (`0`–`999999`) before `vision_encoder.py` unloads vision weights (`0` keeps weights resident; forwarded as `--idle-unload-s`) |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `LOOKUP_MAX_ROWS` | unset (`16`) | Optional per-stream lookup/copy window including current token (`2`–`16`, maps to `TF_DSV41_MAX_ROWS`; smaller windows can trade copy throughput for batch stability) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `PREFILL_ROWS` | unset | Optional prompt segment size for asset generation and both ranks. Use multiples of 16 from 32 to 2048, or 4096 with `PF_4K=1`. Changing this can change which Triton kernels are needed. Leave preparation on automatic and use `./start.sh restart` to rebuild missing kernels. |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `THINKING_BUDGET_LOW`, `THINKING_BUDGET_MEDIUM` | `0`, `0` | Opt-in per-effort reasoning token caps (`--thinking-budget-low` / `--thinking-budget-medium`) when a request omits `thinking_budget` (`0` disables) |
| `LOOP_GUARD` | `0` | `1` adds the engine's `--loop-guard`: closes an open think block that repeats itself verbatim (off: replies unchanged) |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5` / `2.0` / `2.0` / `2.0` | Memory admission floors, serve-dip reserve (`4.0 GiB` plus `POST_BOOT_GIB` required after startup), and `memguard` watchdog |
| `GRAPH_FLOOR_GIB`, `PF_WS_FLOOR_GIB` | `3.5` / `3.0` | Minimum available memory for new CUDA graph captures (`max(3.5, FLOOR_HARD_GIB+0.0625, PF_WS_FLOOR_GIB+0.125)`) and projected remaining memory for optional 4K/TBO workspace allocations (`max(3.0, FLOOR_HARD_GIB)`); other serving allocations can still reduce available memory below these thresholds |
| `GRAPHS_MAX`, `PROGRAMS_MAX`, `DRAFT_GRAPHS_MAX` | `24` / `64` / unset (`64`) | Per-cache limits on CUDA row/decode graph keys (`24` keys = up to `48` split graphs; `0` disables), host program arenas (`64`; `0` unlimited), and optional DSpark draft graphs (`0` disables) |
| `POST_BOOT_GIB` | unset (`0`) | Optional reserve (`TF_DSV41_POST_BOOT_GIB`) for post-boot memory growth (CUDA graphs, host programs, Engram cache, held sessions); checked in the post-boot admission check (`idle - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB`) |
| `SPARK_ATTIC`, `SPARK_ATTIC_MIB` | `auto`, `auto` | Optional [spark-attic](https://github.com/bertholomus/spark-attic) GB10 display carveout (`auto` borrows unused display memory per rank whenever `atticd` is ready; `1` requires it on both ranks; `0` disables it) |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

### Single-Stream (`C=1`) Low-Latency Profile

If your pair primarily serves a single interactive chat or coding agent stream (`C=1`), see [`scripts/local.sh.c1-example`](scripts/local.sh.c1-example) for an opt-in low-latency preset (keeps the stock `EXPERT_TOPP=0.85` setting; note that backbone expert top-p pruning is lossy, not unpruned bit-exact):

- Uses `PARALLEL=2` (avoid `PARALLEL=1`, which disables `slot_drafts` / `MARKOV_FP8`), `LOOKUP_MIN=3`, `DSPARK_NARROW=0`, `DSPARK_FORCE_W=5`, `MHC_PROJ_MIN_ROWS=2`, `ROCE_BLOCKS=8`, `L2PF_O_NO_IX=1`, `COEF_LATE=1`, `LIN2_CLUSTER=1`, `DENSE_PDL=1`, and `SESSION_RAM_MIB=512` (`+256 MiB` host RAM over stock default).
- Pins `ROCE_CPU=18` to a GB10 Cortex-X925 P-core (verify your host's core map with `lscpu -e=CPU,MODELNAME,MAXMHZ`).
- Enables 4K prefill (`PF_4K=1`, `PF_WS_SHARE=1`, `GM_GU2=1`, `PREFILL_PIECES=0`) on the `1.5M` KV pool — run `./scripts/prepare.sh` once after enabling `PF_4K=1` to compile the 4K Triton AOT cubins (omit `PREFILL_PIECES=0`/`PF_4K` for multi-user `C>=2` interactivity).
- Author-reported results on 2× DGX Spark (`v1.4.2` + `#236` FP8 scratch fix, driver `595.112.07`, `1.5M` pool, `VISION=1`, passing author's math/code/parallel-tool/`103K` 3-needle gate): `3,010–3,182 tok/s` `50.5K` cold prefill, `3,039 tok/s` `103K` cold prefill, `71.6 tok/s` greedy prose (`T=0`), `82.4 tok/s` sampled prose (`T=1`), `120.5 tok/s` fresh code, `189.6 tok/s` history edit, and `216.8 tok/s` OpenAI `prediction` copy-edit.

## Anthropic Messages API

`POST /v1/messages` accepts Anthropic Messages requests (streamed or not) alongside the OpenAI chat route. Send the key in `x-api-key` or `Authorization: Bearer`.

`thinking` and `output_config.effort` map to the engine's reasoning controls:

- `thinking.type: "disabled"` turns thinking off. If `thinking` is omitted on the Anthropic route, it is treated as `disabled`.
- `thinking.type: "enabled"` turns thinking on. `budget_tokens` is optional: when given it must be a positive integer strictly less than `max_tokens`, otherwise the request is refused with `thinking.budget_tokens must be positive and less than max_tokens`; when omitted or `null` the server default applies, as on the OpenAI route.
- `thinking.type: "adaptive"` turns thinking on without a fixed budget (`budget_tokens` is ignored). Use it when the client lowers `max_tokens` as the prompt grows, as Claude Code and ZCode do: with `enabled`, a fixed `budget_tokens` becomes invalid once the client shrinks `max_tokens` to that value or below.
- `output_config.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) sets `reasoning_effort`; it applies with thinking enabled.

Example:

```json
{
  "model": "DeepSeek-V4.1-Flash-1214",
  "max_tokens": 16384,
  "thinking": { "type": "adaptive" },
  "output_config": { "effort": "high" },
  "messages": [{ "role": "user", "content": "Hello" }]
}
```

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **Repeated sentence markers in replies** ([#173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173), [#210](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/210)) — on an isolated server, run `python3 -I tools/concurrent_check.py --streams 4 --reps 2` (or with `--distinct`, `--stream`, `--tool --thinking --tokens 512`). Validates tool calls locally without executing them.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **Server exits after ~20–40 minutes of traffic (even with lower `CONTEXT`)** — check `~/.cache/dsv41-tensorfold/logs/memguard.log` on **both** Sparks (a common signature is exit `137` on one rank followed by fail-fast exit `70` on its peer, though neither code uniquely identifies `memguard`) and `journalctl -k -n 40`. Lowering `CONTEXT` alone does not shrink `POOL_TOKENS` (`1572864` = `2.62 GiB/rank`). On tight hosts (no `spark-attic` or desktop services running), lower `POOL_TOKENS` (e.g. `1048576` or `786432`), move vision to the worker (`VISION_ON_WORKER=1`) or cap `VISION_MAX_IMAGES=32`, and keep the runtime defaults (`GRAPH_FLOOR_GIB=3.5`, `GRAPHS_MAX=24`, `PROGRAMS_MAX=64`, `VISION_MALLOC_TUNING=1`). If `memguard.log` is clean and a node hard-reboots under sustained prefill at `2,200 MHz`, inspect SoC/GPU temperatures and cooling; users have reported `1,700–1,800 MHz` (`nvidia-smi -lgc 0,1800`) as a useful thermal mitigation. These script/sidecar defaults require only `./start.sh restart` (no Docker image rebuild).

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
zig/patches-upstream/        patches 0001-0110 + 0210 (GLP) applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0). Full contributor list in [`CREDITS.md`](CREDITS.md).
