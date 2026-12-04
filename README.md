# Qwen4-35B-A3B 256K on Colab L4

[Open in Colab](https://colab.research.google.com/github/wangdada8208/colab-plugin-qwen4-35b-a3b/blob/main/notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb)

This public repository contains two ways to run `unsloth/Qwen4-35B-A3B-GGUF` on a Google Colab L4 with a 256K context:

1. a four-cell notebook that builds a Google Drive cache on a free CPU runtime, compiles an `sm_89` CUDA build of upstream `ggml-org/llama.cpp` once, restores it in seconds, and starts the Route-B tuned L4 server;
2. a Colab Playground v0.6.0 plugin (`plugin.toml` + lightweight `worker.sh`) for one-click deployment with selectable `quant`, `enable_vision`, `enable_mtp`, `moe_mode`, `n_cpu_moe`, and `moe_cache_mib`.

## Route-B defaults (256K L4 peak performance)

- **Main model (default):** `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (19.11 GiB; switchable to `UD-Q4_K_XL` 23.02 GiB via `quant`; the bundled `-00002` Engram shard is skipped because `--ple` loads Engram separately)
- **Engram table:** `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (20.27 GiB; optional `IQ4_NL` in the plugin)
- **Vision projector:** `mmproj-BF16.gguf` (0.84 GiB; off by default for maximum text throughput, or enable via `enable_vision` at ~49.3 tok/s)
- **Context & KV cache:** `-c 262144 -ctk q8_0 -ctv q8_0 -fa on`; micro-batch size fixed at `-ub 256` to avoid [ggml-org/llama.cpp#28377](https://github.com/ggml-org/llama.cpp/issues/28377)
- **MoE residency (Route-B key insight):** `-ncmoe 3 --moe-cache-mib 512 --moe-cache-cpu-share 0.0` keeps 37 of 40 MoE layers statically in L4 VRAM with zero PCIe cache-miss traffic and adds a 512 MiB hot GPU cache for the 3 CPU-resident layers (when `enable_vision` is on, auto mode uses `-ncmoe 5`; when `quant = "UD-Q4_K_XL"`, auto mode uses `-cmoe --moe-cache-mib 13000` (MTP remains controlled by `enable_mtp`))
- **Engram offload:** `--ple ... --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`
- **Official Qwen4 thinking sampling defaults:** `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`

`llama.cpp` is built from `master` after Qwen4 support PR [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), with:

```bash
cmake -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
```

## Real L4 benchmark comparison (2026-12-04)

Measured on a Google Colab L4 (`NVIDIA L4`, 23,034 MiB VRAM, ~52 GiB host RAM) at `-c 262144 -ctk q8_0 -ctv q8_0 -fa on -ub 256` using `llama.cpp` commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (`sm_89`):

| Profile | Config summary | Startup | Short `low` (tok/s) | Short `off` (tok/s) | 2K+ prefill (tok/s) | 16K+ prefill (tok/s) | 16K+ needle | VRAM used | Host RAM used / avail |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| **Baseline (Plan 2)** | `UD-Q4_K_XL`, `-cmoe --moe-cache-mib 13000`, MTP, Vision | 9.0s | 25.54 | 26.43 | 261.55 | 97.22 | PASS | 22,136 MiB | ~25.1 GB RSS / ~49 GiB |
| **Route B1 (all GPU)** | `UD-IQ4_XS`, no `-cmoe` / no `-ncmoe` | OOM (66.1s) | — | — | — | — | — | failed +812 MiB | — |
| **Route B1 (`-ncmoe 4`)** | `UD-IQ4_XS`, `-ncmoe 4`, `mmap` | 6.0s | 40.41 | 41.82 | 769.08 | 580.22 | PASS | 21,592 MiB | 3.7 GiB / 49.3 GiB |
| **Route B1 (`-ncmoe 3`)** | `UD-IQ4_XS`, `-ncmoe 3`, `mmap` | 6.0s | 46.45 | 47.71 | 929.76 | 805.30 | PASS | 22,006 MiB | 3.6 GiB / 49.3 GiB |
| **Route B1 (`-ncmoe 2`)** | `UD-IQ4_XS`, `-ncmoe 2`, `mmap` | 6.0s | 48.06 | 48.90 | 1112.57 | 993.58 | PASS | 22,424 MiB | 3.7 GiB / 49.3 GiB |
| **Winner (Default)** | `UD-IQ4_XS`, `-ncmoe 3 --moe-cache-mib 512`, `mmap` | **6.0s** | **51.22** | **50.50** | **1152.67** | **1046.27** | **PASS (incl. 46K blind)** | **22,542 MiB** | **3.7 GiB / 49.3 GiB** |
| **Route B Vision** | `UD-IQ4_XS`, `-ncmoe 5 --mmproj mmproj-BF16` | **8.0s** | **49.28** | 48.62 | 734.61 | 596.32 | **PASS (blind)** | **22,288 MiB** | **3.7 GiB / 49.3 GiB** |
| **Route B2 (`mmap` + MTP)** | `UD-IQ4_XS`, `-cmoe --moe-cache-mib 14000`, MTP (40–46% acc.) | 4.0s | 31.73 | 41.19 | 495.44 | 353.53 | PASS | 21,688 MiB | 4.0 GiB / 49.0 GiB |
| **Route B2 (`none` + MTP)** | `UD-IQ4_XS`, `-cmoe 14000`, `-lm none`, MTP | 22.5s | 32.42 | 36.97 | 690.03 | 485.23 | FAIL (hallucinated) | 21,722 MiB | 21.2 GiB / 31.7 GiB |
| **Route B2 (cpu-share 0.25)** | `UD-IQ4_XS`, `-cmoe 14000`, `--moe-cache-cpu-share 0.25`, MTP | 4.0s | 31.20 | 38.39 | 477.03 | 344.59 | PASS | 21,696 MiB | 4.0 GiB / 49.0 GiB |
| **Route B2 (MTP + Vision)** | `UD-IQ4_XS`, `-cmoe --moe-cache-mib 13500`, MTP, Vision | 6.0s | 28.99 | 43.02 | 484.27 | 347.46 | PASS | 22,302 MiB | 4.0 GiB / 49.0 GiB |

Notes:
- **Why `-ncmoe 3 --moe-cache-mib 512` beats `-cmoe` + MTP on L4:** pinning 37/40 layers statically in VRAM eliminates dynamic MoE cache-miss PCIe transfers across all 40 layers (**2.0x** generation and **10.8x** 16K prefill vs baseline). MTP consumes ~1 GiB of VRAM (forcing `-ncmoe 6` or `-cmoe`), which lowers net throughput on L4.
- **Blind retrieval checks on the default winner:** passed both a blind 16,555-token needle (`901.60 tok/s` prefill) and a blind 46,003-token needle (`951.20 tok/s` prefill) with `22,520 / 23,034 MiB` VRAM.
- **Auth:** `/health` returns 200 without a key; `/v1/models` returns 401 without or with a wrong key, and 200 with the runtime Bearer key.

## Notebook flow

Open the notebook above, then:

1. **Cell 1 — free CPU runtime:** mount Drive, check free space, download and SHA-256-verify the selected `QUANT` (`UD-IQ4_XS` default or `UD-Q4_K_XL`), `engram-Q8_0`, and `mmproj-BF16` into `MyDrive/Qwen4-35B-A3B-Cache/`, and merge into `manifest.json`. Designed for a zero-compute-unit CPU runtime.
2. **Cell 2 — short L4 runtime:** compile `llama-server` for `sm_89` once and cache `llama-server-l4-sm89.tar.zst` in Drive; later runs extract it in seconds.
3. **Cell 3 — L4 validation:** restore the cache to fast local SSD, launch Qwen4 with the 256K context and Route-B optimal profile, run health/model/chat checks, and print VRAM, RAM and tokens/s.
4. **Cell 4 — access:** show Colab's native port-forwarded web chat link and optionally start a temporary Cloudflare tunnel protected by the Bearer API key; with Drive connected, the first run saves one fixed key in the cache folder and later runs reuse it.

Each cell is idempotent. Do not keep an L4 runtime running after validation; disconnect and delete it.

## Colab Playground plugin

In Colab Playground v0.6.0 choose **Plugins → Install a plugin**, paste:

```text
https://github.com/wangdada8208/colab-plugin-qwen4-35b-a3b
```

The manifest is `api = 1`, declares `needs = ["hf_token", "drive"]`, requests `accelerator = "L4"`, and `min_vram_mib = 22000`. Turn on **Connect Google Drive** in the run form to restore `/content/drive/MyDrive/Qwen4-35B-A3B-Cache` in ~1–2 minutes. v0.4.0 also reuses a Drive-cached `cloudflared`, tops up partial model caches instead of redownloading complete files, installs the compiler toolchain only when a source build is really needed, and keeps one reusable Bearer key in the cache folder's mode-0600 `.api_key`. If Drive is left off, the worker falls back to stable single-stream downloads, an ephemeral key, and a first-time source build.

## Privacy and security

- This repository must not contain email addresses, access tokens, Tailscale IP addresses, private machine paths or workspace identifiers.
- No token or private address is hard-coded. Hugging Face authentication is optional and supplied only through Colab Playground's `hf_token` capability.
- The notebook and plugin pass the API key through a mode-0600 file instead of the server command line. When Drive is connected, one fixed key is stored at `.api_key` inside the cache folder; without Drive they generate an ephemeral runtime key. No key is stored in this repository.
- Cloudflare temporary tunnels are optional. Native Colab port forwarding is the default.

## License

MIT; see `LICENSE`. Model weights remain subject to the upstream Qwen/Unsloth licenses.
