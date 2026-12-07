# Qwen4-35B-A3B 256K on Colab L4 (PolyStrata & llama.cpp)

[Open in Colab](https://colab.research.google.com/github/wangdada8208/colab-plugin-qwen4-35b-a3b/blob/main/notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb)

This public repository contains two ways to run `unsloth/Qwen4-35B-A3B-GGUF` on a Google Colab L4 with dual-engine support — defaulting to **PolyStrata** (`v0.2.20-poly.10` CUDA 13 prebuilt, zero compile) + **BasinKV** + **embedded MTP** at **256K** context (`92.6 tok/s` short, `85.6–87.3 tok/s` at 64K–128K, 100% routed experts pinned in L4 VRAM):

1. a four-cell notebook (`notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb`) supporting `QWEN4_ENGINE=polystrata` (default, zero compile) and `QWEN4_ENGINE=llama-cpp`;
2. a Colab Playground plugin (`plugin.toml` + `worker.sh` + `scripts/run.sh`, `v0.6.1`) for one-click deployment with selectable `engine` (`polystrata` default / `llama-cpp`), `polystrata_drafter` (`mtp` default / `dflash2` / `none`), `context_size` (default `262144`), `model_source` (`hf-fast` default / `drive`), `verify_sha256`, `quant`, `enable_vision`, and `llama-cpp` tuning options.

## v0.6.1 defaults (PolyStrata + BasinKV + embedded MTP @ 256K)

- **Zero-compile CUDA 13 binary + `serve.server`:** downloads and SHA-256-verifies the official `strata-poly-linux-x64-cuda13-ba2ae79b8a871167.tar.gz` release (`91,051,204` bytes, cached to Google Drive when connected for instant reuse), extracts the tokenizer in ~3s with `tools/strata_tokenizer.py`, and launches `python3 -m serve.server` with `"model_name": "Qwen4-35B-A3B"`, `"basinkv": true`, `"engine_silence_s": 0`, and mode-0600 configuration (`strata-qwen4.json`, no secrets in process arguments).
- **100% expert VRAM residency at 256K (`UD-IQ4_XS`):** BasinKV (`quest + int8`, 2,048-token FP16 hot slab) shrinks 256K GPU KV cache to ~204 MiB, allowing all `10,496 / 10,496` routed experts (`UD-IQ4_XS` 2-shard, 32.0 GB total) to stay in L4 VRAM (`20,640 / 23,034 MiB`) with zero CPU MoE offload.
- **Why embedded `mtp` is the default over `dflash2`:** on L4, embedded `blk.40` MTP (`polystrata_drafter = "mtp"`) reaches **92.6 tok/s** short and **85.6–87.3 tok/s** at 64K–128K (66.9%–73.3% acceptance, 20.5s startup), outperforming DFlash2 (`63.3–66.3 tok/s` at 64K–256K) while skipping the extra 790 MB download and ~310 MiB VRAM. Both `dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`) and `none` (`--no-draft`) remain selectable.
- **Full OpenAI / Anthropic / Tool Calling compatibility:** exposes `/v1/models` (`id: "Qwen4-35B-A3B"`), `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/status`, and `/health` with `Authorization: Bearer` and `x-api-key` authentication (compatible with Magpie, Codex, and Claude Code).
- **Keepalive & heartbeat:** refreshes Colab's local Jupyter session activity every ~45s to prevent headless ~20m reclaim, while updating `$HEARTBEAT_FILE` strictly when `/v1/status` reports `activity.in_flight > 0` (or `slots_busy` in `llama-cpp` mode) so Playground idle/runtime limits stay intact.
- **Dec 7 MTP fingerprint sync:** model shard byte sizes are unchanged, but the first-shard SHA-256 pins now match Unsloth's official Dec 7 MTP update. In `llama-cpp` mode, enabling MTP explicitly passes `--spec-draft-n-max 3` (the current upstream default and within Unsloth's “2 or higher” guidance); PolyStrata already adaptively uses up to 3 embedded-MTP draft tokens under its default Qwen4 window.
  - Cache caveat: because both updated first shards have exactly the same byte sizes as the previous release, a pre-Dec-7 local/Drive cache is not distinguishable by the default size-only check. Enable `verify_sha256` once, delete/re-download the first shard, or repair it on a free CPU runtime with upstream `MTP/graft_mtp.py` (which downloads only the MTP byte range and SHA-256-checks before writing).

## Real L4 benchmark comparison: PolyStrata vs llama.cpp (2026-12-05)

Measured on the same Google Colab `NVIDIA L4` (`23,034 MiB` VRAM, CUDA `13.0`, ~52 GiB host RAM) with `UD-IQ4_XS` and cold no-cache prompts (`cache_n = 0`):

| Configuration | Startup | Short `low` (tok/s) | Short `off` (tok/s) | 16K prefill (tok/s) | 64K gen (tok/s) | 128K gen (tok/s) | 256K gen (tok/s) | Blind NIAH | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`llama.cpp` Route-B winner** (`-ncmoe 3 --moe-cache-mib 512`) | **6.0s** | 51.22 | 50.50 | 1,046.27 | ~35–37 (63K) | — | — | 16K / 46K PASS | 22,542 MiB |
| **PolyStrata Default (`--basinkv` + embedded MTP)** | 20.5s | **92.6** | **89.2** | **1,230.3 (64K)** | **87.3** | **85.6** | — | **64K / 128K PASS** | **20,640 MiB** |
| **PolyStrata (`--basinkv` + DFlash2)** | 46.1s | 91.2 | 87.0 | **1,934.0** | 66.1 | 66.3 | **63.3** | **16K–256K PASS** | 20,950 MiB |
| **PolyStrata (`--basinkv` + `--no-draft`)** | 14.0s | 73.8 | 72.9 | 1,242.5 (64K) | 72.4 | — | — | 64K PASS | 19,990 MiB |

Notes:
- **BasinKV prefill scaling:** because BasinKV builds exact quantized host KV blocks on full-attention layers during prefill, cold prefill throughput scales from `1,934.0 tok/s` (16K) -> `1,233.1 tok/s` (64K) -> `823.3 tok/s` (128K) -> `499.4 tok/s` (256K; ~500s for a cold 250K prompt). `"engine_silence_s": 0` keeps long cold prefills from tripping the watchdog.
- **Single-sequence FIFO under `--basinkv`:** `strata-poly --basinkv` runs with `--batch 0` and `serve.server` queues concurrent requests in FIFO order.
- **Legacy `llama-cpp` mode (`engine = "llama-cpp"`):** retains all v0.5.0 features — `<= 128K` 40/40 full-GPU residency, `256K` Route-B (`-ncmoe 3 + 512 MiB` text, `-ncmoe 5` vision), background Engram page-cache prewarm, and `-np` parallel slots.

## Colab Playground plugin

In Colab Playground choose **Plugins -> Install a plugin**, paste:

```text
https://github.com/wangdada8208/colab-plugin-qwen4-35b-a3b
```

The manifest is `api = 1`, declares `needs = ["hf_token", "drive"]`, requests `accelerator = "L4"`, and `min_vram_mib = 22000`.

### Fast start, Drive cache & Cloudflare tunnels

- **Default `model_source = "hf-fast"`:** prebuilt engine archives (`strata-poly-linux-x64-cuda13-ba2ae79b8a871167.tar.gz` or `llama-server-l4-sm89.tar.zst`), `cloudflared`, and persistent mode-0600 `.api_key` are reused from Google Drive in seconds, while model shards (`32.0 GB` for PolyStrata `UD-IQ4_XS` 2-shard, or `40 GB` for `llama-cpp`) download directly from Hugging Face via `aria2c` (`2 parallel files x 16 connections`). Falls back to Drive or `huggingface_hub` on failure, and never writes model payloads back to Drive in `hf-fast` mode.
- **`model_source = "drive"`:** copies model files from Google Drive (`MyDrive/Qwen4-35B-A3B-Cache/models/`) with 2 parallel workers, downloading only missing files and saving them back to Drive.
- **Bootstrap compatibility:** `worker.sh` accepts any `scripts/run.sh` version in the `0.6.*` compatibility line.
- **Optional Cloudflare Named Tunnel:** place `.cf_tunnel_token` (single-line token) and `.cf_tunnel_url` (single-line `https://...`) in the Drive cache folder to bind a permanent domain via `--protocol http2` and `--token-file`; falls back automatically to a `trycloudflare.com` quick tunnel if absent or unreachable.

## Notebook flow

1. **Cell 1 — free CPU runtime:** mount Drive, check free space, download and SHA-256-verify model shards (`UD-IQ4_XS` / `UD-Q4_K_XL` + shard 2 for `polystrata` or Engram for `llama-cpp`, optional `mmproj-BF16` and `DFlash2`) into `MyDrive/Qwen4-35B-A3B-Cache/`, and merge into `manifest.json`.
2. **Cell 2 — short L4 runtime:** for `polystrata` (default), extract/cache the official CUDA 13 `strata-poly` tarball (zero compile), clone `PolyStrata` `v0.2.20-poly.10`, and check Python runtime packages; for `llama-cpp`, restore or compile `llama-server` for `sm_89`.
3. **Cell 3 — L4 validation:** restore model files (`hf-fast` default or `drive`), extract the tokenizer (`polystrata`), start the server, verify `/health`, `/v1/status`, `/v1/models` (401/200 + `Qwen4-35B-A3B`), and run a live Chinese + Python warmup completion.
4. **Cell 4 — access:** expose Colab's native port-forwarded link and start a Cloudflare Named Tunnel (if `.cf_tunnel_token` and `.cf_tunnel_url` exist in Drive) or `trycloudflare` quick tunnel.

## Privacy and security

- This repository must not contain email addresses, access tokens, Tailscale IP addresses, private machine paths or workspace identifiers.
- No token, domain, or private address is hard-coded. Hugging Face authentication is optional and supplied only through Colab Playground's `hf_token` capability.
- API keys (`api_key`, `.api_key`) and optional Cloudflare named tunnel tokens (`.cf_tunnel_token`) are written atomically with mode `0600` (`strata-qwen4.json` / `api-key` / `cf-tunnel-token`) and never passed on command lines.

## License

MIT; see `LICENSE`. Model weights remain subject to the upstream Qwen/Unsloth/RadixArk licenses, and PolyStrata remains subject to its upstream license.
