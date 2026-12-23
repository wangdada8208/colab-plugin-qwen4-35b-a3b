# Qwen4-35B-A3B 256K on Colab L4 (PolyStrata v0.2.20-poly.16 & llama.cpp)

[Open in Colab](https://colab.research.google.com/github/wangdada8208/colab-plugin-qwen4-35b-a3b/blob/main/notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb)

This public repository runs **Qwen4-35B-A3B** on a Google Colab L4 with dual-engine support and selectable model variants:

- **Default variant (`swift-heretic`):** [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) — built on [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (~48.2% mean / ~54.2% median fewer thinking tokens on Terminal-Bench 2.1 while improving coding and C-Eval) with **0/40 routed experts** and **0/30 Dec 7 MTP** tensors modified.
- **Default engine (`polystrata`):** [`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata) **`v0.2.20-poly.16`** (official zero-compile Linux CUDA 13 prebuilt, `152,430,133` bytes) + **BasinKV** + **embedded Dec 7 MTP** at **256K** context, keeping API model ID locked to `Qwen4-35B-A3B`.
- **Shared shard-2 deduplication:** all four variants share the exact same byte-identical `10.73 GiB` `IQ4_NL` PLE table (`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) and `mmproj-BF16.gguf` (`db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`), linked locally via hardlink (or relative symlink fallback) so switching variants avoids re-downloading `10.73 GiB`.

1. Four-cell notebook: `notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb`
2. Colab Playground plugin (`v0.7.0`): `plugin.toml` + `worker.sh` + `scripts/run.sh`

## What's new in v0.7.0

- **Default `model_variant = "swift-heretic"`** with selectable `["swift-heretic", "heretic-v3", "sc117", "official"]`.
- **PolyStrata upgraded `v0.2.20-poly.10` → `v0.2.20-poly.16`:**
  - Archive: `strata-poly-linux-x64-cuda13-5b8b827ef8390f97.tar.gz` (`152,430,133` bytes, SHA-256 `bbf278341a361c2d1399981ae3252365093c50b4821887df05f1066b27eb4404`, `sm_75/80/86/89/120`, CUDA `13.0`).
  - Brings upstream 80K+ multi-turn stability fixes (`#444`), QSA 8-head prefill kernel (`#470`), read-only GDN/PLE verification (`RO15`), `O(1)` `ContextSuffixAutomaton`, XGrammar tool grammar, exact-prefix multi-turn reasoning restoration, `burst_window` fix (`#719`), and critical load/Turing guards (`#816`, `#818`; Ada `sm_89` retains the full new path).
  - Never passes `--ple-direct` (avoids `#685` disk-read stall) and never combines `--kv` with `--basinkv` (required by `strata-poly`).
- **Low-VRAM GSQ-RCO options:** `GSQ-RCO-IQ3_XXS` (`14.47 GiB` shard 1) and `GSQ-RCO-IQ3_S` (`15.47 GiB` shard 1) added for `swift-heretic` and `heretic-v3`. Unsupported `(model_variant, quant)` pairs fail fast with a clear message before downloading.
- **Opt-in `polystrata_fast_draft_head` (`default = false`):** when enabled with `engine=polystrata` and `polystrata_drafter != "none"`, appends `--draft-vocab-file terminal/data/draft_vocab.bin` (`425,196` bytes, 106K EN+CJK, SHA-256 `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`) and `--draft-head-q4`. Left off by default pending L4 A/B verification of Chinese acceptance rate.
- **100% backward compatible API / Magpie / Drive layout:** model alias stays `Qwen4-35B-A3B`, `/v1/status` `activity.in_flight` heartbeat, Bearer & `x-api-key` auth, `.api_key` persistence, optional Cloudflare Named Tunnel, and legacy `engine=llama-cpp` (`--spec-type draft-mtp --spec-draft-n-max 3`, `-ub 256`, existing `engram-Q8_0` Drive cache) all preserved.

> **Verification note:** `v0.7.0` was validated with full static checks, upstream binary/archive SHA-256 inspection, Hugging Face HTTP 200 / LFS SHA-256 verification of every shard, and isolated shell dry-run tests. No Colab GPU runtime was started during the `v0.7.0` release update; run a short L4 check before turning on experimental `polystrata_fast_draft_head` by default.

## Supported `model_variant × quant` matrix (verified HTTP 200 + LFS SHA-256)

| `model_variant` | Hugging Face Repository | `UD-IQ4_XS` (shard 1) | `GSQ-RCO-IQ3_XXS` (shard 1) | `GSQ-RCO-IQ3_S` (shard 1) | `UD-Q4_K_XL` (shard 1) |
|---|---|---:|---:|---:|---:|
| **`swift-heretic` *(default)*** | `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF` | `19.11 GiB` (`542f942e…`) | `14.47 GiB` (`7b318ace…`) | `15.47 GiB` (`99bca265…`) | `23.02 GiB` (`0b027aaa…`) |
| `heretic-v3` | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` | `19.11 GiB` (`40c7bdd2…`) | `14.47 GiB` (`f2fdd94c…`) | `15.47 GiB` (`4cceb1c7…`) | `23.02 GiB` (`527d0266…`) |
| `sc117` | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` | `19.11 GiB` (`7cfc30e5…`) | — | — | `23.02 GiB` (`a61b6957…`) |
| `official` | `unsloth/Qwen4-35B-A3B-GGUF` | `19.11 GiB` (`9ac1d6d2…`) | — | — | `23.02 GiB` (`df7f699d…`) |

Shared across all variants (single copy stored, hardlinked or relative-symlinked beside shard 1 for `strata-poly`):
- **Shard-2 (`IQ4_NL` PLE table):** `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` — `11,520,258,240` bytes (`10.73 GiB`), SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
- **Vision projector:** `mmproj-BF16.gguf` — `902,822,144` bytes (`0.84 GiB`), SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`.

## Historical L4 baseline (2026-12-05, `official` `UD-IQ4_XS`, `poly.10`)

Measured on Google Colab `NVIDIA L4` (`23,034 MiB` VRAM, CUDA `13.0`, ~52 GiB RAM, cold `cache_n = 0`):

| Configuration | Startup | Short `low` | Short `off` | 16K prefill | 64K gen | 128K gen | Blind NIAH | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `llama.cpp` Route-B (`-ncmoe 3 --moe-cache-mib 512`) | **6.0s** | 51.22 tok/s | 50.50 tok/s | 1,046.27 tok/s | ~35–37 (63K) | — | 16K / 46K PASS | 22,542 MiB |
| **PolyStrata `poly.10` (`--basinkv` + embedded MTP)** | 20.5s | **92.6 tok/s** | **89.2 tok/s** | 1,230.3 (64K) | **87.3 tok/s** | **85.6 tok/s** | **64K / 128K PASS** | **20,640 MiB** |
| PolyStrata `poly.10` (`--basinkv` + DFlash2) | 46.1s | 91.2 tok/s | 87.0 tok/s | **1,934.0 tok/s** | 66.1 tok/s | 66.3 tok/s | **16K–256K PASS** | 20,950 MiB |

## Colab Playground plugin

In Colab Playground choose **Plugins -> Install a plugin**, paste:

```text
https://github.com/wangdada8208/colab-plugin-qwen4-35b-a3b
```

Manifest: `api = 1`, `needs = ["hf_token", "drive"]`, `accelerator = "L4"`, `min_vram_mib = 22000`.
`worker.sh` accepts any `scripts/run.sh` in the `0.7.*` compatibility line.

## Notebook flow

1. **Cell 1 — free CPU runtime:** mount Drive, verify space, download and SHA-256-verify the selected variant's shard 1 + shared `10.73 GiB` shard 2 (or Engram for `llama-cpp`), optional `mmproj-BF16` / `DFlash2`, and merge into `manifest.json`.
2. **Cell 2 — short L4 runtime:** extract/cache official `PolyStrata v0.2.20-poly.16` CUDA 13 tarball (`145 MB`, zero compile) and clone `PolyStrata v0.2.20-poly.16`; or restore/compile `llama-server` for `sm_89`.
3. **Cell 3 — L4 validation:** restore model files (`hf-fast` default or `drive`), create the shared shard-2 link beside shard 1, extract tokenizer, launch server (alias `Qwen4-35B-A3B`), verify `/health`, `/v1/status`, `/v1/models` (`401`/`200`), and run a Chinese + Python warmup.
4. **Cell 4 — access:** expose Colab's port-forwarded link and start a Cloudflare Named Tunnel (when `.cf_tunnel_token` + `.cf_tunnel_url` exist in Drive) or `trycloudflare` quick tunnel.

## Privacy, safety, and license

- Public repository: zero emails, access tokens, Tailscale IPs, private domains, tunnel IDs, or private paths.
- Uncensored variants (`swift-heretic`, `heretic-v3`, `sc117`) substantially reduce safety refusals; review outputs carefully and do not deploy publicly without independent moderation and access control.
- Repository code is MIT-licensed (see `LICENSE`). Model weights and `PolyStrata` remain subject to their upstream licenses (Qwen / Unsloth / UkisAI / OS-Software / SC117 / RadixArk / PolyStrata).
