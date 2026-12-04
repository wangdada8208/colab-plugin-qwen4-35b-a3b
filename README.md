# Qwen4-35B-A3B 256K on Colab L4

[Open in Colab](https://colab.research.google.com/github/wangdada8208/colab-plugin-qwen4-35b-a3b/blob/main/notebooks/Qwen4_35B_A3B_L4_Drive_Cache.ipynb)

This public repository contains two ways to run `unsloth/Qwen4-35B-A3B-GGUF` on a Google Colab L4 with a 256K context:

1. a four-cell notebook that builds a Google Drive cache on a free CPU runtime, compiles an `sm_89` CUDA build of upstream `ggml-org/llama.cpp` once, restores it in seconds, and starts Plan 2;
2. a Colab Playground v0.6.0 plugin (`plugin.toml` + lightweight `worker.sh`) for one-click deployment after the Drive cache exists.

## Plan 2 defaults

- Main model: `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (the quant's bundled `-00002` Engram table shard is intentionally not downloaded when `--ple` is used)
- Engram table: `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (optional `IQ4_NL` in the plugin)
- Vision projector: `mmproj-BF16.gguf`
- Context: `262144` tokens
- KV cache: `-ctk q8_0 -ctv q8_0 -fa on`; the micro-batch size is fixed at `-ub 256` to avoid a known prompt-shape-dependent CUDA/cuBLAS MoE crash in current upstream Qwen4 builds
- MoE offload/cache: `-cmoe --moe-cache-mib 13000 --moe-cache-cpu-share 0.0` (validated on a real Colab L4; 13500 MiB started but crashed during inference, while 13000 MiB passed health, chat and long-prefill checks)
- Engram offload: `--ple ... --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`
- MTP speculative decoding: `--spec-type draft-mtp`
- Official Qwen4 thinking sampling defaults: `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`

`llama.cpp` is built from `master` after Qwen4 support PR [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), with:

```bash
cmake -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
```


## Real L4 validation (2026-12-04)

Measured on a Google Colab L4 (`NVIDIA L4`, 23034 MiB VRAM, about 52 GiB host RAM) using llama.cpp commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523` built for `sm_89`:

- Google Drive cache restore: 44.13 GiB in 498.8 s (90.6 MiB/s), with SHA-256 verification.
- Final stable MoE cache: `--moe-cache-mib 13000`. `--moe-cache-mib 14000` failed startup on a 860.98 MiB CUDA allocation; `13500` became healthy but crashed during inference, so 13000 is the validated default.
- Health and API: `/health` 200 without a key; `/v1/models` 401 without or with a wrong key, 200 with the runtime Bearer key.
- 256K configuration: 22136 MiB / 23034 MiB VRAM after a long-prefill test; host process RSS about 25.1 GB and about 49 GiB host memory available.
- Speed: first Chinese + code answer generated 220 tokens at 25.54 tok/s with MTP acceptance 119/298 (39.9%); a warm 2749-token prompt processed at 261.55 tok/s; a 16528-token long prompt processed at 97.22 tok/s and answered a retrieval question correctly.
- Reasoning effort capability reported by the server: `low`, `high`, `xhigh`; `off`/`none` disables reasoning through llama.cpp's OpenAI-compatible handling.

The current upstream Qwen4/MoE CUDA path can crash for some prompt shapes with the default micro-batch size. This repository therefore uses `-ub 256`, matching the workaround documented in [ggml-org/llama.cpp#28377](https://github.com/ggml-org/llama.cpp/issues/28377).

## Notebook flow

Open the notebook above, then:

1. **Cell 1 — free CPU runtime:** mount Drive, check free space, download and SHA-256-verify about 44.3 GiB into `MyDrive/Qwen4-35B-A3B-Cache/`, and write `manifest.json`. This cell is designed for a zero-compute-unit CPU runtime.
2. **Cell 2 — short L4 runtime:** compile `llama-server` for `sm_89` once and cache `llama-server-l4-sm89.tar.zst` in Drive; later runs extract it in seconds.
3. **Cell 3 — L4 validation:** restore the cache to fast local SSD, launch Plan 2 with the 256K context, run health/model/chat checks, and print VRAM, RAM and tokens/s.
4. **Cell 4 — access:** show Colab's native port-forwarded web chat link and optionally start a temporary Cloudflare tunnel protected by the random Bearer API key generated at runtime.

Each cell is idempotent. Do not keep an L4 runtime running after validation; disconnect and delete it.

## Colab Playground plugin

In Colab Playground v0.6.0 choose **Plugins → Install a plugin**, paste:

```text
https://github.com/wangdada8208/colab-plugin-qwen4-35b-a3b
```

The manifest is `api = 1`, declares only `needs = ["hf_token"]`, requests `accelerator = "L4"`, `min_vram_mib = 22000`, and deliberately does **not** put `drive` in `needs`. If the selected runtime already has Google Drive mounted, the worker detects `/content/drive/MyDrive/Qwen4-35B-A3B-Cache` and restores it; otherwise it falls back to stable single-stream downloads and a first-time source build.

The endpoint exposes llama.cpp's web chat at `/` and an OpenAI-compatible API at `/v1` on the same port (default `8000`). The worker protects `/v1` with a random generated Bearer key unless the optional `api_key` input is supplied; `/health` remains public as required for orchestration.

## Privacy and security

- This repository must not contain email addresses, access tokens, Tailscale IP addresses, private machine paths or workspace identifiers.
- No token or private address is hard-coded. Hugging Face authentication is optional and supplied only through Colab Playground's `hf_token` capability.
- The notebook and plugin generate a random API key at runtime and pass it through a mode-0600 file instead of the process command line; the key is not stored in this repository.
- Cloudflare temporary tunnels are optional. Native Colab port forwarding is the default.

## License

MIT; see `LICENSE`. Model weights remain subject to the upstream Qwen/Unsloth licenses.
