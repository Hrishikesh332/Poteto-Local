# The Lemonade server

The models run on the AMD laptop (Ryzen AI 9 HX PRO 370, XDNA2 NPU, 30 GB RAM, Ubuntu, kernel 7.0). Lemonade runs there as a snap, bound to localhost only. A small bridge service on the laptop listens on the Tailscale interface and forwards to Lemonade, so any team machine can use the models over the tailnet.

## Connect

| | |
|---|---|
| Base URL | `http://100.101.141.69:13305/api/v1` |
| MCP endpoint | `http://100.101.141.69:13305/mcp` |
| Auth | `Authorization: Bearer <key>` |
| Key source | env var `POTETO_LEMONADE_KEY`, shared in the team chat |

Use `http`, not `https`. Tailscale encrypts the traffic end to end. Do not use `localhost`: the models are not on your machine. The key is required. No key or a wrong key returns 401. VERIFIED 2026-08-01: no key 401, wrong key 401, correct key 200.

The bridge is `~/.local/bin/lemonade-tailnet-bridge.py` on the laptop, managed with `systemctl --user status lemonade-bridge`. It restarts on failure and starts at boot.

## Models installed

VERIFIED 2026-08-01 from `/api/v1/models`:

| Model | Recipe | Lane |
|---|---|---|
| Gemma-4-26B-A4B-it-GGUF | llamacpp | planner, vision. DOES NOT LOAD, see below |
| Whisper-Large-v3-Turbo | whispercpp | speech to text, realtime transcription |
| kokoro-v1 | kokoro | speech output |
| Embedding-Gemma-300m-Q4_K_M | llamacpp | embeddings |
| Qwen3-Embedding-0.6B-GGUF | llamacpp | embeddings |
| Laya-GGUF | llamacpp | classification, system one |

## The memory wall, VERIFIED

`Gemma-4-26B-A4B-it-GGUF` fails with `model_load_error: llama-server failed to start`. The embedding model loads through the same recipe, so the server is healthy. The cause is size: the iGPU can address 16.1 GB of system memory (GTT), the model file is 16.9 GB, and Whisper already holds Vulkan memory. The 26B cannot fit on this box.

Planner candidates that fit, in the catalog:

| Model | Size | Labels |
|---|---|---|
| Gemma-4-E2B-it-GGUF | 4.09 GB | chat, tool-calling, vision |
| Qwen3.5-4B-GGUF | 3.58 GB | chat, vision, tool-calling, hot |
| K2-Horizon-7B-GGUF | 5.59 GB | chat, reasoning, tool-calling |

Policy from the hackathon doc: test candidates on the real hardware with a fixed computer-use eval, freeze the winner in config.
