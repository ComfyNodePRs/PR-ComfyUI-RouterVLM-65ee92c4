# ComfyUI-RouterVLM

Single-pack ComfyUI LLM/VLM prompt architect with **AnonRouter**, **OpenRouter**, and **Custom OpenAI-compatible** API support, per-model upstream provider routing, optional 2-stage Vision → Writer pipelines, overlap-aware video keyframe sampling, disk caching, and live balance/spend tracking.

**Zero extra `pip` dependencies** (uses standard library + packages already bundled with ComfyUI).

## Installation

### ComfyUI Registry / Comfy CLI
```bash
comfy node install comfyui-routervlm
```

### Manual (`git clone`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IxMxAMAR/ComfyUI-RouterVLM.git
```
Restart ComfyUI after installing.

## API Key Environment Variables

Leave the `api_key` / `management_key` widgets blank and set environment variables instead (recommended):

| Provider | API Key Env Var | Management / Balance Key Env Var |
| :--- | :--- | :--- |
| AnonRouter | `ANONROUTER_API_KEY` | `ANONROUTER_MANAGEMENT_KEY` (optional `arm_...`) |
| OpenRouter | `OPENROUTER_API_KEY` | Uses `OPENROUTER_API_KEY` |
| Custom OpenAI-compatible | `CUSTOM_LLM_API_KEY` | Optional `custom_balance_url` widget |

## Nodes

### 1. **RouterVLM: Provider, Model & Route** (`RouterVLMConfig`)
- Supports **AnonRouter** (`https://api.anonrouter.ai/v1`), **OpenRouter** (`https://openrouter.ai/api/v1`), and **Custom (OpenAI-Compatible)**.
- Includes live searchable **Browse / Pick Model (Live)** and **Pick Upstream Provider Route** modals showing per-provider pricing (`$/1M`), privacy tiers (`anonymous` / `private` / `tee` / `e2ee`), quantization, and uptime.
- Routing modes: `auto`, `prefer_order`, `pin_only` (`allow_fallbacks: false`), `sort_price`, `sort_latency`, `sort_privacy`, `sort_throughput`, plus `minimum_privacy` and `reasoning_effort`.

### 2. **RouterVLM: Multimodal Prompt Architect** (`RouterVLMVideoPrompt`)
- Accepts `<Picture 1>`, `<Picture 2>`, `video_frames` (single batch or segmented list), `scene_cuts`, `transcript`, optional `system_prompt`, and optional `response_schema`.
- Scene-cut-aware keyframe sampling anchors frames immediately after detected cuts, then distributes remaining frames evenly across the clip.
- Automatically deduplicates `_uc_overlap_frames` and `_uc_padded_frames` on `UC_H3RefVideoSegments` lists (`ComfyUI-UtilsCollection`) so duration and timestamps match the true source video.
- Optional **2-stage pipeline**: connect a vision model to `vision_config` and a reasoning/writer model to `config`.
- Output modes: `auto_h3_hybrid` (6-section timestamped Ref2VA ready for `UC_MiniMaxH3TimelineWindowSplitter` / `UC_MiniMaxH3ContextPatcher`), `json_for_uc_compiler`, `raw_text`.
- Built-in disk prompt cache (`$0.00` on seed/sampler tweaks), single-attempt call (`max_retries=0`, no silent double-billing), and `max_cost_usd_guard`.

### 3. **RouterVLM: Balance & Spend Counter** (`RouterVLMBalanceCounter`)
- Live balance lookup:
  - **AnonRouter**: `GET https://control.anonrouter.ai/v1/balance` using `ANONROUTER_MANAGEMENT_KEY` (`arm_...`).
  - **OpenRouter**: `GET https://openrouter.ai/api/v1/credits` using `OPENROUTER_API_KEY`.
- Local persistent spend ledger (`data/spend_ledger.json`, gitignored) tracks session, daily, and all-time spend even without a management key.
- Optional `passthrough_prompt` input refreshes balance automatically after each generation call.

## License

MIT — see [LICENSE](LICENSE).
