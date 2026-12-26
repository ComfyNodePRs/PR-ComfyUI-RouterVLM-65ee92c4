"""ComfyUI-RouterVLM node definitions: Config, Multimodal Prompt Architect, and Balance/Spend Counter."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from . import router_core as core

# Default seed options so ComfyUI validation accepts dynamically fetched model/provider values too
DEFAULT_MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "deepseek/deepseek-v4.1-flash-1214-uncensored",
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4.1-flash-uncensored",
    "google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "qwen/qwen3-vl-32b-instruct",
    "anthropic/claude-sonnet-4.5",
    "x-ai/grok-4",
    "z-ai/glm-5.3-flash",
    "meta-llama/llama-3.3-70b",
]

DEFAULT_UPSTREAM_PROVIDERS = ["auto"]


class _AnyString(str):
    """Marker subclass unused at runtime; ComfyUI validates combos against live options via VALIDATE_INPUTS."""


class RouterVLMConfig:
    """Configures AnonRouter / OpenRouter / Custom API provider, model, per-model upstream provider route, privacy, and reasoning."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "provider": (list(core.PROVIDER_DEFAULTS.keys()), {"default": "AnonRouter"}),
                "model": ("STRING", {"default": "deepseek/deepseek-v4.1-flash-1214", "tooltip": "Canonical model ID (e.g. deepseek/deepseek-v4.1-flash-1214). Use the 'Refresh / Pick Model' button in the UI to browse live models with pricing."}),
                "upstream_provider": ("STRING", {"default": "auto", "tooltip": "Upstream provider serving this model (e.g. auto, refuseless, sail, relace, venice on AnonRouter; or primalabs/mxfp4, fireworks/spot/flex on OpenRouter). Use 'Pick Provider Route' button to list live routes + prices for the selected model."}),
                "provider_routing_mode": (
                    ["auto", "prefer_order", "pin_only", "sort_price", "sort_latency", "sort_privacy", "sort_throughput"],
                    {"default": "auto", "tooltip": "auto = provider default (prefers upstream_provider if set); prefer_order = try upstream_provider first then fallback; pin_only = lock strictly to upstream_provider with allow_fallbacks=false; sort_* = explicit router ranking."},
                ),
                "minimum_privacy": (
                    ["any", "anonymous", "private", "tee", "e2ee"],
                    {"default": "any", "tooltip": "AnonRouter only: enforce lowest allowed route privacy tier."},
                ),
                "reasoning_effort": (
                    ["default", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
                    {"default": "low", "tooltip": "Passed as reasoning_effort when supported. Keep at 'low' or 'none' for prompt formatting so thinking tokens don't crowd out max_completion_tokens."},
                ),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_completion_tokens": ("INT", {"default": 12288, "min": 64, "max": 32768, "step": 64}),
                "timeout_seconds": ("INT", {"default": 180, "min": 15, "max": 600, "step": 5}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "tooltip": "Optional API key override. Leave blank (recommended for shared workflows) to read ANONROUTER_API_KEY / OPENROUTER_API_KEY / CUSTOM_LLM_API_KEY from environment."}),
                "management_key": ("STRING", {"default": "", "tooltip": "Optional AnonRouter management key (arm_...) for live GET /v1/balance. Leave blank to read ANONROUTER_MANAGEMENT_KEY from environment."}),
                "custom_base_url": ("STRING", {"default": "", "tooltip": "Used only when provider = Custom (OpenAI-Compatible), e.g. https://api.deepseek.com/v1 or http://127.0.0.1:1234/v1."}),
                "model_override": ("STRING", {"default": "", "tooltip": "Optional hard override for model ID (takes priority over model)."}),
                "provider_override": ("STRING", {"default": "", "tooltip": "Optional hard override for upstream provider slug (takes priority over upstream_provider)."}),
            },
        }

    RETURN_TYPES = ("ROUTER_VLM_CONFIG", "STRING")
    RETURN_NAMES = ("config", "model_summary")
    FUNCTION = "build"
    CATEGORY = "RouterVLM"
    DESCRIPTION = "Select AnonRouter, OpenRouter, or any Custom OpenAI-compatible provider, plus a specific model and per-model upstream provider route."

    def build(
        self,
        provider: str,
        model: str,
        upstream_provider: str,
        provider_routing_mode: str,
        minimum_privacy: str,
        reasoning_effort: str,
        temperature: float,
        max_completion_tokens: int,
        timeout_seconds: int,
        api_key: str = "",
        management_key: str = "",
        custom_base_url: str = "",
        model_override: str = "",
        provider_override: str = "",
    ):
        cfg = {
            "provider": provider,
            "model": model.strip(),
            "upstream_provider": upstream_provider.strip(),
            "provider_routing_mode": provider_routing_mode,
            "minimum_privacy": minimum_privacy,
            "reasoning_effort": reasoning_effort,
            "temperature": float(temperature),
            "max_completion_tokens": int(max_completion_tokens),
            "timeout_seconds": int(timeout_seconds),
            "api_key": api_key.strip(),
            "management_key": management_key.strip(),
            "custom_base_url": custom_base_url.strip(),
            "model_override": model_override.strip(),
            "provider_override": provider_override.strip(),
        }
        eff_model = cfg["model_override"] or cfg["model"]
        eff_up = core.normalize_slug(cfg["provider_override"] or cfg["upstream_provider"]) or "auto"
        rk, mk = core.resolve_keys(cfg)
        inp_m, out_m, _, priv = core.lookup_model_pricing(provider, eff_model, eff_up, api_key=rk)
        rate_str = f"${inp_m:.3f}/${out_m:.3f} per 1M" if (inp_m > 0 or out_m > 0) else "rate unknown"
        priv_str = f" [{priv}]" if priv else ""
        key_state = "key:ok" if (rk or provider == "Custom (OpenAI-Compatible)") else "key:MISSING"
        mgmt_state = " | bal:live" if mk else " | bal:ledger-only"
        summary = (
            f"{provider} | {eff_model} -> {eff_up} ({provider_routing_mode}){priv_str} | "
            f"{rate_str} | reason={reasoning_effort} | {key_state}{mgmt_state}"
        )
        return (cfg, summary)


class RouterVLMVideoPrompt:
    """Unified Text + Image + Video Keyframe Prompt Architect replacing local LLM/VLM prompting."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("ROUTER_VLM_CONFIG",),
                "user_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Replace the original performer with the character from Picture 1 across every cut, preserving camera work, lighting, props, and timing.",
                    },
                ),
                "output_mode": (
                    ["auto_h3_hybrid", "json_for_uc_compiler", "raw_text"],
                    {
                        "default": "auto_h3_hybrid",
                        "tooltip": "auto_h3_hybrid = 6-section timestamped Ref2VA prompt ready for TimelineWindowSplitter/ContextPatcher; json_for_uc_compiler = clean JSON for UC_MiniMaxH3JSONToPrompt; raw_text = general LLM/VLM output.",
                    },
                ),
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 900.0, "step": 0.1, "tooltip": "0.0 = auto-detect from attached video_frames at fps."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "max_video_frames": ("INT", {"default": 12, "min": 1, "max": 256, "step": 1, "tooltip": "Evenly sampled keyframes (+ scene-cut anchors) sent to the VLM. Higher values cover long clips more tightly; watch payload size & token cost above ~60 frames."}),
                "max_image_px": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64}),
                "image_detail": (["low", "auto", "high"], {"default": "auto"}),
                "enable_cache": ("BOOLEAN", {"default": True, "tooltip": "Cache prompt output by hash so tweaking seeds/samplers costs $0.00."}),
                "force_regenerate": ("BOOLEAN", {"default": False, "tooltip": "Ignore cache for this run."}),
                "max_cost_usd_guard": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 50.0, "step": 0.05, "tooltip": "Safety guard: abort before calling API if estimated worst-case cost exceeds this (0 = disabled)."}),
            },
            "optional": {
                "vision_config": ("ROUTER_VLM_CONFIG", {"tooltip": "Optional 2-stage pipeline: wire a vision-capable model here to inspect Picture 1/2 + video_frames first, then pass structured visual notes to `config` (e.g. text-only DeepSeek V4.1 Flash 1214) to write the final timestamped prompt!"}),
                "system_prompt": ("STRING", {"forceInput": True, "tooltip": "Optional system instruction override (e.g. UC_MiniMaxH3VLMResponseSchemaPresets.system_instruction)."}),
                "response_schema": ("*", {"tooltip": "Optional Gemini/JSON response schema from UC_MiniMaxH3VLMResponseSchemaPresets."}),
                "reference_image_1": ("IMAGE", {"tooltip": "Replacement character sheet (<Picture 1>)."}),
                "reference_image_2": ("IMAGE", {"tooltip": "Optional extra reference angle or style image (<Picture 2>)."}),
                "video_frames": ("IMAGE", {"tooltip": "Optional source video batch (e.g. ImageScaleToTotalPixelsX.image or UC_H3RefVideoSegments.frames_list)."}),
                "scene_cuts": ("STRING", {"forceInput": True, "tooltip": "Optional JSON timestamps from UC_H3RefVideoSegments.scene_cuts."}),
                "transcript": ("STRING", {"forceInput": True, "tooltip": "Optional speech transcript from UC_H3RefVideoSegments.transcribed_audio_list."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("prompt", "raw_response", "thinking", "usage_report", "last_cost_usd")
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (False, False, False, False, False)
    FUNCTION = "generate"
    CATEGORY = "RouterVLM"
    DESCRIPTION = "Calls AnonRouter / OpenRouter / Custom API ONCE for the whole video (even when fed segment lists from UC_H3RefVideoSegments), caches results, logs exact spend, and outputs H3-ready prompts."

    @classmethod
    def _first(cls, val: Any, default: Any = None) -> Any:
        if isinstance(val, list):
            return val[0] if val else default
        return default if val is None else val

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if cls._first(kwargs.get("force_regenerate"), False):
            return time.time()
        return "cached"

    def _build_cache_key(self, payload_parts: dict[str, Any]) -> str:
        raw = json.dumps(payload_parts, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _frame_digest(self, img: Any) -> str:
        if img is None:
            return "none"
        if isinstance(img, (list, tuple)):
            total = core.count_video_frames(img)
            head = self._frame_digest(img[0]) if img else "empty"
            tail = self._frame_digest(img[-1]) if len(img) > 1 else ""
            return f"list:{len(img)}:{total}:{head}:{tail}"
        if hasattr(img, "detach"):
            t = img.detach().cpu()
            return f"{tuple(t.shape)}:{float(t.mean()):.5f}:{float(t.std()):.5f}"
        return str(type(img))

    def _estimate_duration(self, duration_seconds: float, video_frames: Any, fps: float) -> float:
        if duration_seconds and duration_seconds > 0.0:
            return float(duration_seconds)
        if video_frames is None:
            return 0.0
        total = core.count_video_frames(video_frames)
        if total <= 0:
            return 0.0
        return round(total / max(fps, 1e-3), 2)

    def _format_usage(self, res: dict[str, Any], label: str, cache_hit: bool = False) -> str:
        ledger = core.load_ledger()
        sess = core.get_session_stats()
        tag = "CACHE HIT ($0.00)" if cache_hit else f"${res['cost_usd']:.6f} ({res['cost_source']})"
        priv = f" [{res['privacy_level']}]" if res.get("privacy_level") else ""
        return (
            f"[{label}] {res['model']} via {res['serving_provider']}{priv}\n"
            f"Call: {tag} | in={res['prompt_tokens']} cached={res['cached_tokens']} out={res['completion_tokens']}\n"
            f"Session: ${sess['session_spend_usd']:.5f} ({sess['session_calls']} calls) | "
            f"All-time: ${ledger['total_spend_usd']:.5f} ({ledger['total_calls']} calls)"
        )

    def generate(
        self,
        config: dict[str, Any],
        user_prompt: str,
        output_mode: str,
        duration_seconds: float,
        fps: float,
        max_video_frames: int,
        max_image_px: int,
        image_detail: str,
        enable_cache: bool,
        force_regenerate: bool,
        max_cost_usd_guard: float,
        vision_config: dict[str, Any] | None = None,
        system_prompt: str = "",
        response_schema: Any = None,
        reference_image_1: Any = None,
        reference_image_2: Any = None,
        video_frames: Any = None,
        scene_cuts: str = "",
        transcript: str = "",
    ):
        # Unwrap scalar inputs because INPUT_IS_LIST=True prevents ComfyUI from fanning out 1 API call per video segment!
        config = self._first(config)
        user_prompt = str(self._first(user_prompt, ""))
        output_mode = str(self._first(output_mode, "auto_h3_hybrid"))
        duration_seconds = float(self._first(duration_seconds, 0.0))
        fps = float(self._first(fps, 24.0))
        max_video_frames = int(self._first(max_video_frames, 8))
        max_image_px = int(self._first(max_image_px, 768))
        image_detail = str(self._first(image_detail, "auto"))
        enable_cache = bool(self._first(enable_cache, True))
        force_regenerate = bool(self._first(force_regenerate, False))
        max_cost_usd_guard = float(self._first(max_cost_usd_guard, 0.50))
        vision_config = self._first(vision_config, None)
        response_schema = self._first(response_schema, None)
        reference_image_1 = self._first(reference_image_1, None)
        reference_image_2 = self._first(reference_image_2, None)
        # Keep video_frames & transcript as full lists so one call sees the ENTIRE video!
        if isinstance(scene_cuts, list):
            scene_cuts = next((str(x) for x in scene_cuts if str(x or "").strip()), "")

        eff_duration = self._estimate_duration(duration_seconds, video_frames, fps)
        cuts_text = str(scene_cuts or "").strip()
        sampled = core.sample_video_frames(video_frames, max_frames=max_video_frames, fps=fps, scene_cuts=cuts_text)
        has_media = (reference_image_1 is not None) or (reference_image_2 is not None) or bool(sampled)

        # Normalize transcript (UC_H3RefVideoSegments emits a list of strings)
        if isinstance(transcript, (list, tuple)):
            transcript_text = "\n".join(str(x) for x in transcript if str(x).strip())
        else:
            transcript_text = str(transcript or "").strip()
        if isinstance(system_prompt, (list, tuple)):
            system_prompt = "\n".join(str(x) for x in system_prompt)
        sys_text = (system_prompt or "").strip()
        if not sys_text and output_mode == "auto_h3_hybrid":
            sys_text = core.BUILTIN_HYBRID_SYSTEM_PROMPT

        # Build cache key across all deterministic inputs
        cache_key = self._build_cache_key({
            "cfg": {k: v for k, v in config.items() if k not in ("api_key", "management_key")},
            "vcfg": ({k: v for k, v in vision_config.items() if k not in ("api_key", "management_key")} if vision_config else None),
            "user_prompt": user_prompt,
            "sys_text": sys_text,
            "output_mode": output_mode,
            "eff_duration": eff_duration,
            "max_video_frames": max_video_frames,
            "max_image_px": max_image_px,
            "image_detail": image_detail,
            "cuts": cuts_text,
            "transcript": transcript_text,
            "ref1": self._frame_digest(reference_image_1),
            "ref2": self._frame_digest(reference_image_2),
            "vid": self._frame_digest(video_frames),
            "has_schema": response_schema is not None,
        })

        if enable_cache and not force_regenerate:
            cached = core.cache_lookup(cache_key)
            if cached and (cached.get("prompt") or "").strip():
                core.record_usage(
                    provider=cached.get("provider", config["provider"]),
                    model=cached.get("model", config["model"]),
                    serving_provider=cached.get("serving_provider", "cache"),
                    prompt_tokens=0,
                    completion_tokens=0,
                    cached_tokens=0,
                    cost_usd=0.0,
                    cost_source="cache_hit",
                    privacy_level=cached.get("privacy_level", ""),
                    cache_hit=True,
                )
                return (
                    cached["prompt"],
                    cached["raw_response"],
                    cached.get("thinking", ""),
                    self._format_usage(cached, "Prompt", cache_hit=True),
                    0.0,
                )

        # Prepare image content blocks once (reused by Stage 1 vision OR single multimodal call)
        media_blocks: list[dict[str, Any]] = []
        num_images = 0
        if reference_image_1 is not None:
            f0 = reference_image_1[0] if (hasattr(reference_image_1, "ndim") and reference_image_1.ndim == 4) else reference_image_1
            media_blocks.append({"type": "text", "text": "<Picture 1> (replacement character reference - appearance only):"})
            media_blocks.append({"type": "image_url", "image_url": {"url": core._tensor_frame_to_data_url(f0, max_image_px), "detail": image_detail}})
            num_images += 1
        if reference_image_2 is not None:
            f0 = reference_image_2[0] if (hasattr(reference_image_2, "ndim") and reference_image_2.ndim == 4) else reference_image_2
            media_blocks.append({"type": "text", "text": "<Picture 2> (additional reference image):"})
            media_blocks.append({"type": "image_url", "image_url": {"url": core._tensor_frame_to_data_url(f0, max_image_px), "detail": image_detail}})
            num_images += 1
        for ts_s, frame in sampled:
            media_blocks.append({"type": "text", "text": f"<Video 1> keyframe at {ts_s:05.2f}s:"})
            media_blocks.append({"type": "image_url", "image_url": {"url": core._tensor_frame_to_data_url(frame, max_image_px), "detail": image_detail}})
            num_images += 1

        meta_lines = []
        if eff_duration > 0:
            meta_lines.append(f"Target video duration: {eff_duration:.2f}s (24 fps). End the final Timeline segment at EXACTLY [{eff_duration:05.2f}s].")
        if cuts_text:
            meta_lines.append(f"Detected scene cuts JSON (seconds): {cuts_text}")
        if transcript_text:
            meta_lines.append(f"Source audio transcript:\n{transcript_text}")
        meta_block = "\n".join(meta_lines)

        total_cost = 0.0
        usage_reports: list[str] = []
        vision_notes = ""

        # Optional Stage 1: Vision model inspects images/keyframes -> structured notes for Stage 2 text/reasoning writer!
        if vision_config is not None and has_media:
            v_user_content: list[dict[str, Any]] = [
                {"type": "text", "text": f"Task intent: {user_prompt}\n{meta_block}".strip()},
                *media_blocks,
            ]
            v_messages = [
                {"role": "system", "content": core.BUILTIN_VISION_DESCRIBER_PROMPT},
                {"role": "user", "content": v_user_content},
            ]
            if max_cost_usd_guard > 0:
                est_v = core.estimate_request_cost_usd(
                    vision_config,
                    len(core.BUILTIN_VISION_DESCRIBER_PROMPT) + len(user_prompt) + len(meta_block),
                    num_images,
                    int(vision_config.get("max_completion_tokens", 2048)),
                )
                if est_v > max_cost_usd_guard:
                    raise RuntimeError(f"RouterVLM cost guard stopped Stage 1 vision call: estimated ${est_v:.4f} > limit ${max_cost_usd_guard:.4f}.")
            v_res = core.call_chat_completion(vision_config, v_messages)
            core.record_usage(
                provider=vision_config["provider"],
                model=v_res["model"],
                serving_provider=v_res["serving_provider"],
                prompt_tokens=v_res["prompt_tokens"],
                completion_tokens=v_res["completion_tokens"],
                cached_tokens=v_res["cached_tokens"],
                cost_usd=v_res["cost_usd"],
                cost_source=v_res["cost_source"],
                privacy_level=v_res["privacy_level"],
            )
            vision_notes = v_res["content"].strip()
            total_cost += v_res["cost_usd"]
            usage_reports.append(self._format_usage(v_res, "Stage 1 Vision"))

        # Stage 2 (or single multimodal call when vision_config is absent)
        writer_text = f"Task intent:\n{user_prompt.strip()}"
        if meta_block:
            writer_text += f"\n\n{meta_block}"
        if vision_notes:
            writer_text += f"\n\nStructured visual analysis from Stage 1 Vision:\n{vision_notes}"

        if vision_config is None and has_media:
            w_user_content: Any = [{"type": "text", "text": writer_text}, *media_blocks]
            w_num_images = num_images
        else:
            w_user_content = writer_text
            w_num_images = 0

        w_messages: list[dict[str, Any]] = []
        if sys_text:
            w_messages.append({"role": "system", "content": sys_text})
        w_messages.append({"role": "user", "content": w_user_content})

        if max_cost_usd_guard > 0:
            est_w = core.estimate_request_cost_usd(
                config,
                len(sys_text) + len(writer_text),
                w_num_images,
                int(config.get("max_completion_tokens", 4096)),
            )
            if (total_cost + est_w) > max_cost_usd_guard:
                raise RuntimeError(f"RouterVLM cost guard stopped writer call: estimated total ${total_cost + est_w:.4f} > limit ${max_cost_usd_guard:.4f}.")

        force_json = output_mode == "json_for_uc_compiler"
        w_res = core.call_chat_completion(
            config,
            w_messages,
            response_schema=(response_schema if (force_json or response_schema is not None) else None),
            force_json_object=force_json,
        )
        core.record_usage(
            provider=config["provider"],
            model=w_res["model"],
            serving_provider=w_res["serving_provider"],
            prompt_tokens=w_res["prompt_tokens"],
            completion_tokens=w_res["completion_tokens"],
            cached_tokens=w_res["cached_tokens"],
            cost_usd=w_res["cost_usd"],
            cost_source=w_res["cost_source"],
            privacy_level=w_res["privacy_level"],
        )
        total_cost += w_res["cost_usd"]
        raw_out = w_res["content"]
        clean_out = core.strip_code_fences(raw_out)
        thinking = w_res["thinking"]
        usage_reports.append(self._format_usage(w_res, "Stage 2 Writer" if vision_notes else "Prompt"))

        if not clean_out.strip():
            raise RuntimeError(
                f"RouterVLM received an EMPTY final prompt from {w_res['model']} "
                f"(finish_reason={w_res.get('finish_reason')}, out_tokens={w_res.get('completion_tokens')}, thinking_chars={len(thinking)}). "
                f"Thinking tokens likely exhausted max_completion_tokens ({config.get('max_completion_tokens')}). "
                f"Set reasoning_effort='low' or 'none' and raise max_completion_tokens to 12288-16384."
            )

        if enable_cache:
            core.cache_store(
                cache_key,
                {
                    "stored_at": time.time(),
                    "provider": config["provider"],
                    "model": w_res["model"],
                    "serving_provider": w_res["serving_provider"],
                    "privacy_level": w_res["privacy_level"],
                    "prompt_tokens": w_res["prompt_tokens"],
                    "completion_tokens": w_res["completion_tokens"],
                    "cached_tokens": w_res["cached_tokens"],
                    "cost_usd": total_cost,
                    "cost_source": w_res["cost_source"],
                    "prompt": clean_out,
                    "raw_response": raw_out,
                    "thinking": thinking,
                },
            )

        if eff_duration > 60.0 and max_video_frames < 16:
            usage_reports.append(f"[Note] Video is {eff_duration:.1f}s with max_video_frames={max_video_frames}; raise to 16-24 (or split into acts) so brief outfit/surface changes are not missed.")

        return (clean_out, raw_out, thinking, "\n---\n".join(usage_reports), round(total_cost, 8))


class RouterVLMBalanceCounter:
    """Shows live provider balance (AnonRouter arm_ key / OpenRouter / Custom) plus persistent local spend ledger."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("ROUTER_VLM_CONFIG",),
                "starting_balance_override_usd": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 100000.0,
                        "step": 0.5,
                        "tooltip": "Set >= 0 to compute remaining balance locally (override - all_time_spend) when no live arm_ management key is provided. -1 disables.",
                    },
                ),
            },
            "optional": {
                "passthrough_prompt": ("STRING", {"forceInput": True, "tooltip": "Wire RouterVLMVideoPrompt.prompt here so balance/spend refreshes automatically right after every prompt call."}),
                "custom_balance_url": ("STRING", {"default": "", "tooltip": "Optional balance JSON URL for Custom providers."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("prompt_passthrough", "balance_report", "available_usd", "session_spend_usd", "total_spend_usd")
    FUNCTION = "report"
    CATEGORY = "RouterVLM"
    DESCRIPTION = "Displays live AnonRouter/OpenRouter balance and tracks session, daily, and all-time spend locally."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Always refresh after upstream execution
        return time.time()

    def report(
        self,
        config: dict[str, Any],
        starting_balance_override_usd: float = -1.0,
        passthrough_prompt: str = "",
        custom_balance_url: str = "",
    ):
        rk, mk = core.resolve_keys(config)
        bal = core.fetch_live_balance(
            config.get("provider", "AnonRouter"),
            api_key=rk,
            management_key=mk,
            custom_balance_url=custom_balance_url,
        )
        ledger = core.load_ledger()
        sess = core.get_session_stats()
        today = time.strftime("%Y-%m-%d", time.gmtime())
        today_entry = (ledger.get("daily") or {}).get(today) or {"spend_usd": 0.0, "calls": 0}
        total_spend = float(ledger.get("total_spend_usd") or 0.0)
        session_spend = float(sess.get("session_spend_usd") or 0.0)

        if bal.get("ok"):
            avail = float(bal.get("available_usd") or 0.0)
            reserved = float(bal.get("reserved_usd") or 0.0)
            bal_line = f"Live Balance ({bal['provider']}): ${avail:.4f} available" + (f" (${reserved:.4f} reserved)" if reserved > 0 else "")
        elif starting_balance_override_usd >= 0:
            avail = round(float(starting_balance_override_usd) - total_spend, 6)
            bal_line = f"Estimated Balance (local override ${starting_balance_override_usd:.2f}): ${avail:.4f}"
        else:
            avail = -1.0
            bal_line = f"Live Balance: unavailable ({bal.get('note', 'no management key')})"

        last = ledger.get("last_call") or {}
        last_line = (
            f"Last Call: {last.get('model')} via {last.get('serving_provider')} -> "
            f"${float(last.get('cost_usd') or 0.0):.6f} ({last.get('cost_source')})"
            if last
            else "Last Call: none yet"
        )
        report_txt = "\n".join([
            bal_line,
            f"Session Spend: ${session_spend:.5f} ({sess.get('session_calls', 0)} calls)",
            f"Today ({today} UTC): ${float(today_entry['spend_usd']):.5f} ({today_entry['calls']} calls)",
            f"All-Time Local Ledger: ${total_spend:.5f} ({ledger.get('total_calls', 0)} calls)",
            last_line,
        ])
        return (passthrough_prompt, report_txt, avail, session_spend, total_spend)


NODE_CLASS_MAPPINGS = {
    "RouterVLMConfig": RouterVLMConfig,
    "RouterVLMVideoPrompt": RouterVLMVideoPrompt,
    "RouterVLMBalanceCounter": RouterVLMBalanceCounter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RouterVLMConfig": "RouterVLM: Provider, Model & Route",
    "RouterVLMVideoPrompt": "RouterVLM: Multimodal Prompt Architect",
    "RouterVLMBalanceCounter": "RouterVLM: Balance & Spend Counter",
}
