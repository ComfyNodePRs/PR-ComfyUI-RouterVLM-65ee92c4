"""Core API, catalog, provider-routing, image encoding, caching, and spend ledger helpers for ComfyUI-RouterVLM."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

PACK_DIR = Path(__file__).resolve().parent
DATA_DIR = PACK_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LEDGER_PATH = DATA_DIR / "spend_ledger.json"
CACHE_PATH = DATA_DIR / "prompt_cache.json"
CATALOG_CACHE_PATH = DATA_DIR / "catalog_cache.json"

_LOCK = threading.RLock()
_SESSION_START_ISO = datetime.now(timezone.utc).isoformat()
_SESSION_SPEND_USD = 0.0
_SESSION_CALLS = 0

PROVIDER_DEFAULTS = {
    "AnonRouter": {
        "slug": "anonrouter",
        "base_url": "https://api.anonrouter.ai/v1",
        "control_url": "https://control.anonrouter.ai/v1",
        "api_key_env": "ANONROUTER_API_KEY",
        "mgmt_key_env": "ANONROUTER_MANAGEMENT_KEY",
        "pricing_url": "https://anonrouter.ai/pricing.json",
    },
    "OpenRouter": {
        "slug": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "control_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "mgmt_key_env": "OPENROUTER_API_KEY",
        "pricing_url": "https://openrouter.ai/api/v1/models",
    },
    "Custom (OpenAI-Compatible)": {
        "slug": "custom",
        "base_url": "",
        "control_url": "",
        "api_key_env": "CUSTOM_LLM_API_KEY",
        "mgmt_key_env": "CUSTOM_LLM_MGMT_KEY",
        "pricing_url": "",
    },
}

BUILTIN_HYBRID_SYSTEM_PROMPT = """You are a MiniMax H3 Hybrid Character-Swap Prompt Architect for silveroxides/ComfyUI-UtilsCollection workflows.

Output ONLY the final ready-to-paste 6-section timestamped Ref2VA prompt in plain text (no markdown fences, no commentary before or after).

Required exact 6-section order:
subject_definitions:
<Video 1> (source performance video): describe camera framing, cuts, lighting, setting, props, and choreography supplied by <Video 1>.
<Subject 1> (replacement character): define ONLY invariant identity from <Picture 1> (face, bone structure, skin base tone, hair, ears, eyes, build, distinctive landmarks by side). If clothing and surface state stay constant for the whole clip, include the outfit here. If ANY clothing change, wet/oily skin, sweat, dirt, or damage occurs mid-video, keep ONLY invariant identity in subject_definitions: and retention_analysis: so UC_MiniMaxH3TimelineWindowSplitter does NOT pull later segments back to the old outfit or dry skin! If <Picture 2> supplies a second outfit, state which time range uses <Picture 1> wardrobe and which uses <Picture 2> wardrobe. Never add standalone <Picture N> lines for character-identity sheets.
(Include <Audio 1> only if audio is explicitly referenced.)

summary:
[video editing + reference generation] One concise paragraph naming <Subject 1> replacing the original performer across <Video 1> while preserving camera, props, lighting, environment, and timing. (Use [video editing + audio reuse + reference generation] when keeping source audio.)

retention_analysis:
<Video 1> (source performance video): partially_preserved - concise explanation.
<Subject 1> (replacement character): fully_preserved - concise explanation of preserved INVARIANT identity traits (and wardrobe ONLY when unchanged throughout the entire clip).
(Allowed visual markers: fully_preserved, partially_preserved, attribute_transfer, weak_reference. Audio: fully_copy, partially_copy, reference, weak_reference. No (S1) tags here.)

detailed_description:
1 to 2 English sentences establishing overall visual style, lens texture, lighting, and color grade matching <Video 1>.
Timeline:
[00.00s-YY.YYs]:
[VISUAL]: [Shot 1] Self-contained framing sentence naming <Subject 1> with key visible identity traits PLUS the CURRENT active clothing and surface state (dry matte skin vs oiled glossy skin, dry vs soaked fabric, etc.) repeated in EVERY segment so identity and evolving states never drift across window seams. Describe physical material interactions explicitly: oil or water streaks reflecting room light, sharp specular highlights on shoulders/chest/face, darkened clinging wet fabric, contact shadows, hair clumping when wet, and prop contact physics.
[SOUNDS]: synchronized diegetic SFX in this segment.
(Continue with contiguous, gapless [XX.XXs-YY.YYs]: segments paced 1.0s-3.5s, ending at the EXACT target duration. Once a state changes in a segment - such as oil poured onto skin or a clothing swap - CARRY THAT NEW STATE forward explicitly in EVERY subsequent segment's [VISUAL]: line until it changes again! Put [Shot 2], [Shot 3], etc. only on actual scene cuts, and start each [Shot N] segment with self-contained framing like "A wide-angle Static Shot frames <Subject 1>..." rather than "The camera cuts to...". Add [SPEECH]: only when spoken/sung lines occur: `<Subject 1> (S1) speaks in a calm voice: <d>[English] Exact line.</d>`.)

overall_soundscape:
1 to 4 sentences of continuous ambient room tone and physical sounds. No <d> tags. Use N/A only if completely silent.

non_diegetic_music:
1 to 3 sentences describing audience-only instrumentation, tempo, rhythm, and dynamics, or N/A.

Rules:
- ASCII hyphens (-) only. No em-dashes, en-dashes, or non-essential semicolons.
- Positive observable descriptions only. Never write negative ban lists (no, don't, without, avoid, instead of).
- Reference images are appearance-only: never copy incidental studio pose or background from <Picture 1>.
- Avoid filler ("seamlessly", "cinematic masterpiece", "looks like", "as shown in the reference", "please note").
- Use official camera vocabulary naturally inside sentences (Static Shot, Tracking Shot, Push In, Pull Out, Pan Left/Right, Truck Left/Right, Tilt Up/Down, Arc Shot, Zoom In/Out, POV, Shake Slightly/Strongly).
- Keep visible text verbatim inside double quotes and spoken lines verbatim inside <d>[Language] ...</d>."""

BUILTIN_VISION_DESCRIBER_PROMPT = """Analyze the provided character reference image(s) and ordered source video keyframes objectively and concisely.
Return plain structured notes with NO fluff:
1. INVARIANT_CHARACTER_IDENTITY (from <Picture 1>, and <Picture 2> if present): exact skin base tone, face shape, eyes, hair/ears, distinguishing landmarks by side, build. Treat pose/background as incidental.
2. WARDROBE_MAP: exact garment cuts, colors, materials, and accessories in <Picture 1> (and <Picture 2> if it shows a second outfit). Note explicitly whether the source video undergoes a wardrobe change and the exact timestamp where it happens.
3. SURFACE_AND_ENVIRONMENT_STATES: track skin/hair/cloth physical state changes over time with timestamps (e.g., dry matte skin -> oil poured at 00:40s -> glossy reflective highlights and dark wet streaks carried through end; dry shirt -> soaked clinging fabric; lighting color and specular reflections).
4. SOURCE_VIDEO_STYLE: live-action/animated, lens type, lighting direction/color, color grade, setting/background objects, verbatim visible text/signs in quotes.
5. ORDERED_BEATS: for each attached frame timestamp, state framing/camera move, current wardrobe, current surface/wetness/oil state, performer posture, hand placement, props held, visible facial expression, and audio cue if transcript provided.
6. POSITIVE_ONLY: describe what IS visible. ASCII hyphens only."""


_ANONROUTER_PROVIDER_ALIASES = {
    "silk-compute": "silk",
    "silkcompute": "silk",
    "abliteration.ai": "abliteration",
    "abliteration-ai": "abliteration",
    "phala-ai": "phala",
}


def normalize_slug(name: str) -> str:
    """Turn a provider display name or slug into a normalized routing slug."""
    s = (name or "").strip().lower()
    if s in ("", "auto", "default"):
        return ""
    # Strip trailing UI decoration like " | $0.04/$0.13 [private]"
    s = s.split("|", 1)[0].strip()
    if "/" in s and not s.startswith("http"):
        # OpenRouter tags like "primalabs/mxfp4" or "fireworks/spot/flex"
        return s
    s = re.sub(r"\s+", "-", s)
    return _ANONROUTER_PROVIDER_ALIASES.get(s, s)


def resolve_env_key(env_name: str) -> str:
    if not env_name:
        return ""
    return (os.environ.get(env_name) or "").strip()


def resolve_keys(config: dict[str, Any]) -> tuple[str, str]:
    """Return (api_key, management_key) checking explicit node input then env vars."""
    provider_label = config.get("provider", "AnonRouter")
    meta = PROVIDER_DEFAULTS.get(provider_label, PROVIDER_DEFAULTS["Custom (OpenAI-Compatible)"])
    api_key = (config.get("api_key") or "").strip() or resolve_env_key(meta["api_key_env"])
    mgmt_key = (config.get("management_key") or "").strip() or resolve_env_key(meta["mgmt_key_env"])
    # For OpenRouter, the normal API key also reads /api/v1/credits
    if meta["slug"] == "openrouter" and not mgmt_key:
        mgmt_key = api_key
    return api_key, mgmt_key


def resolve_base_url(config: dict[str, Any]) -> str:
    provider_label = config.get("provider", "AnonRouter")
    meta = PROVIDER_DEFAULTS.get(provider_label, PROVIDER_DEFAULTS["Custom (OpenAI-Compatible)"])
    if meta["slug"] == "custom":
        return (config.get("custom_base_url") or "").strip().rstrip("/")
    return meta["base_url"].rstrip("/")


def strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```\s*$", t, re.S)
    return m.group(1).strip() if m else t


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Catalog fetching & caching (models + per-model upstream providers + prices)
# ---------------------------------------------------------------------------

def _load_disk_json(path: Path, default: Any) -> Any:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _save_disk_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_anonrouter_catalog(api_key: str = "", force_refresh: bool = False, ttl_seconds: int = 3600) -> dict[str, Any]:
    cache = _load_disk_json(CATALOG_CACHE_PATH, {})
    entry = cache.get("anonrouter")
    now = time.time()
    if entry and not force_refresh and (now - entry.get("fetched_at", 0)) < ttl_seconds:
        # Upgrade cached public catalog if user now has an API key and we haven't merged /v1/models yet
        if not (api_key and not entry.get("authenticated_merged")):
            return entry

    models: dict[str, dict[str, Any]] = {}
    # 1. Public pricing.json (no API key needed; gives exact per-provider prices + privacy tiers!)
    try:
        r = requests.get(
            PROVIDER_DEFAULTS["AnonRouter"]["pricing_url"],
            headers={"User-Agent": "ComfyUI-RouterVLM/1.0"},
            timeout=20,
        )
        r.raise_for_status()
        pj = r.json()
        for m in pj.get("models", []):
            mid = m.get("id")
            if not mid:
                continue
            providers = []
            for p in m.get("providers", []):
                pname = p.get("provider", "")
                providers.append({
                    "id": normalize_slug(pname),
                    "name": pname,
                    "privacy_level": p.get("privacy_level", ""),
                    "input_per_m": _safe_float(p.get("input")),
                    "output_per_m": _safe_float(p.get("output")),
                    "cached_input_per_m": _safe_float(p.get("cached_input")),
                    "vision": None,
                    "reasoning": None,
                })
            sp = m.get("starting_price") or {}
            models[mid] = {
                "id": mid,
                "name": m.get("name") or mid,
                "context_tokens": int(m.get("context_tokens") or 0),
                "type": m.get("type", "text"),
                "uncensored": bool(m.get("uncensored", False)),
                "free": bool(m.get("free", False)),
                "privacy_levels": m.get("privacy_levels", []),
                "input_per_m": _safe_float(sp.get("input")),
                "output_per_m": _safe_float(sp.get("output")),
                "providers": providers,
            }
    except Exception:
        if entry:
            return entry

    # 2. Optional merge with authenticated GET /v1/models for exact provider_routes IDs + vision/reasoning caps
    auth_merged = False
    if api_key:
        try:
            r = requests.get(
                PROVIDER_DEFAULTS["AnonRouter"]["base_url"] + "/models",
                headers={"Authorization": f"Bearer {api_key}", "User-Agent": "ComfyUI-RouterVLM/1.0"},
                timeout=20,
            )
            if r.status_code == 200:
                auth_merged = True
                for m in r.json().get("data", []):
                    mid = m.get("id")
                    if not mid:
                        continue
                    rec = models.setdefault(mid, {
                        "id": mid,
                        "name": m.get("name") or mid,
                        "context_tokens": int(m.get("context_length") or m.get("context_tokens") or 0),
                        "type": "text",
                        "uncensored": False,
                        "free": mid.endswith(":free"),
                        "privacy_levels": [],
                        "input_per_m": 0.0,
                        "output_per_m": 0.0,
                        "providers": [],
                    })
                    caps = m.get("capabilities") or {}
                    rec["vision"] = caps.get("vision")
                    rec["reasoning"] = caps.get("reasoning")
                    routes = m.get("provider_routes")
                    if isinstance(routes, list) and routes:
                        merged_providers = []
                        for rt in routes:
                            pid = rt.get("provider") or rt.get("id") or ""
                            pricing = rt.get("pricing") or {}
                            rcaps = rt.get("capabilities") or {}
                            inp_p = _safe_float(pricing.get("input") or pricing.get("prompt"))
                            out_p = _safe_float(pricing.get("output") or pricing.get("completion"))
                            # If API returns per-token (<0.01) instead of per-1M, normalize
                            if 0 < inp_p < 0.001:
                                inp_p *= 1_000_000.0
                            if 0 < out_p < 0.001:
                                out_p *= 1_000_000.0
                            merged_providers.append({
                                "id": pid,
                                "name": rt.get("name") or pid,
                                "privacy_level": rt.get("privacy_level", ""),
                                "input_per_m": inp_p,
                                "output_per_m": out_p,
                                "cached_input_per_m": _safe_float(pricing.get("cached_input") or pricing.get("input_cache_read")),
                                "vision": rcaps.get("vision"),
                                "reasoning": rcaps.get("reasoning"),
                            })
                        rec["providers"] = merged_providers
        except Exception:
            pass

    result = {
        "provider": "anonrouter",
        "fetched_at": now,
        "authenticated_merged": auth_merged,
        "models": sorted(models.values(), key=lambda x: x["id"]),
    }
    with _LOCK:
        cache["anonrouter"] = result
        _save_disk_json(CATALOG_CACHE_PATH, cache)
    return result


def fetch_openrouter_catalog(force_refresh: bool = False, ttl_seconds: int = 3600) -> dict[str, Any]:
    cache = _load_disk_json(CATALOG_CACHE_PATH, {})
    entry = cache.get("openrouter")
    now = time.time()
    if entry and not force_refresh and (now - entry.get("fetched_at", 0)) < ttl_seconds:
        return entry

    models: list[dict[str, Any]] = []
    try:
        r = requests.get(
            PROVIDER_DEFAULTS["OpenRouter"]["pricing_url"],
            headers={"User-Agent": "ComfyUI-RouterVLM/1.0"},
            timeout=25,
        )
        r.raise_for_status()
        for m in r.json().get("data", []):
            mid = m.get("id")
            if not mid:
                continue
            pr = m.get("pricing") or {}
            arch = m.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            models.append({
                "id": mid,
                "name": m.get("name") or mid,
                "context_tokens": int(m.get("context_length") or 0),
                "type": "multimodal" if ("image" in in_mods or "video" in in_mods) else "text",
                "vision": ("image" in in_mods or "video" in in_mods),
                "free": mid.endswith(":free"),
                "input_per_m": _safe_float(pr.get("prompt")) * 1_000_000.0,
                "output_per_m": _safe_float(pr.get("completion")) * 1_000_000.0,
                "providers": [],  # fetched lazily per model via /models/{id}/endpoints
            })
    except Exception:
        if entry:
            return entry

    result = {
        "provider": "openrouter",
        "fetched_at": now,
        "authenticated_merged": False,
        "models": sorted(models, key=lambda x: x["id"]),
    }
    with _LOCK:
        cache["openrouter"] = result
        _save_disk_json(CATALOG_CACHE_PATH, cache)
    return result


def fetch_openrouter_model_providers(model_id: str) -> list[dict[str, Any]]:
    """Fetch per-model upstream endpoints on OpenRouter (cached 30 min in memory)."""
    if not model_id or "/" not in model_id:
        return []
    cache_key = f"or_ep:{model_id}"
    with _LOCK:
        cache = _load_disk_json(CATALOG_CACHE_PATH, {})
        entry = cache.get(cache_key)
        if entry and (time.time() - entry.get("fetched_at", 0)) < 1800:
            return entry.get("providers", [])

    providers: list[dict[str, Any]] = []
    try:
        url = f"https://openrouter.ai/api/v1/models/{model_id}/endpoints"
        r = requests.get(url, headers={"User-Agent": "ComfyUI-RouterVLM/1.0"}, timeout=15)
        if r.status_code == 200:
            for e in r.json().get("data", {}).get("endpoints", []):
                pr = e.get("pricing") or {}
                tag = e.get("tag") or normalize_slug(e.get("provider_name") or "")
                providers.append({
                    "id": tag,
                    "name": e.get("provider_name") or tag,
                    "quantization": e.get("quantization") or "",
                    "privacy_level": e.get("service_tier") or "",
                    "input_per_m": _safe_float(pr.get("prompt")) * 1_000_000.0,
                    "output_per_m": _safe_float(pr.get("completion")) * 1_000_000.0,
                    "cached_input_per_m": _safe_float(pr.get("input_cache_read")) * 1_000_000.0,
                    "uptime_30m": e.get("uptime_last_30m"),
                    "vision": e.get("supports_image_reference"),
                })
    except Exception:
        return []

    with _LOCK:
        cache = _load_disk_json(CATALOG_CACHE_PATH, {})
        cache[cache_key] = {"fetched_at": time.time(), "providers": providers}
        _save_disk_json(CATALOG_CACHE_PATH, cache)
    return providers


def lookup_model_pricing(provider_label: str, model_id: str, upstream_provider: str = "", api_key: str = "") -> tuple[float, float, float, str]:
    """Return (input_per_m, output_per_m, cached_input_per_m, privacy_level) in USD per 1M tokens."""
    meta = PROVIDER_DEFAULTS.get(provider_label, PROVIDER_DEFAULTS["Custom (OpenAI-Compatible)"])
    slug = normalize_slug(upstream_provider)
    if meta["slug"] == "anonrouter":
        cat = fetch_anonrouter_catalog(api_key=api_key)
        for m in cat.get("models", []):
            if m["id"] == model_id:
                for p in m.get("providers", []):
                    if slug and (p["id"] == slug or p["name"].lower() == slug):
                        return p["input_per_m"], p["output_per_m"], p.get("cached_input_per_m", 0.0), p.get("privacy_level", "")
                return m.get("input_per_m", 0.0), m.get("output_per_m", 0.0), 0.0, (m.get("privacy_levels") or [""])[0]
    elif meta["slug"] == "openrouter":
        if slug:
            eps = fetch_openrouter_model_providers(model_id)
            for p in eps:
                if p["id"] == slug or p["name"].lower() == slug or p["id"].startswith(slug):
                    return p["input_per_m"], p["output_per_m"], p.get("cached_input_per_m", 0.0), p.get("privacy_level", "")
        cat = fetch_openrouter_catalog()
        for m in cat.get("models", []):
            if m["id"] == model_id:
                return m.get("input_per_m", 0.0), m.get("output_per_m", 0.0), 0.0, ""
    return 0.0, 0.0, 0.0, ""


# ---------------------------------------------------------------------------
# Provider routing payload builder
# ---------------------------------------------------------------------------

def build_provider_payload(config: dict[str, Any]) -> dict[str, Any] | None:
    """Build exact AnonRouter / OpenRouter `provider` JSON policy object."""
    provider_label = config.get("provider", "AnonRouter")
    is_anon = provider_label == "AnonRouter"
    is_or = provider_label == "OpenRouter"
    if not (is_anon or is_or):
        return None

    mode = (config.get("provider_routing_mode") or "auto").strip()
    raw_up = (config.get("provider_override") or "").strip() or (config.get("upstream_provider") or "").strip()
    slug = normalize_slug(raw_up)
    min_priv = (config.get("minimum_privacy") or "any").strip().lower()

    policy: dict[str, Any] = {}
    if mode == "pin_only" and slug:
        policy["only"] = [slug]
        policy["allow_fallbacks"] = False
    elif mode == "prefer_order" and slug:
        policy["order"] = [slug]
        policy["allow_fallbacks"] = True
    elif mode.startswith("sort_"):
        sort_key = mode.removeprefix("sort_")
        if is_anon and sort_key in ("privacy", "price", "latency", "throughput"):
            policy["sort"] = sort_key
        elif is_or and sort_key in ("price", "latency", "throughput"):
            policy["sort"] = sort_key
        if slug:
            policy["order"] = [slug]
    elif slug:
        # User picked a specific upstream provider while leaving mode on "auto" -> prefer that provider first
        policy["order"] = [slug]
        policy["allow_fallbacks"] = True

    if is_anon and min_priv in ("anonymous", "private", "tee", "e2ee"):
        policy["minimum_privacy"] = min_priv

    return policy or None


# ---------------------------------------------------------------------------
# Image / video frame encoding for multimodal VLM requests
# ---------------------------------------------------------------------------

def _tensor_frame_to_data_url(frame_hwc: torch.Tensor | np.ndarray, max_px: int = 768, jpeg_quality: int = 85) -> str:
    if hasattr(frame_hwc, "detach"):
        arr = frame_hwc.detach().cpu().float().numpy()
    else:
        arr = np.asarray(frame_hwc, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    img = Image.fromarray((arr * 255.0).round().astype(np.uint8))
    w, h = img.size
    if max_px > 0 and max(w, h) > max_px:
        scale = max_px / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_scene_cuts_seconds(scene_cuts: str) -> list[float]:
    if not scene_cuts:
        return []
    try:
        parsed = json.loads(scene_cuts) if isinstance(scene_cuts, str) else scene_cuts
        if isinstance(parsed, list):
            return sorted({float(x) for x in parsed if isinstance(x, (int, float)) and x >= 0})
    except Exception:
        pass
    return []


def _video_frame_slices(frames_batch: Any) -> list[tuple[Any, int, int]]:
    """Return (tensor, start, end) slices across a batch or UC_H3RefVideoSegments list.
    Strips `_uc_overlap_frames` (segments after index 0) and `_uc_padded_frames` so
    RouterVLM sees true source timestamps and duration instead of double-counting seams.
    """
    if frames_batch is None:
        return []
    if not isinstance(frames_batch, (list, tuple)):
        if hasattr(frames_batch, "ndim") and frames_batch.ndim == 4:
            return [(frames_batch, 0, int(frames_batch.shape[0]))]
        if hasattr(frames_batch, "ndim") and frames_batch.ndim == 3:
            return [(frames_batch, 0, -1)]
        return []
    slices: list[tuple[Any, int, int]] = []
    for seg_idx, item in enumerate(frames_batch):
        if item is None:
            continue
        if hasattr(item, "ndim") and item.ndim == 4:
            n = int(item.shape[0])
            start = int(getattr(item, "_uc_overlap_frames", 0) or 0) if seg_idx > 0 else 0
            pad = int(getattr(item, "_uc_padded_frames", 0) or 0)
            end = max(start, n - pad) if pad > 0 else n
            if end > start:
                slices.append((item, start, end))
        elif hasattr(item, "ndim") and item.ndim == 3:
            slices.append((item, 0, -1))
    return slices


def count_video_frames(frames_batch: Any) -> int:
    return sum(1 if end == -1 else (end - start) for _, start, end in _video_frame_slices(frames_batch))


def sample_video_frames(frames_batch: Any, max_frames: int = 8, fps: float = 24.0, scene_cuts: str = "") -> list[tuple[float, Any]]:
    """Sample up to `max_frames` frames from a ComfyUI IMAGE batch (or list of batches).
    When `scene_cuts` JSON is supplied, anchors frames right after detected cuts first
    (so wardrobe changes or new states are never missed), then fills remaining budget evenly.
    Automatically strips `_uc_overlap_frames` and `_uc_padded_frames` on segmented lists.
    """
    slices = _video_frame_slices(frames_batch)
    if not slices:
        return []
    offsets: list[tuple[int, int, Any, int]] = []
    total = 0
    for item, start, end in slices:
        length = 1 if end == -1 else (end - start)
        offsets.append((total, total + length, item, start if end != -1 else -1))
        total += length

    def getter(idx: int) -> Any:
        for lo, hi, item, start in offsets:
            if lo <= idx < hi:
                return item if start == -1 else item[start + (idx - lo)]
        return offsets[-1][2] if offsets[-1][3] == -1 else offsets[-1][2][-1]

    cap = max(1, min(int(max_frames), total))
    if cap == 1 or total == 1:
        return [(0.0, getter(0))]

    chosen: set[int] = {0, total - 1}
    fps_safe = max(fps, 1e-3)
    cut_times = _parse_scene_cuts_seconds(scene_cuts)
    if cut_times:
        # Grab a settled frame ~0.15s after each detected scene cut first
        cut_idxs = []
        for t in cut_times:
            idx = min(total - 1, max(0, int(round((t + 0.15) * fps_safe))))
            cut_idxs.append(idx)
        # Keep evenly spaced cuts if there are more cuts than budget
        avail = max(0, cap - len(chosen))
        if len(cut_idxs) > avail and avail > 0:
            pick = [cut_idxs[int(round(i * (len(cut_idxs) - 1) / max(1, avail - 1)))] for i in range(avail)]
            cut_idxs = pick
        for idx in cut_idxs:
            if len(chosen) < cap:
                chosen.add(idx)

    # Fill remaining budget evenly across timeline
    if len(chosen) < cap:
        for i in range(cap):
            if len(chosen) >= cap:
                break
            idx = int(round(i * (total - 1) / (cap - 1)))
            chosen.add(idx)
    if len(chosen) < cap:
        for i in range(total):
            if len(chosen) >= cap:
                break
            if i not in chosen:
                chosen.add(i)

    return [(idx / fps_safe, getter(idx)) for idx in sorted(chosen)[:cap]]


# ---------------------------------------------------------------------------
# Spend ledger & live balance checks
# ---------------------------------------------------------------------------

def _default_ledger() -> dict[str, Any]:
    return {
        "total_spend_usd": 0.0,
        "total_calls": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cached_tokens": 0,
        "daily": {},
        "by_model": {},
        "last_call": None,
        "recent_calls": [],
    }


def load_ledger() -> dict[str, Any]:
    with _LOCK:
        d = _load_disk_json(LEDGER_PATH, None)
        if not isinstance(d, dict):
            return _default_ledger()
        base = _default_ledger()
        base.update(d)
        return base


def reset_session_counters() -> dict[str, Any]:
    global _SESSION_SPEND_USD, _SESSION_CALLS, _SESSION_START_ISO
    with _LOCK:
        _SESSION_SPEND_USD = 0.0
        _SESSION_CALLS = 0
        _SESSION_START_ISO = datetime.now(timezone.utc).isoformat()
    return {"session_spend_usd": 0.0, "session_calls": 0, "session_start": _SESSION_START_ISO}


def record_usage(
    *,
    provider: str,
    model: str,
    serving_provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    cost_usd: float,
    cost_source: str,
    privacy_level: str = "",
    cache_hit: bool = False,
) -> dict[str, Any]:
    global _SESSION_SPEND_USD, _SESSION_CALLS
    now = datetime.now(timezone.utc)
    day_key = now.strftime("%Y-%m-%d")
    entry = {
        "timestamp": now.isoformat(),
        "provider": provider,
        "model": model,
        "serving_provider": serving_provider,
        "privacy_level": privacy_level,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "cached_tokens": int(cached_tokens),
        "cost_usd": round(float(cost_usd), 8),
        "cost_source": cost_source,
        "cache_hit": bool(cache_hit),
    }
    with _LOCK:
        ledger = load_ledger()
        if not cache_hit:
            _SESSION_SPEND_USD += float(cost_usd)
            _SESSION_CALLS += 1
            ledger["total_spend_usd"] = round(float(ledger["total_spend_usd"]) + float(cost_usd), 8)
            ledger["total_calls"] = int(ledger["total_calls"]) + 1
            ledger["total_prompt_tokens"] = int(ledger["total_prompt_tokens"]) + int(prompt_tokens)
            ledger["total_completion_tokens"] = int(ledger["total_completion_tokens"]) + int(completion_tokens)
            ledger["total_cached_tokens"] = int(ledger["total_cached_tokens"]) + int(cached_tokens)

            day = ledger["daily"].setdefault(day_key, {"spend_usd": 0.0, "calls": 0})
            day["spend_usd"] = round(float(day["spend_usd"]) + float(cost_usd), 8)
            day["calls"] = int(day["calls"]) + 1

            mk = f"{provider}:{model}"
            bm = ledger["by_model"].setdefault(mk, {"spend_usd": 0.0, "calls": 0, "tokens": 0})
            bm["spend_usd"] = round(float(bm["spend_usd"]) + float(cost_usd), 8)
            bm["calls"] = int(bm["calls"]) + 1
            bm["tokens"] = int(bm["tokens"]) + int(prompt_tokens) + int(completion_tokens)

        ledger["last_call"] = entry
        recent = list(ledger.get("recent_calls") or [])
        recent.append(entry)
        ledger["recent_calls"] = recent[-50:]
        _save_disk_json(LEDGER_PATH, ledger)
    return entry


def get_session_stats() -> dict[str, Any]:
    with _LOCK:
        return {
            "session_spend_usd": round(_SESSION_SPEND_USD, 8),
            "session_calls": _SESSION_CALLS,
            "session_start": _SESSION_START_ISO,
        }


def fetch_live_balance(provider_label: str, api_key: str = "", management_key: str = "", custom_balance_url: str = "") -> dict[str, Any]:
    """Read live account balance from AnonRouter (arm_ key) or OpenRouter (/credits)."""
    meta = PROVIDER_DEFAULTS.get(provider_label, PROVIDER_DEFAULTS["Custom (OpenAI-Compatible)"])
    slug = meta["slug"]
    key_api = (api_key or "").strip() or resolve_env_key(meta["api_key_env"])
    key_mgmt = (management_key or "").strip() or resolve_env_key(meta["mgmt_key_env"])

    if slug == "anonrouter":
        if not key_mgmt:
            return {"ok": False, "provider": "AnonRouter", "note": "Set management_key (arm_...) or ANONROUTER_MANAGEMENT_KEY for live balance. Local spend ledger still active."}
        try:
            r = requests.get(
                f"{meta['control_url']}/balance",
                headers={"Authorization": f"Bearer {key_mgmt}", "User-Agent": "ComfyUI-RouterVLM/1.0"},
                timeout=12,
            )
            if r.status_code != 200:
                return {"ok": False, "provider": "AnonRouter", "status": r.status_code, "note": f"Balance endpoint returned HTTP {r.status_code} (requires arm_ management key)."}
            d = r.json()
            return {
                "ok": True,
                "provider": "AnonRouter",
                "available_usd": _safe_float(d.get("available_usd")),
                "reserved_usd": _safe_float(d.get("reserved_usd")),
                "updated_at": d.get("updated_at", ""),
            }
        except Exception as exc:
            return {"ok": False, "provider": "AnonRouter", "note": str(exc)}

    if slug == "openrouter":
        if not key_api:
            return {"ok": False, "provider": "OpenRouter", "note": "Set api_key or OPENROUTER_API_KEY for live balance."}
        try:
            r = requests.get(
                f"{meta['control_url']}/credits",
                headers={"Authorization": f"Bearer {key_api}", "User-Agent": "ComfyUI-RouterVLM/1.0"},
                timeout=12,
            )
            if r.status_code != 200:
                return {"ok": False, "provider": "OpenRouter", "status": r.status_code, "note": f"Credits endpoint returned HTTP {r.status_code}."}
            d = (r.json().get("data") or {})
            total = _safe_float(d.get("total_credits"))
            used = _safe_float(d.get("total_usage"))
            return {
                "ok": True,
                "provider": "OpenRouter",
                "available_usd": round(total - used, 6),
                "total_credits_usd": round(total, 6),
                "total_usage_usd": round(used, 6),
                "reserved_usd": 0.0,
            }
        except Exception as exc:
            return {"ok": False, "provider": "OpenRouter", "note": str(exc)}

    if custom_balance_url:
        try:
            headers = {"User-Agent": "ComfyUI-RouterVLM/1.0"}
            if key_mgmt or key_api:
                headers["Authorization"] = f"Bearer {key_mgmt or key_api}"
            r = requests.get(custom_balance_url, headers=headers, timeout=12)
            r.raise_for_status()
            d = r.json()
            bal = d.get("available_usd")
            if bal is None:
                bal = d.get("balance")
            if bal is None:
                bal = (d.get("data") or {}).get("total_credits")
            return {"ok": True, "provider": provider_label, "available_usd": _safe_float(bal), "raw": d}
        except Exception as exc:
            return {"ok": False, "provider": provider_label, "note": str(exc)}

    return {"ok": False, "provider": provider_label, "note": "No balance endpoint configured; using local spend ledger."}


# ---------------------------------------------------------------------------
# Prompt cache
# ---------------------------------------------------------------------------

def cache_lookup(key: str) -> dict[str, Any] | None:
    with _LOCK:
        c = _load_disk_json(CACHE_PATH, {})
        val = c.get(key)
        return val if isinstance(val, dict) else None


def cache_store(key: str, value: dict[str, Any], max_entries: int = 200) -> None:
    with _LOCK:
        c = _load_disk_json(CACHE_PATH, {})
        c[key] = value
        if len(c) > max_entries:
            oldest = sorted(c.items(), key=lambda kv: kv[1].get("stored_at", 0))[:-max_entries]
            for k, _ in oldest:
                c.pop(k, None)
        _save_disk_json(CACHE_PATH, c)


# ---------------------------------------------------------------------------
# OpenAI-compatible Chat Completions call (max_retries=0 to prevent double-bill!)
# ---------------------------------------------------------------------------

def estimate_request_cost_usd(config: dict[str, Any], prompt_chars: int, num_images: int, max_completion_tokens: int) -> float:
    api_key, _ = resolve_keys(config)
    model_id = (config.get("model_override") or "").strip() or (config.get("model") or "").strip()
    up = (config.get("provider_override") or "").strip() or (config.get("upstream_provider") or "").strip()
    inp_m, out_m, _, _ = lookup_model_pricing(config.get("provider", "AnonRouter"), model_id, up, api_key=api_key)
    est_in_tokens = max(1, prompt_chars // 4) + num_images * 650
    return (est_in_tokens / 1_000_000.0) * inp_m + (max_completion_tokens / 1_000_000.0) * out_m


def call_chat_completion(
    config: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    response_schema: Any = None,
    force_json_object: bool = False,
) -> dict[str, Any]:
    api_key, _ = resolve_keys(config)
    base_url = resolve_base_url(config)
    if not base_url:
        raise ValueError("Custom provider requires a non-empty custom_base_url (e.g. https://api.example.com/v1).")
    if not api_key and config.get("provider") != "Custom (OpenAI-Compatible)":
        env_name = PROVIDER_DEFAULTS.get(config.get("provider", ""), {}).get("api_key_env", "API_KEY")
        raise ValueError(f"Missing API key for {config.get('provider')}. Enter it in RouterVLMConfig or set env var {env_name}.")

    model_id = (config.get("model_override") or "").strip() or (config.get("model") or "").strip()
    if not model_id:
        raise ValueError("Model ID is empty.")

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": float(config.get("temperature", 0.3)),
        "max_completion_tokens": int(config.get("max_completion_tokens", 4096)),
    }

    provider_policy = build_provider_payload(config)
    if provider_policy:
        payload["provider"] = provider_policy

    effort = (config.get("reasoning_effort") or "default").strip().lower()
    if effort and effort != "default":
        payload["reasoning_effort"] = effort

    if response_schema is not None and isinstance(response_schema, dict):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "minimax_h3_prompt",
                "schema": response_schema,
            },
        }
    elif force_json_object:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "ComfyUI-RouterVLM/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if config.get("provider") == "OpenRouter":
        headers["HTTP-Referer"] = "https://github.com/silveroxides/ComfyUI-UtilsCollection"
        headers["X-Title"] = "ComfyUI-RouterVLM"

    timeout = max(10, int(config.get("timeout_seconds", 180)))
    url = f"{base_url}/chat/completions"

    # Single attempt (never blindly retry paid generation!)
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 400 and "response_format" in payload:
        # Safe fallback only if schema syntax is rejected (not charged!)
        if payload["response_format"].get("type") == "json_schema":
            payload["response_format"] = {"type": "json_object"}
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        elif payload["response_format"].get("type") == "json_object":
            payload.pop("response_format", None)
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)

    if resp.status_code >= 400:
        raise RuntimeError(f"RouterVLM HTTP {resp.status_code} from {url} ({model_id}): {resp.text[:800]}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"RouterVLM empty choices from {model_id}: {json.dumps(data)[:500]}")

    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(thinking, list):
        thinking = "".join(str(x) for x in thinking)

    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    pt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(pt_details.get("cached_tokens") or usage.get("cached_tokens") or 0)

    serving_provider = (
        data.get("provider")
        or resp.headers.get("x-anonrouter-provider")
        or resp.headers.get("x-openrouter-provider")
        or (config.get("provider_override") or config.get("upstream_provider") or "auto")
    )
    if isinstance(serving_provider, dict):
        serving_provider = serving_provider.get("name") or serving_provider.get("id") or "auto"
    serving_provider = str(serving_provider)

    # Exact cost if API reports it; else estimate from live catalog $/1M rates
    reported_cost = usage.get("cost")
    if reported_cost is None:
        reported_cost = usage.get("total_cost")
    if reported_cost is not None:
        cost_usd = _safe_float(reported_cost)
        cost_source = "api_reported"
        privacy_level = ""
    else:
        inp_m, out_m, cached_m, privacy_level = lookup_model_pricing(
            config.get("provider", "AnonRouter"),
            model_id,
            serving_provider,
            api_key=api_key,
        )
        non_cached = max(0, prompt_tokens - cached_tokens)
        c_rate = cached_m if cached_m > 0 else inp_m
        cost_usd = (non_cached * inp_m + cached_tokens * c_rate + completion_tokens * out_m) / 1_000_000.0
        cost_source = "catalog_rate" if (inp_m > 0 or out_m > 0) else "unknown_rate"

    if not privacy_level:
        privacy_level = str(resp.headers.get("x-anonrouter-privacy-level") or "")

    return {
        "content": str(content),
        "thinking": str(thinking),
        "model": data.get("model") or model_id,
        "serving_provider": serving_provider,
        "privacy_level": privacy_level,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cost_usd": cost_usd,
        "cost_source": cost_source,
        "finish_reason": choices[0].get("finish_reason") or "",
    }
