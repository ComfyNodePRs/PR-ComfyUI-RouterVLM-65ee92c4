"""ComfyUI-RouterVLM entrypoint & PromptServer routes for live model/provider browsing and balance checks."""

from __future__ import annotations

import logging

from . import router_core as core
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


def _register_routes() -> None:
    try:
        import asyncio
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return

    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_router_vlm_routes_registered", False):
        return

    @server.routes.get("/router_vlm/catalog")
    async def router_vlm_catalog(request):
        provider = (request.query.get("provider") or "AnonRouter").strip()
        refresh = request.query.get("refresh", "0") in ("1", "true", "yes")
        try:
            if provider == "OpenRouter":
                data = await asyncio.to_thread(core.fetch_openrouter_catalog, force_refresh=refresh)
            else:
                key = core.resolve_env_key(core.PROVIDER_DEFAULTS["AnonRouter"]["api_key_env"])
                data = await asyncio.to_thread(core.fetch_anonrouter_catalog, api_key=key, force_refresh=refresh)
            return web.json_response(data)
        except Exception as exc:
            logging.exception("[RouterVLM] catalog fetch failed")
            return web.json_response({"error": str(exc), "models": []}, status=500)

    @server.routes.get("/router_vlm/providers")
    async def router_vlm_providers(request):
        provider = (request.query.get("provider") or "AnonRouter").strip()
        model_id = (request.query.get("model") or "").strip()
        refresh = request.query.get("refresh", "0") in ("1", "true", "yes")
        try:
            if provider == "OpenRouter":
                routes = await asyncio.to_thread(core.fetch_openrouter_model_providers, model_id)
                return web.json_response({"provider": provider, "model": model_id, "providers": routes})
            if provider == "AnonRouter":
                key = core.resolve_env_key(core.PROVIDER_DEFAULTS["AnonRouter"]["api_key_env"])
                cat = await asyncio.to_thread(core.fetch_anonrouter_catalog, api_key=key, force_refresh=refresh)
                for m in cat.get("models", []):
                    if m["id"] == model_id:
                        return web.json_response({"provider": provider, "model": model_id, "providers": m.get("providers", [])})
                return web.json_response({"provider": provider, "model": model_id, "providers": []})
            return web.json_response({"provider": provider, "model": model_id, "providers": []})
        except Exception as exc:
            logging.exception("[RouterVLM] providers fetch failed")
            return web.json_response({"error": str(exc), "providers": []}, status=500)

    @server.routes.get("/router_vlm/balance")
    async def router_vlm_balance(request):
        provider = (request.query.get("provider") or "AnonRouter").strip()
        try:
            bal = await asyncio.to_thread(core.fetch_live_balance, provider)
            ledger = core.load_ledger()
            sess = core.get_session_stats()
            return web.json_response({"balance": bal, "session": sess, "ledger": {
                "total_spend_usd": ledger.get("total_spend_usd", 0.0),
                "total_calls": ledger.get("total_calls", 0),
                "daily": ledger.get("daily", {}),
                "last_call": ledger.get("last_call"),
            }})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.post("/router_vlm/reset_session")
    async def router_vlm_reset_session(_request):
        return web.json_response(core.reset_session_counters())

    server._router_vlm_routes_registered = True


_register_routes()
