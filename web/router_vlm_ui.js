import { app } from "../../scripts/app.js";

function getWidget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

function showPickerModal(title, subtitle, items, onPick) {
  const existing = document.getElementById("router-vlm-picker-overlay");
  if (existing) existing.remove();

  const overlay = document.createElement("div");
  overlay.id = "router-vlm-picker-overlay";
  Object.assign(overlay.style, {
    position: "fixed",
    inset: "0",
    background: "rgba(0,0,0,0.65)",
    zIndex: "99999",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontFamily: "system-ui, sans-serif",
  });

  const panel = document.createElement("div");
  Object.assign(panel.style, {
    width: "min(760px, 92vw)",
    maxHeight: "82vh",
    background: "#1c1f24",
    color: "#e6eaf0",
    border: "1px solid #3a414c",
    borderRadius: "10px",
    display: "flex",
    flexDirection: "column",
    overflow: "hidden",
    boxShadow: "0 18px 60px rgba(0,0,0,0.6)",
  });

  const header = document.createElement("div");
  Object.assign(header.style, { padding: "12px 16px", borderBottom: "1px solid #2d333c", display: "flex", justifyContent: "space-between", alignItems: "center" });
  header.innerHTML = `<div><div style="font-weight:700;font-size:15px;">${title}</div><div style="font-size:12px;color:#9aa4b2;margin-top:2px;">${subtitle}</div></div>`;
  const closeBtn = document.createElement("button");
  closeBtn.textContent = "Close";
  Object.assign(closeBtn.style, { background: "#2d333c", color: "#e6eaf0", border: "none", padding: "6px 12px", borderRadius: "6px", cursor: "pointer" });
  closeBtn.onclick = () => overlay.remove();
  header.appendChild(closeBtn);

  const search = document.createElement("input");
  search.placeholder = "Filter by name, model id, provider, privacy, or price...";
  Object.assign(search.style, {
    margin: "10px 16px",
    padding: "8px 10px",
    borderRadius: "6px",
    border: "1px solid #3a414c",
    background: "#121519",
    color: "#e6eaf0",
    fontSize: "13px",
    outline: "none",
  });

  const list = document.createElement("div");
  Object.assign(list.style, { overflowY: "auto", padding: "0 16px 16px 16px", display: "flex", flexDirection: "column", gap: "6px" });

  function render(filter) {
    const q = (filter || "").trim().toLowerCase();
    list.innerHTML = "";
    const filtered = items.filter((it) => !q || (it.searchText || `${it.label} ${it.detail}`).toLowerCase().includes(q)).slice(0, 200);
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.textContent = "No matching entries.";
      empty.style.color = "#8b949e";
      empty.style.padding = "12px 0";
      list.appendChild(empty);
      return;
    }
    for (const it of filtered) {
      const row = document.createElement("button");
      Object.assign(row.style, {
        textAlign: "left",
        padding: "8px 10px",
        background: "#252a32",
        color: "#e6eaf0",
        border: "1px solid #343b46",
        borderRadius: "6px",
        cursor: "pointer",
      });
      row.innerHTML = `<div style="font-weight:600;font-size:13px;">${it.label}</div><div style="font-size:11px;color:#9aa4b2;margin-top:2px;">${it.detail}</div>`;
      row.onmouseenter = () => (row.style.borderColor = "#4ea1ff");
      row.onmouseleave = () => (row.style.borderColor = "#343b46");
      row.onclick = () => {
        onPick(it);
        overlay.remove();
      };
      list.appendChild(row);
    }
  }

  search.oninput = () => render(search.value);
  panel.appendChild(header);
  panel.appendChild(search);
  panel.appendChild(list);
  overlay.appendChild(panel);
  overlay.onclick = (e) => {
    if (e.target === overlay) overlay.remove();
  };
  document.body.appendChild(overlay);
  render("");
  search.focus();
}

app.registerExtension({
  name: "ComfyUI-RouterVLM.UI",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "RouterVLMConfig") {
      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = onNodeCreated?.apply(this, arguments);

        this.addWidget("button", "Browse / Pick Model (Live)", null, async () => {
          const prov = getWidget(this, "provider")?.value || "AnonRouter";
          if (prov.startsWith("Custom")) {
            alert("Custom provider selected: type your model ID directly into the `model` field.");
            return;
          }
          const resp = await fetch(`/router_vlm/catalog?provider=${encodeURIComponent(prov)}`);
          const data = await resp.json();
          const models = data.models || [];
          const items = models.map((m) => {
            const pCount = (m.providers || []).length;
            const priv = (m.privacy_levels || []).join(", ");
            const flags = [m.uncensored ? "uncensored" : "", m.free ? "FREE" : "", m.vision ? "vision" : ""].filter(Boolean).join(" | ");
            return {
              value: m.id,
              label: m.id,
              detail: `$${(m.input_per_m || 0).toFixed(3)} in / $${(m.output_per_m || 0).toFixed(3)} out per 1M` +
                (m.context_tokens ? ` | ${Math.round(m.context_tokens / 1024)}k ctx` : "") +
                (pCount ? ` | ${pCount} routes` : "") +
                (priv ? ` | ${priv}` : "") +
                (flags ? ` | ${flags}` : ""),
              searchText: `${m.id} ${m.name} ${priv} ${flags}`,
            };
          });
          showPickerModal(`${prov} Models (${models.length})`, "Click a model to fill the node. Prices are USD per 1M tokens.", items, (it) => {
            const mw = getWidget(this, "model");
            if (mw) mw.value = it.value;
            const uw = getWidget(this, "upstream_provider");
            if (uw) uw.value = "auto";
            this.setDirtyCanvas(true, true);
          });
        });

        this.addWidget("button", "Pick Upstream Provider Route", null, async () => {
          const prov = getWidget(this, "provider")?.value || "AnonRouter";
          const model = getWidget(this, "model_override")?.value || getWidget(this, "model")?.value || "";
          if (!model || prov.startsWith("Custom")) {
            alert("Select AnonRouter or OpenRouter and enter a model ID first.");
            return;
          }
          const resp = await fetch(`/router_vlm/providers?provider=${encodeURIComponent(prov)}&model=${encodeURIComponent(model)}`);
          const data = await resp.json();
          const routes = data.providers || [];
          const items = [
            { value: "auto", label: "auto (Router chooses best route)", detail: "Uses workspace default sort and automatic failover.", searchText: "auto default" },
            ...routes.map((r) => ({
              value: r.id || r.name,
              label: `${r.name || r.id}  →  ${r.id}`,
              detail: `$${(r.input_per_m || 0).toFixed(4)} in / $${(r.output_per_m || 0).toFixed(4)} out per 1M` +
                (r.cached_input_per_m ? ` | cache $${r.cached_input_per_m.toFixed(4)}` : "") +
                (r.privacy_level ? ` | ${r.privacy_level}` : "") +
                (r.quantization ? ` | ${r.quantization}` : "") +
                (r.uptime_30m != null ? ` | ${Number(r.uptime_30m).toFixed(1)}% up` : ""),
              searchText: `${r.id} ${r.name} ${r.privacy_level || ""} ${r.quantization || ""}`,
            })),
          ];
          showPickerModal(`${prov} Provider Routes for ${model}`, `${routes.length} upstream providers found. Pick one to route through it.`, items, (it) => {
            const uw = getWidget(this, "upstream_provider");
            if (uw) uw.value = it.value;
            this.setDirtyCanvas(true, true);
          });
        });

        this.addWidget("button", "Refresh Live Catalog", null, async () => {
          const prov = getWidget(this, "provider")?.value || "AnonRouter";
          if (prov.startsWith("Custom")) return;
          const resp = await fetch(`/router_vlm/catalog?provider=${encodeURIComponent(prov)}&refresh=1`);
          const data = await resp.json();
          alert(`Refreshed ${prov}: ${(data.models || []).length} models loaded.`);
        });

        return res;
      };
    }

    if (nodeData.name === "RouterVLMBalanceCounter") {
      const onNodeCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const res = onNodeCreated?.apply(this, arguments);
        const statusWidget = this.addWidget("string", "live_status", "Click Refresh Balance", () => {}, { serialize: false });
        if (statusWidget) statusWidget.disabled = true;

        const updateStatus = async () => {
          try {
            let prov = "AnonRouter";
            const cfgInput = this.inputs?.find((i) => i.name === "config");
            if (cfgInput && cfgInput.link != null) {
              const link = app.graph?.links?.[cfgInput.link];
              const srcNode = link ? app.graph.getNodeById(link.origin_id) : null;
              const pw = srcNode ? getWidget(srcNode, "provider") : null;
              if (pw?.value) prov = pw.value;
            }
            const resp = await fetch(`/router_vlm/balance?provider=${encodeURIComponent(prov)}`);
            const data = await resp.json();
            const b = data.balance || {};
            const s = data.session || {};
            const l = data.ledger || {};
            const balTxt = b.ok ? `$${Number(b.available_usd).toFixed(4)} (${prov})` : `ledger (${prov})`;
            if (statusWidget) {
              statusWidget.value = `Bal: ${balTxt} | Sess: $${Number(s.session_spend_usd || 0).toFixed(4)} | Total: $${Number(l.total_spend_usd || 0).toFixed(4)}`;
            }
            this.setDirtyCanvas(true, true);
          } catch (err) {
            if (statusWidget) statusWidget.value = "Error reading balance";
          }
        };

        this.addWidget("button", "↻ Refresh Balance / Spend", null, updateStatus);
        this.addWidget("button", "Reset Session Counter", null, async () => {
          await fetch("/router_vlm/reset_session", { method: "POST" });
          await updateStatus();
        });
        return res;
      };
    }
  },
});
