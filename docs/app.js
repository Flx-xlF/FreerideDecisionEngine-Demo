(function () {
  "use strict";

  const state = {
    scenarios: [],
    activeId: null,
    view: "brief",
    width: "expanded",
  };

  const tabsEl = document.getElementById("scenario-tabs");
  const stageEl = document.getElementById("stage-inner");
  const lightboxEl = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxClose = document.getElementById("lightbox-close");

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatInlineMarkdown(text) {
    let out = escapeHtml(text);
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return out;
  }

  function highlightJson(obj) {
    const raw = escapeHtml(JSON.stringify(obj, null, 2));
    return raw.replace(
      /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
      (match) => {
        let cls = "json-num";
        if (match.startsWith('"')) {
          cls = match.endsWith(":") ? "json-key" : "json-str";
        } else if (match === "true" || match === "false") {
          cls = "json-bool";
        } else if (match === "null") {
          cls = "json-null";
        }
        return `<span class="${cls}">${match}</span>`;
      }
    );
  }

  function getActiveScenario() {
    return state.scenarios.find((s) => s.id === state.activeId) || state.scenarios[0];
  }

  function renderTabs() {
    tabsEl.innerHTML = state.scenarios
      .map((s) => {
        const selected = s.id === state.activeId;
        return `
          <button
            type="button"
            role="tab"
            class="tab-btn"
            style="--tab-accent: ${escapeHtml(s.accent)}"
            aria-selected="${selected ? "true" : "false"}"
            tabindex="${selected ? "0" : "-1"}"
            data-id="${escapeHtml(s.id)}"
          >
            <span class="tab-title">
              <span class="tab-dot" aria-hidden="true"></span>
              ${escapeHtml(s.tab_label)}
            </span>
            <span class="tab-sub">${escapeHtml(s.tab_sub)}</span>
          </button>
        `;
      })
      .join("");

    tabsEl.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeId = btn.dataset.id;
        renderTabs();
        renderStage();
      });
      btn.addEventListener("keydown", (e) => {
        const idx = state.scenarios.findIndex((s) => s.id === btn.dataset.id);
        let nextIdx = idx;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % state.scenarios.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + state.scenarios.length) % state.scenarios.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = state.scenarios.length - 1;
        else return;
        e.preventDefault();
        state.activeId = state.scenarios[nextIdx].id;
        renderTabs();
        renderStage();
        tabsEl.querySelector(`[data-id="${state.activeId}"]`)?.focus();
      });
    });
  }

  function renderBrief(s) {
    const bulletsHtml = (s.summary_bullets || []).length
      ? `<ul class="embed-bullets">${s.summary_bullets
          .map((b) => `<li>${formatInlineMarkdown(b)}</li>`)
          .join("")}</ul>`
      : "";

    const fieldsHtml = (s.fields || [])
      .map(
        (f) => `
          <div class="embed-field">
            <div class="embed-field-name">${escapeHtml(f.name)}</div>
            <div class="embed-field-value">${formatInlineMarkdown(f.value)}</div>
          </div>
        `
      )
      .join("");

    const outlookHtml = s.outlook_table
      ? `
          <div class="outlook-wrap">
            <div class="outlook-label">14-Day Outlook (Stand 2428m)</div>
            <pre class="outlook-pre">${escapeHtml(s.outlook_table)}</pre>
          </div>
        `
      : "";

    const chartHtml = s.chart
      ? `
          <div class="chart-card">
            <button type="button" class="chart-trigger" data-zoom-src="${escapeHtml(s.chart.src)}" data-zoom-alt="${escapeHtml(s.chart.alt)}" aria-label="Zoom 14-day chart">
              <img src="${escapeHtml(s.chart.src)}" alt="${escapeHtml(s.chart.alt)}" />
            </button>
            <div class="chart-caption">${escapeHtml(s.chart.caption)}</div>
          </div>
        `
      : "";

    const webcamsHtml = (s.webcams || []).length
      ? `
          <div class="webcam-section">
            <div class="embed-field-name">Elevation &amp; Visibility Snapshot</div>
            <div class="webcam-grid">
              ${s.webcams
                .map(
                  (w) => `
                    <div class="webcam-card">
                      <div class="webcam-card-top">
                        <span class="webcam-name">${escapeHtml(w.name)}</span>
                        <span class="webcam-elev">${escapeHtml(w.elevation)}</span>
                      </div>
                      <span class="webcam-status ${escapeHtml(w.tone)}">${escapeHtml(w.status)}</span>
                      <div class="webcam-detail">${escapeHtml(w.detail)}</div>
                    </div>
                  `
                )
                .join("")}
            </div>
            ${s.webcam_note ? `<p class="webcam-note">${escapeHtml(s.webcam_note)}</p>` : ""}
          </div>
        `
      : "";

    const omittedHtml = (s.omitted_sections || []).length
      ? `
          <div class="omitted-box">
            <div class="omitted-title">Verdict-Adaptive Omissions (Option C)</div>
            <ul class="omitted-list">
              ${s.omitted_sections.map((o) => `<li>${escapeHtml(o)}</li>`).join("")}
            </ul>
          </div>
        `
      : "";

    const pingHtml = s.ping ? `<span class="ping-chip">${escapeHtml(s.ping)}</span>` : "";

    return `
      <article class="discord-msg" aria-label="${escapeHtml(s.title)}">
        <div class="msg-header">
          <div class="bot-avatar" aria-hidden="true">F</div>
          <div class="bot-meta">
            <span class="bot-name">${escapeHtml(s.bot_name)}</span>
            <span class="bot-tag">${escapeHtml(s.bot_tag)}</span>
            <span class="msg-time">${escapeHtml(s.timestamp)}</span>
          </div>
        </div>
        ${pingHtml}
        <div class="discord-embed" style="--embed-accent: ${escapeHtml(s.accent)}">
          <h2 class="embed-title">${escapeHtml(s.title)}</h2>
          <p class="embed-subtitle">${formatInlineMarkdown(s.subtitle)}</p>
          ${bulletsHtml}
          ${fieldsHtml}
          ${outlookHtml}
          ${chartHtml}
          ${webcamsHtml}
          ${omittedHtml}
          <div class="embed-footer">${escapeHtml(s.footer)}</div>
        </div>
      </article>
    `;
  }

  function renderJson(s) {
    return `
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Deterministic Physics Payload · <code>${escapeHtml(s.id)}</code></span>
          <button type="button" class="copy-btn" id="copy-json-btn">Copy JSON</button>
        </div>
        <pre class="json-pre">${highlightJson(s.physics_json)}</pre>
      </div>
    `;
  }

  function renderGuardrails(s) {
    const items = (s.guardrails || [])
      .map(
        (g) => `
          <li class="guardrail-item">
            <div class="guardrail-top">
              <span class="guardrail-pill pill-${escapeHtml(g.severity)}">${escapeHtml(g.severity)}</span>
              <span class="guardrail-name">${escapeHtml(g.name)}</span>
            </div>
            <p class="guardrail-detail">${escapeHtml(g.detail)}</p>
          </li>
        `
      )
      .join("");

    return `
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Deterministic Guardrails Fired · ${escapeHtml(s.tab_label)}</span>
          <span class="demo-pill">${(s.guardrails || []).length} rules</span>
        </div>
        <ul class="guardrails-list">${items}</ul>
      </div>
    `;
  }

  function renderStage() {
    const s = getActiveScenario();
    if (!s) return;

    stageEl.classList.toggle("mobile-preview", state.width === "mobile");

    if (state.view === "brief") {
      stageEl.innerHTML = renderBrief(s);
      stageEl.querySelectorAll("[data-zoom-src]").forEach((btn) => {
        btn.addEventListener("click", () => openLightbox(btn.dataset.zoomSrc, btn.dataset.zoomAlt));
      });
    } else if (state.view === "json") {
      stageEl.innerHTML = renderJson(s);
      const copyBtn = document.getElementById("copy-json-btn");
      copyBtn?.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(JSON.stringify(s.physics_json, null, 2));
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy JSON"), 1400);
        } catch {
          copyBtn.textContent = "Copy failed";
        }
      });
    } else {
      stageEl.innerHTML = renderGuardrails(s);
    }
  }

  function openLightbox(src, alt) {
    lightboxImg.src = src;
    lightboxImg.alt = alt || "Expanded chart";
    lightboxEl.hidden = false;
    lightboxClose.focus();
  }

  function closeLightbox() {
    lightboxEl.hidden = true;
    lightboxImg.src = "";
  }

  lightboxClose.addEventListener("click", closeLightbox);
  lightboxEl.addEventListener("click", (e) => {
    if (e.target === lightboxEl) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightboxEl.hidden) closeLightbox();
  });

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.view;
      document.querySelectorAll("[data-view]").forEach((b) => {
        const active = b.dataset.view === state.view;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      renderStage();
    });
  });

  document.querySelectorAll("[data-width]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.width = btn.dataset.width;
      document.querySelectorAll("[data-width]").forEach((b) => {
        b.classList.toggle("active", b.dataset.width === state.width);
      });
      renderStage();
    });
  });

  fetch("data/scenarios.json")
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .then((data) => {
      state.scenarios = data.scenarios || [];
      state.activeId = state.scenarios[0]?.id || null;
      renderTabs();
      renderStage();
    })
    .catch((err) => {
      stageEl.innerHTML = `<div class="panel"><div class="panel-header"><span class="panel-title">Failed to load scenarios.json</span></div><pre class="json-pre">${escapeHtml(err.message)}</pre></div>`;
    });
})();
