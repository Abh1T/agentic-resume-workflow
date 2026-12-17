(() => {
  "use strict";

  const state = {
    sessionId: "",
    activeTab: "cards",
    drawerOpen: false,
    busy: false,
  };

  const els = {
    form: document.getElementById("workflow-form"),
    jobTitle: document.getElementById("job-title-input"),
    company: document.getElementById("company-input"),
    candidateName: document.getElementById("candidate-name-input"),
    pdfUpload: document.getElementById("pdf-upload-input"),
    clearPdfBtn: document.getElementById("clear-pdf-btn"),
    pdfStatus: document.getElementById("pdf-file-status"),
    prompt: document.getElementById("prompt-input"),
    submitBtn: document.getElementById("submit-btn"),
    sessionIndicator: document.getElementById("session-indicator"),
    stream: document.getElementById("a2ui-stream"),
    modeBadge: document.getElementById("execution-mode-badge"),
    contextMeter: document.getElementById("context-meter"),
    contextValue: document.getElementById("context-meter-value"),
    contextFill: document.getElementById("context-meter-fill"),
    toggleDrawerBtn: document.getElementById("toggle-observability-btn"),
    drawer: document.getElementById("observability-drawer"),
    refreshObsBtn: document.getElementById("refresh-observability-btn"),
    tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanels: {
      cards: document.getElementById("drawer-tab-cards"),
      traces: document.getElementById("drawer-tab-traces"),
      logs: document.getElementById("drawer-tab-logs"),
    },
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function safeArtifactUrl(rawUrl, fallbackExt) {
    const str = String(rawUrl || "");
    if (/^\/api\/artifacts\/[a-zA-Z0-9._-]+\.(pdf|tex)$/.test(str)) {
      return str;
    }
    return fallbackExt ? `#invalid-${fallbackExt}` : "#";
  }

  function clearEmptyState() {
    const empty = els.stream.querySelector(".empty-state");
    if (empty) {
      empty.remove();
    }
  }

  function setBusy(isBusy) {
    state.busy = isBusy;
    els.submitBtn.disabled = isBusy;
    els.submitBtn.textContent = isBusy ? "Running Agents..." : "Run Agentic Workflow";
  }

  function appendChatBubble(role, text) {
    if (!text) return;
    clearEmptyState();
    const bubble = document.createElement("div");
    bubble.className = `chat-bubble ${role === "user" ? "user" : "assistant"}`;
    const roleLabel = document.createElement("span");
    roleLabel.className = "chat-role";
    roleLabel.textContent = role === "user" ? "You" : "ResumeCraft Orchestrator";
    const body = document.createElement("div");
    body.textContent = text;
    bubble.appendChild(roleLabel);
    bubble.appendChild(body);
    els.stream.appendChild(bubble);
    bubble.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function updateContextMetrics(metrics) {
    if (!metrics || typeof metrics !== "object") return;

    const maxTokens = Number(metrics.max_tokens || 128000);
    const tokensUsed = Number(metrics.tokens_used ?? metrics.tokens_after ?? 0);
    const ratio =
      typeof metrics.utilization_ratio === "number"
        ? metrics.utilization_ratio
        : maxTokens > 0
          ? tokensUsed / maxTokens
          : 0;
    const pct = Math.min(100, Math.max(0, ratio * 100));

    els.contextValue.textContent = `${Math.round(tokensUsed / 1000)}k / ${Math.round(maxTokens / 1000)}k (${pct.toFixed(1)}%)`;
    els.contextFill.style.width = `${pct.toFixed(1)}%`;

    els.contextMeter.classList.remove("is-warning", "is-compacting");
    if (ratio >= 0.8 || metrics.compacted) {
      els.contextMeter.classList.add("is-compacting");
    } else if (ratio >= 0.6) {
      els.contextMeter.classList.add("is-warning");
    }

    const mode = metrics.execution_mode || metrics.mode;
    if (mode) {
      const isLive = String(mode).toLowerCase() === "live";
      els.modeBadge.textContent = isLive ? "Live Gemini" : "Demo Mode";
      els.modeBadge.classList.toggle("is-live", isLive);
    }
  }

  function renderChips(items, extraClass = "") {
    if (!Array.isArray(items) || items.length === 0) return "";
    return `<div class="chip-list">${items
      .map((item) => `<span class="chip ${extraClass}">${escapeHtml(item)}</span>`)
      .join("")}</div>`;
  }

  function renderList(items) {
    if (!Array.isArray(items) || items.length === 0) return "";
    return `<ul class="a2ui-list">${items
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join("")}</ul>`;
  }

  function renderProfileSummary(profile) {
    if (!profile || typeof profile !== "object") return "";
    const parts = [];
    if (profile.full_name) {
      parts.push(`<div><strong>${escapeHtml(profile.full_name)}</strong></div>`);
    }
    const exp = Array.isArray(profile.experience) ? profile.experience : [];
    if (exp.length > 0) {
      parts.push(`<div class="a2ui-section-label">Experience (${exp.length})</div>`);
      parts.push(
        renderList(
          exp.map((e) => `${e.role || ""} @ ${e.organization || ""} (${e.dates || ""})`)
        )
      );
    }
    const edu = Array.isArray(profile.education) ? profile.education : [];
    if (edu.length > 0) {
      parts.push(`<div class="a2ui-section-label">Education</div>`);
      parts.push(
        renderList(edu.map((e) => `${e.degree || ""} — ${e.institution || ""} (${e.dates || ""})`))
      );
    }
    const projects = Array.isArray(profile.projects) ? profile.projects : [];
    if (projects.length > 0) {
      parts.push(`<div class="a2ui-section-label">Projects</div>`);
      parts.push(renderList(projects.map((p) => `${p.name || ""} (${p.technologies || ""})`)));
    }
    return parts.join("");
  }

  function buildActionControls(surface) {
    const actions = Array.isArray(surface.actions) ? surface.actions : [];
    if (actions.length === 0) return null;

    const bar = document.createElement("div");
    bar.className = "a2ui-actions";

    for (const act of actions) {
      if (act.url) {
        const link = document.createElement("a");
        const safeUrl = safeArtifactUrl(act.url, act.action === "download_pdf" ? "pdf" : "tex");
        link.href = safeUrl;
        link.setAttribute("download", "");
        link.className = `btn ${act.style === "primary" ? "btn-primary" : "btn-secondary"}`;
        link.textContent = act.label || "Download";
        if (act.testid) link.setAttribute("data-testid", act.testid);
        bar.appendChild(link);
        continue;
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `btn ${act.style === "primary" ? "btn-primary" : "btn-secondary"}`;
      btn.textContent = act.label || act.action;
      if (act.testid) btn.setAttribute("data-testid", act.testid);

      btn.addEventListener("click", async () => {
        await handleSurfaceAction(act, surface, btn);
      });
      bar.appendChild(btn);
    }
    return bar;
  }

  function renderSurface(surface) {
    if (!surface || typeof surface !== "object") return;
    clearEmptyState();

    const card = document.createElement("article");
    const type = surface.component_type || "unknown";
    const data = surface.data || {};
    card.className = "card a2ui-card";
    if (type === "context_compaction_banner") card.classList.add("a2ui-card-compaction");
    if (type === "error_recovery_card") card.classList.add("a2ui-card-error");
    card.setAttribute("data-surface-id", surface.surface_id || "");
    card.setAttribute("data-component-type", type);

    let bodyHtml = `
      <div class="a2ui-card-header">
        <h3>${escapeHtml(surface.title || "Agent Output")}</h3>
        <span class="a2ui-type-tag">${escapeHtml(type)}</span>
      </div>
    `;

    if (type === "job_research_card") {
      bodyHtml += `
        <div class="a2ui-section-label">ATS Keywords</div>
        ${renderChips(data.ats_keywords, "keyword")}
        <div class="a2ui-section-label">Required Skills</div>
        ${renderChips(data.required_skills)}
        <div class="a2ui-section-label">Core Responsibilities</div>
        ${renderList(data.core_responsibilities)}
        <div class="a2ui-section-label">Tailoring Recommendations</div>
        ${renderList(data.tailoring_advice)}
      `;
    } else if (type === "candidate_verification_card") {
      bodyHtml += `
        <p><strong>${escapeHtml(data.headline || "")}</strong></p>
        <p>${escapeHtml(data.gemini_summary || "")}</p>
        <div class="chip-list">
          ${data.linkedin_url ? `<span class="chip keyword">LinkedIn: ${escapeHtml(data.linkedin_url)}</span>` : ""}
          ${data.github_url ? `<span class="chip">GitHub: ${escapeHtml(data.github_url)}</span>` : ""}
        </div>
        ${renderProfileSummary(data.inferred_profile)}
        ${data.confidence_notes?.length ? `<div class="a2ui-section-label">Verification Notes</div>${renderList(data.confidence_notes)}` : ""}
      `;
    } else if (type === "pdf_revision_card") {
      bodyHtml += `
        <p>Parsed <strong>${escapeHtml(data.source_filename)}</strong> (${escapeHtml(data.page_count)} page(s)).</p>
        <div class="a2ui-section-label">Identified Resume Gaps</div>
        ${renderList(data.identified_gaps)}
        ${renderProfileSummary(data.extracted_profile)}
      `;
    } else if (type === "hitl_approval_card") {
      const se = data.self_eval || {};
      bodyHtml += `
        <div class="chip-list">
          <span class="badge ${se.passed ? "badge-success" : "badge-warning"}">ATS Score: ${escapeHtml(se.ats_score ?? 0)}/100</span>
          <span class="badge ${se.template_compliant ? "badge-success" : "badge-danger"}">Template Compliant: ${se.template_compliant ? "Yes" : "No"}</span>
          <span class="badge ${se.security_clean ? "badge-success" : "badge-danger"}">Security Clean: ${se.security_clean ? "Yes" : "No"}</span>
        </div>
        ${renderProfileSummary(data.profile)}
        ${se.feedback?.length ? `<div class="a2ui-section-label">Self-Eval Feedback</div>${renderList(se.feedback)}` : ""}
      `;
    } else if (type === "compiled_resume_card") {
      const se = data.self_eval || {};
      const pdfUrl = safeArtifactUrl(data.pdf_url, "pdf");
      bodyHtml += `
        <div class="chip-list">
          <span class="badge badge-success">Pages: ${escapeHtml(data.page_count ?? 1)}</span>
          <span class="badge badge-pro">ATS Score: ${escapeHtml(se.ats_score ?? 0)}/100</span>
          <span class="badge ${se.security_clean ? "badge-success" : "badge-danger"}">Security Verified</span>
        </div>
        ${pdfUrl.startsWith("/api/artifacts/") ? `<iframe class="pdf-preview-frame" src="${escapeHtml(pdfUrl)}" title="Compiled Resume PDF"></iframe>` : ""}
        ${data.latex_source ? `<details class="latex-details"><summary>View LaTeX Source (.tex)</summary><pre class="code-block"><code>${escapeHtml(data.latex_source)}</code></pre></details>` : ""}
      `;
    } else if (type === "context_compaction_banner") {
      bodyHtml += `
        <p>${escapeHtml(data.summary_preview || "")}</p>
        <div class="chip-list">
          <span class="chip">Before: ${escapeHtml(data.tokens_before)} tokens</span>
          <span class="chip">After: ${escapeHtml(data.tokens_after)} tokens</span>
          <span class="chip">Summarized turns: ${escapeHtml(data.turns_summarized)}</span>
          <span class="chip">Sliding window kept: ${escapeHtml(data.sliding_window_kept)}</span>
        </div>
      `;
    } else if (type === "error_recovery_card") {
      bodyHtml += `
        <p><strong>${escapeHtml(data.message || "Operation could not be completed.")}</strong></p>
        <div class="recovery-box">
          <strong>Recovery Guidance:</strong> ${escapeHtml(data.recovery_instructions || "")}
        </div>
      `;
    }

    card.innerHTML = bodyHtml;
    const actionsBar = buildActionControls(surface);
    if (actionsBar) {
      card.appendChild(actionsBar);
    }

    els.stream.appendChild(card);
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function applyApiResponse(payload) {
    if (!payload || typeof payload !== "object") return;
    if (payload.session_id) {
      state.sessionId = payload.session_id;
      els.sessionIndicator.textContent = `Session: ${state.sessionId.slice(0, 12)}`;
    }
    if (payload.reply) {
      appendChatBubble("assistant", payload.reply);
    }
    if (Array.isArray(payload.surfaces)) {
      for (const surface of payload.surfaces) {
        renderSurface(surface);
      }
    }
    if (payload.context_metrics) {
      updateContextMetrics(payload.context_metrics);
    }
    if (state.drawerOpen) {
      void loadObservabilityTab(state.activeTab);
    }
  }

  async function handleSurfaceAction(act, surface, buttonEl) {
    if (state.busy) return;
    const actionName = act.action;
    const gateId = act.gate_id || surface?.data?.gate_id || "";

    if (actionName === "request_revision" && !els.prompt.value.trim()) {
      els.prompt.focus();
      els.prompt.placeholder = "Type your requested revisions here and click Run Agentic Workflow...";
    }

    setBusy(true);
    if (buttonEl) buttonEl.disabled = true;
    try {
      const response = await fetch("/api/a2ui/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          action: actionName,
          gate_id: gateId,
          payload: {
            revision_notes: els.prompt.value.trim(),
          },
        }),
      });
      const data = await response.json();
      applyApiResponse(data);
    } catch (err) {
      appendChatBubble("assistant", `Error executing action: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function submitWorkflow(event) {
    event.preventDefault();
    if (state.busy) return;

    const file = els.pdfUpload.files && els.pdfUpload.files[0];
    const message = els.prompt.value.trim();
    const jobTitle = els.jobTitle.value.trim();
    const company = els.company.value.trim();
    const candidateName = els.candidateName.value.trim();

    setBusy(true);
    try {
      if (file) {
        appendChatBubble("user", `Uploaded PDF: ${file.name}${message ? ` — ${message}` : ""}`);
        const formData = new FormData();
        formData.append("file", file);
        formData.append("session_id", state.sessionId);
        formData.append("revision_goals", message);
        formData.append("job_title", jobTitle);
        formData.append("company", company);

        const response = await fetch("/api/upload-pdf", {
          method: "POST",
          body: formData,
        });
        const data = await response.json();
        applyApiResponse(data);
        els.pdfUpload.value = "";
        els.clearPdfBtn.classList.add("hidden");
        els.pdfStatus.textContent = "PDF uploaded and parsed. Enter further instructions or click an action below.";
      } else {
        const displayPrompt =
          message ||
          [
            jobTitle ? `Target Role: ${jobTitle}` : "",
            company ? `Company: ${company}` : "",
            candidateName ? `Candidate: ${candidateName}` : "",
          ]
            .filter(Boolean)
            .join(" | ") ||
          "Generate tailored resume";

        appendChatBubble("user", displayPrompt);
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: state.sessionId,
            message,
            job_title: jobTitle,
            company,
            candidate_name: candidateName,
          }),
        });
        const data = await response.json();
        applyApiResponse(data);
      }
      els.prompt.value = "";
    } catch (err) {
      appendChatBubble("assistant", `Request failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function loadObservabilityTab(tabName) {
    const panel = els.tabPanels[tabName];
    if (!panel) return;

    try {
      if (tabName === "cards") {
        const res = await fetch("/api/a2a/cards");
        const data = await res.json();
        const cards = Array.isArray(data.cards) ? data.cards : [];
        if (cards.length === 0) {
          panel.innerHTML = `<p class="drawer-empty">No A2A agent cards available.</p>`;
          return;
        }
        panel.innerHTML = cards
          .map(
            (card) => `
            <div class="telemetry-item">
              <h4>${escapeHtml(card.name || "Agent")}</h4>
              <div>${escapeHtml(card.description || "")}</div>
              <div class="mono">${escapeHtml(card.url || "")}</div>
              ${renderChips((card.skills || []).map((s) => s.name || s.id || s))}
            </div>
          `
          )
          .join("");
      } else if (tabName === "traces") {
        const res = await fetch("/api/observability/traces");
        const data = await res.json();
        const spans = Array.isArray(data.spans) ? data.spans : [];
        if (spans.length === 0) {
          panel.innerHTML = `<p class="drawer-empty">No OpenTelemetry spans recorded yet.</p>`;
          return;
        }
        panel.innerHTML = spans
          .slice(0, 30)
          .map(
            (span) => `
            <div class="telemetry-item">
              <h4>${escapeHtml(span.name || "span")}</h4>
              <div class="mono">trace_id: ${escapeHtml(span.trace_id || "")}</div>
              <div>Duration: <strong>${escapeHtml(span.duration_ms ?? 0)} ms</strong> &bull; Status: ${escapeHtml(span.status || "OK")}</div>
            </div>
          `
          )
          .join("");
      } else if (tabName === "logs") {
        const res = await fetch("/api/observability/logs");
        const data = await res.json();
        const logs = Array.isArray(data.logs) ? data.logs : [];
        if (logs.length === 0) {
          panel.innerHTML = `<p class="drawer-empty">No PII-redacted logs recorded yet.</p>`;
          return;
        }
        panel.innerHTML = logs
          .slice(0, 30)
          .map(
            (entry) => `
            <div class="telemetry-item">
              <h4>${escapeHtml(entry.event || entry.intent || "event")}</h4>
              <pre class="code-block">${escapeHtml(JSON.stringify(entry, null, 2))}</pre>
            </div>
          `
          )
          .join("");
      }
    } catch (err) {
      panel.innerHTML = `<p class="drawer-empty">Failed to load telemetry: ${escapeHtml(err.message)}</p>`;
    }
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    for (const btn of els.tabButtons) {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    }
    for (const [key, panel] of Object.entries(els.tabPanels)) {
      panel.classList.toggle("hidden", key !== tabName);
      panel.classList.toggle("active", key === tabName);
    }
    void loadObservabilityTab(tabName);
  }

  function toggleDrawer() {
    state.drawerOpen = !state.drawerOpen;
    els.drawer.classList.toggle("hidden", !state.drawerOpen);
    els.toggleDrawerBtn.setAttribute("aria-expanded", String(state.drawerOpen));
    if (state.drawerOpen) {
      void loadObservabilityTab(state.activeTab);
    }
  }

  els.pdfUpload.addEventListener("change", () => {
    const file = els.pdfUpload.files && els.pdfUpload.files[0];
    if (file) {
      els.clearPdfBtn.classList.remove("hidden");
      els.pdfStatus.textContent = `Selected PDF: ${file.name} (${Math.round(file.size / 1024)} KB)`;
    } else {
      els.clearPdfBtn.classList.add("hidden");
      els.pdfStatus.textContent =
        "Upload an existing PDF to parse gaps and revise, or leave blank to synthesize from public profile.";
    }
  });

  els.clearPdfBtn.addEventListener("click", () => {
    els.pdfUpload.value = "";
    els.clearPdfBtn.classList.add("hidden");
    els.pdfStatus.textContent =
      "Upload an existing PDF to parse gaps and revise, or leave blank to synthesize from public profile.";
  });

  els.form.addEventListener("submit", submitWorkflow);
  els.toggleDrawerBtn.addEventListener("click", toggleDrawer);
  els.refreshObsBtn.addEventListener("click", () => void loadObservabilityTab(state.activeTab));
  for (const btn of els.tabButtons) {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }
})();
