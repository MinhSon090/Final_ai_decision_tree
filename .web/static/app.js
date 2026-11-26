(function () {
  "use strict";

  const PALETTE = ["#2E4F6E", "#7A5C43", "#3F6A58", "#8A4B56", "#5B5878", "#6B7280"];
  const GRID_COLOR = "#ECEEF1";
  const TEXT_COLOR = "#16181D";
  const MUTED_COLOR = "#5C6370";

  const PLOTLY_CONFIG = {
    displayModeBar: false,
    responsive: true,
  };

  const state = {
    datasets: [],
    comparison: null,
    selectedDatasetId: null,
    activeTab: "comparison",
    previewOpen: false,
    columnSearch: "",
    treeZoom: 1.0,
    isTraining: false,
    isUploading: false,
    toastTimer: null,
    patchTimer: null,
  };

  const dom = {};
  const ID_LIST = [
    "header-status",
    "btn-load-samples",
    "btn-train-all",
    "dropzone",
    "file-input",
    "upload-feedback",
    "dataset-count",
    "dataset-list",
    "dataset-config-panel",
    "config-dataset-name",
    "select-target",
    "target-summary-badge",
    "binarize-wrap",
    "chk-binarize",
    "binarize-controls",
    "input-threshold",
    "input-low-label",
    "input-high-label",
    "focus-class-wrap",
    "select-focus-class",
    "column-search",
    "dropped-count-badge",
    "btn-clear-drops",
    "drop-columns-chips",
    "btn-toggle-preview",
    "data-preview-wrap",
    "tree-config-panel",
    "chk-unlimited-depth",
    "input-max-depth",
    "input-min-samples-leaf",
    "input-ccp-alpha",
    "select-criterion",
    "select-class-weight",
    "input-test-size",
    "input-folds",
    "input-repeats",
    "chk-apply-all",
    "btn-train-selected",
    "btn-train-pending",
    "toast-banner",
    "empty-state",
    "results-shell",
    "view-tabs",
    "comparison-view",
    "cmp-insights",
    "cmp-table-wrap",
    "cmp-chart-metrics",
    "cmp-chart-generalization",
    "cmp-chart-roc",
    "cmp-chart-pr",
    "cmp-chart-features",
    "individual-view",
    "ind-header-title",
    "ind-header-meta",
    "btn-download-csv",
    "ind-warnings",
    "ind-insights",
    "ind-kpi-grid",
    "ind-chart-cm",
    "ind-chart-importance",
    "ind-chart-roc",
    "ind-chart-pr",
    "ind-chart-learning",
    "btn-tree-zoom-out",
    "btn-tree-zoom-reset",
    "btn-tree-zoom-in",
    "ind-tree-canvas",
    "ind-rules-list",
    "ind-metrics-table",
  ];

  function cacheDom() {
    for (const id of ID_LIST) {
      dom[id] = document.getElementById(id);
    }
  }

  // ---------- Utilities ----------
  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function setVisible(el, visible) {
    if (!el) return;
    el.classList.toggle("is-hidden", !visible);
  }

  function fmtPct(val, decimals = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    const pct = Math.abs(num) <= 1.0001 ? num * 100 : num;
    return `${pct.toFixed(decimals)}%`;
  }

  function fmtNum(val, decimals = 3) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toFixed(decimals);
  }

  function fmtInt(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toLocaleString("en-US");
  }

  function getDatasetById(id) {
    return state.datasets.find((d) => String(d.id) === String(id)) || null;
  }

  function getConfig(ds) {
    return (ds && ds.config) || {};
  }

  function getSchema(ds) {
    return (ds && ds.schema) || {};
  }

  function getTargetInfo(ds) {
    return (ds && ds.target_info) || {};
  }

  function getColumnsList(ds) {
    const cols = getSchema(ds).columns;
    if (!Array.isArray(cols)) return [];
    return cols.map((c) => (typeof c === "string" ? c : c.name)).filter(Boolean);
  }

  function getDatasetStatus(ds) {
    if (!ds) return "ready";
    return String(ds.status || "ready").toLowerCase();
  }

  function isDatasetTrained(ds) {
    return Boolean(ds && ds.result);
  }

  function isDatasetPending(ds) {
    return Boolean(ds && getDatasetStatus(ds) !== "trained");
  }

  function showToast(message, tone = "info", durationMs = 6000) {
    const banner = dom["toast-banner"];
    if (!banner) return;
    if (state.toastTimer) {
      clearTimeout(state.toastTimer);
      state.toastTimer = null;
    }
    const clsMap = {
      error: "is-error",
      success: "is-success",
      warning: "is-warning",
      info: "",
    };
    banner.className = `toast-banner ${clsMap[tone] || ""}`.trim();
    banner.innerHTML = `
      <span>${escapeHtml(message)}</span>
      <button type="button" class="btn btn-ghost btn-sm" aria-label="Dismiss message">Dismiss</button>
    `;
    const closeBtn = banner.querySelector("button");
    if (closeBtn) closeBtn.addEventListener("click", hideToast);
    setVisible(banner, true);
    if (durationMs > 0) {
      state.toastTimer = setTimeout(hideToast, durationMs);
    }
  }

  function hideToast() {
    if (state.toastTimer) {
      clearTimeout(state.toastTimer);
      state.toastTimer = null;
    }
    setVisible(dom["toast-banner"], false);
  }

  function setUploadFeedback(message, tone = "info") {
    const el = dom["upload-feedback"];
    if (!el) return;
    el.style.color =
      tone === "error" ? "var(--rose)" : tone === "success" ? "var(--sage)" : "var(--ink-secondary)";
    el.textContent = message;
  }

  async function apiFetch(url, options = {}) {
    const response = await fetch(url, options);
    let data = {};
    const ct = response.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      data = await response.json();
    } else {
      const text = await response.text();
      if (!response.ok) throw new Error(text || `Request failed (${response.status})`);
    }
    if (!response.ok) {
      throw new Error(data.error || data.message || `Request failed (${response.status})`);
    }
    return data;
  }

  function applyServerState(payload) {
    if (!payload) return;
    if (Array.isArray(payload.datasets)) state.datasets = payload.datasets;
    if ("comparison" in payload) state.comparison = payload.comparison;
  }

  // ---------- Plotly Helpers ----------
  function baseLayout(overrides = {}) {
    return Object.assign(
      {
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        font: {
          family: 'Inter, "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif',
          size: 12,
          color: TEXT_COLOR,
        },
        margin: { l: 56, r: 24, t: 20, b: 54 },
        xaxis: {
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
          linecolor: "#D1D5DB",
          automargin: true,
        },
        yaxis: {
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
          linecolor: "#D1D5DB",
          automargin: true,
        },
        legend: {
          orientation: "h",
          y: -0.22,
          x: 0,
          font: { size: 11, color: MUTED_COLOR },
        },
        hoverlabel: {
          bgcolor: "#16181D",
          bordercolor: "#16181D",
          font: { color: "#FFFFFF", size: 12 },
        },
      },
      overrides
    );
  }

  function purgeAndEmptyChart(el, message) {
    if (!el) return;
    if (typeof Plotly !== "undefined") {
      try {
        Plotly.purge(el);
      } catch (_) {
        // ignore uninitialized slot
      }
    }
    el.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;min-height:280px;color:var(--ink-secondary);font-size:13px;text-align:center;padding:16px;">${escapeHtml(
      message
    )}</div>`;
  }

  function renderPlot(el, traces, layout) {
    if (!el) return;
    if (typeof Plotly === "undefined") {
      purgeAndEmptyChart(el, "Plotly library failed to load.");
      return;
    }
    el.innerHTML = "";
    Plotly.newPlot(el, traces, layout, PLOTLY_CONFIG);
  }

  function resizeVisiblePlots() {
    if (typeof Plotly === "undefined") return;
    const container = state.activeTab === "comparison" ? dom["comparison-view"] : dom["individual-view"];
    if (!container) return;
    container.querySelectorAll(".plotly-slot").forEach((slot) => {
      if (slot.classList.contains("js-plotly-plot") && slot.offsetParent !== null) {
        try {
          Plotly.Plots.resize(slot);
        } catch (_) {
          // ignore
        }
      }
    });
  }

  // ---------- API Actions ----------
  async function loadInitialState() {
    try {
      const data = await apiFetch("/api/state");
      applyServerState(data);
      if (state.datasets.length > 0 && !getDatasetById(state.selectedDatasetId)) {
        state.selectedDatasetId = state.datasets[0].id;
      }
      const trained = state.datasets.filter(isDatasetTrained);
      if (state.comparison && trained.length >= 2) {
        state.activeTab = "comparison";
      } else if (trained.length >= 1) {
        state.activeTab = trained[0].id;
      }
      renderAll();
    } catch (err) {
      showToast(`Failed to load workspace state: ${err.message}`, "error");
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f && f.name.toLowerCase().endsWith(".csv"));
    if (files.length === 0) {
      setUploadFeedback("Please select one or more .csv files.", "error");
      return;
    }

    const formData = new FormData();
    for (const file of files) {
      formData.append("files", file);
    }

    state.isUploading = true;
    setUploadFeedback(`Uploading ${files.length} file${files.length > 1 ? "s" : ""}...`, "info");

    try {
      const data = await apiFetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      applyServerState(data);

      const added = Array.isArray(data.added) ? data.added : [];
      const errors = Array.isArray(data.errors) ? data.errors : [];

      if (added.length > 0) {
        state.selectedDatasetId = added[0].id;
        state.columnSearch = "";
        state.previewOpen = false;
      } else if (!getDatasetById(state.selectedDatasetId) && state.datasets.length > 0) {
        state.selectedDatasetId = state.datasets[0].id;
      }

      const feedbackParts = [];
      if (added.length > 0) {
        feedbackParts.push(`Added ${added.length} dataset${added.length > 1 ? "s" : ""}`);
      }
      if (errors.length > 0) {
        const errText = errors.join("; ");
        feedbackParts.push(`Errors: ${errText}`);
        showToast(errText, "error", 8000);
      } else if (added.length > 0) {
        showToast(`Uploaded ${added.map((d) => d.name).join(", ")}. Review target & columns, then train.`, "success");
      }

      setUploadFeedback(feedbackParts.join(" · ") || "Upload complete.", errors.length > 0 ? "error" : "success");
      renderAll();
    } catch (err) {
      setUploadFeedback(err.message, "error");
      showToast(`Upload failed: ${err.message}`, "error");
    } finally {
      state.isUploading = false;
      if (dom["file-input"]) dom["file-input"].value = "";
    }
  }

  async function loadSamples() {
    const btn = dom["btn-load-samples"];
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Loading...";
    }
    try {
      const data = await apiFetch("/api/load-samples", { method: "POST" });
      applyServerState(data);
      const added = Array.isArray(data.added) ? data.added : [];
      if (added.length > 0) {
        state.selectedDatasetId = added[0].id;
        state.columnSearch = "";
        state.previewOpen = false;
        setUploadFeedback(`Loaded ${added.length} UCI sample dataset${added.length > 1 ? "s" : ""}.`, "success");
        showToast(`Loaded ${added.map((d) => d.name).join(", ")}.`, "success");
      } else {
        if (!getDatasetById(state.selectedDatasetId) && state.datasets.length > 0) {
          state.selectedDatasetId = state.datasets[0].id;
        }
        setUploadFeedback("UCI sample datasets are already in your queue.", "info");
      }
      renderAll();
    } catch (err) {
      showToast(`Failed to load samples: ${err.message}`, "error");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Load UCI Samples";
      }
    }
  }

  async function deleteDataset(datasetId) {
    try {
      const data = await apiFetch(`/api/datasets/${encodeURIComponent(datasetId)}`, {
        method: "DELETE",
      });
      applyServerState(data);
      if (String(state.selectedDatasetId) === String(datasetId)) {
        state.selectedDatasetId = state.datasets.length > 0 ? state.datasets[0].id : null;
        state.columnSearch = "";
        state.previewOpen = false;
      }
      const trained = state.datasets.filter(isDatasetTrained);
      if (String(state.activeTab) === String(datasetId)) {
        state.activeTab = state.comparison && trained.length >= 2 ? "comparison" : trained[0]?.id || "comparison";
      } else if (state.activeTab === "comparison" && (!state.comparison || trained.length < 2)) {
        state.activeTab = trained[0]?.id || "comparison";
      }
      renderAll();
    } catch (err) {
      showToast(`Failed to remove dataset: ${err.message}`, "error");
    }
  }

  function buildConfigPayload(ds) {
    const cfg = getConfig(ds);
    const unlimited = Boolean(dom["chk-unlimited-depth"]?.checked);
    const maxDepthVal = Number(dom["input-max-depth"]?.value);
    const minLeafVal = Number(dom["input-min-samples-leaf"]?.value);
    const ccpVal = Number(dom["input-ccp-alpha"]?.value);
    const testSizeVal = Number(dom["input-test-size"]?.value);
    const foldsVal = Number(dom["input-folds"]?.value);
    const repeatsVal = Number(dom["input-repeats"]?.value);
    const threshVal = Number(dom["input-threshold"]?.value);

    const treeConfig = {
      max_depth: unlimited ? null : Number.isFinite(maxDepthVal) && maxDepthVal >= 1 ? Math.round(maxDepthVal) : 4,
      min_samples_leaf: Number.isFinite(minLeafVal) && minLeafVal >= 1 ? Math.round(minLeafVal) : 1,
      ccp_alpha: Number.isFinite(ccpVal) && ccpVal >= 0 ? ccpVal : 0,
      criterion: dom["select-criterion"]?.value || "gini",
      class_weight: dom["select-class-weight"]?.value === "balanced" ? "balanced" : "none",
      test_size: Number.isFinite(testSizeVal) && testSizeVal > 0 && testSizeVal < 1 ? testSizeVal : 0.2,
      folds: Number.isFinite(foldsVal) && foldsVal >= 2 ? Math.round(foldsVal) : 5,
      repeats: Number.isFinite(repeatsVal) && repeatsVal >= 1 ? Math.round(repeatsVal) : 1,
    };

    return {
      target_column: dom["select-target"]?.value || cfg.target_column,
      drop_columns: Array.isArray(cfg.drop_columns) ? [...cfg.drop_columns] : [],
      binarize: Boolean(dom["chk-binarize"]?.checked),
      threshold: Number.isFinite(threshVal) ? threshVal : 0,
      low_label: (dom["input-low-label"]?.value || "Low").trim() || "Low",
      high_label: (dom["input-high-label"]?.value || "High").trim() || "High",
      focus_class: dom["select-focus-class"]?.value || cfg.focus_class || "",
      tree_config: treeConfig,
      apply_tree_to_all: Boolean(dom["chk-apply-all"]?.checked),
    };
  }

  async function patchDatasetConfig(datasetId, options = { syncInputs: false }) {
    const ds = getDatasetById(datasetId);
    if (!ds) return;
    const payload = buildConfigPayload(ds);
    try {
      const data = await apiFetch(`/api/datasets/${encodeURIComponent(datasetId)}/config`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      applyServerState(data);
      renderHeader();
      renderDatasetList();
      renderTrainButtons();
      if (options.syncInputs) {
        renderDatasetConfigPanel();
        renderTreeConfigPanel();
      } else {
        const updated = getDatasetById(datasetId);
        if (updated) {
          updateTargetSummaryBadge(updated);
          renderBinarizeAndFocusVisibility(updated);
          renderDropChips(updated);
        }
      }
      if (state.datasets.some(isDatasetTrained)) {
        renderViewTabs(
          state.datasets.filter(isDatasetTrained),
          Boolean(state.comparison) && state.datasets.filter(isDatasetTrained).length >= 2
        );
      }
    } catch (err) {
      showToast(`Configuration update failed: ${err.message}`, "error");
    }
  }

  function scheduleConfigPatch(datasetId, options = { syncInputs: false }) {
    if (state.patchTimer) clearTimeout(state.patchTimer);
    state.patchTimer = setTimeout(() => {
      state.patchTimer = null;
      patchDatasetConfig(datasetId, options);
    }, 250);
  }

  async function runTraining(mode) {
    if (state.isTraining) return;
    if (state.patchTimer) {
      clearTimeout(state.patchTimer);
      state.patchTimer = null;
      if (state.selectedDatasetId) {
        await patchDatasetConfig(state.selectedDatasetId, { syncInputs: false });
      }
    }

    let body = {};
    let activeBtn = dom["btn-train-pending"];
    if (mode === "all") {
      body = { all: true };
      activeBtn = dom["btn-train-all"];
    } else if (mode === "selected") {
      if (!state.selectedDatasetId) return;
      body = { dataset_ids: [state.selectedDatasetId] };
      activeBtn = dom["btn-train-selected"];
    } else {
      body = {};
      activeBtn = dom["btn-train-pending"];
    }

    const prevTrainedCount = state.datasets.filter(isDatasetTrained).length;
    const origLabel = activeBtn ? activeBtn.textContent : "";

    state.isTraining = true;
    renderTrainButtons();
    if (activeBtn) activeBtn.textContent = "Training...";

    try {
      const data = await apiFetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      applyServerState(data);

      const trainedIds = Array.isArray(data.trained_ids) ? data.trained_ids : [];
      const errorsMap = data.errors && typeof data.errors === "object" ? data.errors : {};
      const errorEntries = Object.entries(errorsMap);

      const nextTrained = state.datasets.filter(isDatasetTrained);
      const nextTrainedCount = nextTrained.length;

      if (mode === "selected" && trainedIds.length === 1) {
        const tid = trainedIds[0];
        if (String(state.activeTab) === String(tid)) {
          state.activeTab = tid;
        } else if (prevTrainedCount < 2 && nextTrainedCount >= 2 && state.comparison) {
          state.activeTab = "comparison";
        } else {
          state.activeTab = tid;
        }
      } else if (nextTrainedCount >= 2 && state.comparison) {
        if (prevTrainedCount < 2 || trainedIds.length > 1 || state.activeTab === "comparison") {
          state.activeTab = "comparison";
        } else if (trainedIds.length === 1) {
          state.activeTab = trainedIds[0];
        }
      } else if (trainedIds.length === 1) {
        state.activeTab = trainedIds[0];
      } else if (nextTrainedCount === 1) {
        state.activeTab = nextTrained[0].id;
      }

      if (errorEntries.length > 0) {
        const msg = errorEntries
          .map(([id, err]) => {
            const ds = getDatasetById(id);
            return `${ds ? ds.name : id}: ${err}`;
          })
          .join(" | ");
        showToast(`Training completed with errors — ${msg}`, "error", 9000);
      } else if (trainedIds.length > 0) {
        showToast(
          `Successfully trained ${trainedIds.length} dataset${trainedIds.length > 1 ? "s" : ""}.`,
          "success"
        );
      } else {
        showToast("All datasets are already up to date.", "info");
      }

      renderAll();
    } catch (err) {
      showToast(`Training failed: ${err.message}`, "error", 8000);
    } finally {
      state.isTraining = false;
      if (activeBtn && origLabel) activeBtn.textContent = origLabel;
      renderTrainButtons();
    }
  }

  // ---------- Rendering: Header, Sidebar & Config ----------
  function renderAll() {
    renderHeader();
    renderDatasetList();
    renderDatasetConfigPanel();
    renderTreeConfigPanel();
    renderTrainButtons();
    renderMainStage();
  }

  function renderHeader() {
    const total = state.datasets.length;
    const trained = state.datasets.filter(isDatasetTrained).length;
    const pending = state.datasets.filter(isDatasetPending).length;

    if (dom["header-status"]) {
      let txt = `${total} dataset${total === 1 ? "" : "s"} · ${trained} trained`;
      if (pending > 0 && trained > 0) txt += ` · ${pending} pending`;
      dom["header-status"].textContent = txt;
    }
    if (dom["dataset-count"]) {
      dom["dataset-count"].textContent = String(total);
    }
  }

  function renderTrainButtons() {
    const pendingCount = state.datasets.filter(isDatasetPending).length;
    const hasDatasets = state.datasets.length > 0;
    const selected = getDatasetById(state.selectedDatasetId);

    if (dom["btn-train-all"]) {
      dom["btn-train-all"].disabled = state.isTraining || !hasDatasets;
      if (!state.isTraining) dom["btn-train-all"].textContent = "Train All";
    }
    if (dom["btn-train-selected"]) {
      dom["btn-train-selected"].disabled = state.isTraining || !selected;
      if (!state.isTraining) dom["btn-train-selected"].textContent = "Train Selected";
    }
    if (dom["btn-train-pending"]) {
      dom["btn-train-pending"].disabled = state.isTraining || pendingCount === 0;
      if (!state.isTraining) {
        dom["btn-train-pending"].textContent =
          pendingCount > 0 ? `Train New / Modified (${pendingCount})` : "Train New / Modified";
      }
    }
  }

  function statusPillInfo(status) {
    if (status === "trained") return { label: "Trained", cls: "trained" };
    if (status === "modified") return { label: "Modified", cls: "modified" };
    if (status === "error") return { label: "Error", cls: "fit-overfit" };
    return { label: "Pending", cls: "pending" };
  }

  function renderDatasetList() {
    const list = dom["dataset-list"];
    if (!list) return;
    if (state.datasets.length === 0) {
      list.innerHTML = `<div class="muted-meta" style="padding:6px 2px;">No datasets queued yet.</div>`;
      return;
    }

    list.innerHTML = state.datasets
      .map((ds) => {
        const isSelected = String(ds.id) === String(state.selectedDatasetId);
        const status = getDatasetStatus(ds);
        const pill = statusPillInfo(status);
        const schema = getSchema(ds);
        const cfg = getConfig(ds);
        const rows = schema.rows ?? "?";
        const cols = schema.cols ?? getColumnsList(ds).length;
        const acc = ds.result?.test_scores?.accuracy;
        const accStr = acc !== undefined && acc !== null ? ` · Acc ${fmtPct(acc)}` : "";

        return `
          <div class="dataset-card ${isSelected ? "active" : ""}" data-dataset-id="${escapeHtml(ds.id)}" tabindex="0" role="button">
            <div class="dataset-card-top">
              <span class="dataset-card-title" title="${escapeHtml(ds.name)}">${escapeHtml(ds.name)}</span>
              <div style="display:inline-flex;align-items:center;gap:4px;flex-shrink:0;">
                <span class="status-pill ${pill.cls}">${escapeHtml(pill.label)}</span>
                <button type="button" class="btn-danger-ghost" data-delete-id="${escapeHtml(ds.id)}" title="Remove dataset" aria-label="Remove ${escapeHtml(ds.name)}">&times;</button>
              </div>
            </div>
            <div class="dataset-card-meta">
              <span>${fmtInt(rows)} rows × ${fmtInt(cols)} cols</span>
              <span>Target: <strong>${escapeHtml(cfg.target_column || "—")}</strong>${escapeHtml(accStr)}</span>
            </div>
            ${ds.error ? `<div style="font-size:11.5px;color:var(--rose);">${escapeHtml(ds.error)}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  function updateTargetSummaryBadge(ds) {
    const badge = dom["target-summary-badge"];
    if (!badge || !ds) return;
    const ti = getTargetInfo(ds);
    const classes = Array.isArray(ti.classes) ? ti.classes : [];
    if (ti.error) {
      badge.textContent = `${classes.length} class${classes.length === 1 ? "" : "es"} (invalid)`;
      badge.className = "status-pill fit-overfit";
      return;
    }
    const kind = ti.task_type === "binary" ? "Binary" : "Multiclass";
    badge.textContent = classes.length ? `${kind} · ${classes.length} classes` : "—";
    badge.className = `status-pill ${statusPillInfo(getDatasetStatus(ds)).cls}`;
  }

  function renderBinarizeAndFocusVisibility(ds) {
    const cfg = getConfig(ds);
    const ti = getTargetInfo(ds);
    const canBinarize = Boolean(ti.can_binarize || cfg.binarize);

    setVisible(dom["binarize-wrap"], canBinarize);
    if (dom["chk-binarize"]) {
      dom["chk-binarize"].checked = Boolean(cfg.binarize);
    }
    setVisible(dom["binarize-controls"], canBinarize && Boolean(cfg.binarize));

    const classes = Array.isArray(ti.classes) ? ti.classes : [];
    const showFocus = classes.length === 2;
    setVisible(dom["focus-class-wrap"], showFocus);
    if (dom["select-focus-class"] && showFocus) {
      const currentFocus = cfg.focus_class || classes[0] || "";
      dom["select-focus-class"].innerHTML = classes
        .map((cls) => {
          const val = String(cls);
          return `<option value="${escapeHtml(val)}" ${val === String(currentFocus) ? "selected" : ""}>${escapeHtml(
            val
          )}</option>`;
        })
        .join("");
    }
  }

  function renderDropChips(ds) {
    const container = dom["drop-columns-chips"];
    if (!container || !ds) return;
    const cfg = getConfig(ds);
    const cols = getColumnsList(ds).filter((c) => c !== cfg.target_column);
    const droppedSet = new Set(Array.isArray(cfg.drop_columns) ? cfg.drop_columns : []);
    const query = state.columnSearch.trim().toLowerCase();
    const filtered = query ? cols.filter((c) => c.toLowerCase().includes(query)) : cols;

    if (dom["dropped-count-badge"]) {
      dom["dropped-count-badge"].textContent = `${droppedSet.size} dropped`;
    }
    if (dom["btn-clear-drops"]) {
      dom["btn-clear-drops"].disabled = droppedSet.size === 0;
    }

    if (filtered.length === 0) {
      container.innerHTML = `<span class="muted-meta">${
        cols.length === 0 ? "No feature columns available." : "No columns match filter."
      }</span>`;
      return;
    }

    container.innerHTML = filtered
      .map((col) => {
        const isDropped = droppedSet.has(col);
        return `<button type="button" class="chip ${isDropped ? "dropped" : ""}" data-col="${escapeHtml(col)}" title="${
          isDropped ? "Click to restore column" : "Click to exclude column"
        }">${escapeHtml(col)}</button>`;
      })
      .join("");
  }

  function renderPreviewTable(ds) {
    const wrap = dom["data-preview-wrap"];
    if (!wrap) return;
    setVisible(wrap, state.previewOpen);
    if (dom["btn-toggle-preview"]) {
      dom["btn-toggle-preview"].textContent = state.previewOpen ? "Hide preview" : "Preview 5 rows";
    }
    if (!state.previewOpen || !ds) return;

    const preview = getSchema(ds).preview;
    const cols = getColumnsList(ds);
    if (!Array.isArray(preview) || preview.length === 0 || cols.length === 0) {
      wrap.innerHTML = `<div class="muted-meta" style="padding:8px;">No preview rows available.</div>`;
      return;
    }

    const cfg = getConfig(ds);
    const droppedSet = new Set(Array.isArray(cfg.drop_columns) ? cfg.drop_columns : []);
    const thead = cols
      .map((col) => {
        const tag = col === cfg.target_column ? " (target)" : droppedSet.has(col) ? " (dropped)" : "";
        return `<th>${escapeHtml(col + tag)}</th>`;
      })
      .join("");

    const tbody = preview
      .slice(0, 5)
      .map(
        (row) =>
          `<tr>${cols
            .map((col) => `<td>${escapeHtml(row[col] !== undefined && row[col] !== null ? row[col] : "—")}</td>`)
            .join("")}</tr>`
      )
      .join("");

    wrap.innerHTML = `<table class="data-table preview-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  }

  function renderDatasetConfigPanel() {
    const ds = getDatasetById(state.selectedDatasetId);
    const panel = dom["dataset-config-panel"];
    if (!panel) return;
    if (!ds) {
      setVisible(panel, false);
      return;
    }
    setVisible(panel, true);

    const cfg = getConfig(ds);
    const cols = getColumnsList(ds);

    if (dom["config-dataset-name"]) {
      dom["config-dataset-name"].textContent = ds.name || ds.id;
    }
    if (dom["select-target"]) {
      dom["select-target"].innerHTML = cols
        .map(
          (col) =>
            `<option value="${escapeHtml(col)}" ${col === cfg.target_column ? "selected" : ""}>${escapeHtml(col)}</option>`
        )
        .join("");
    }
    if (dom["input-threshold"]) dom["input-threshold"].value = cfg.threshold ?? 0;
    if (dom["input-low-label"]) dom["input-low-label"].value = cfg.low_label ?? "Low";
    if (dom["input-high-label"]) dom["input-high-label"].value = cfg.high_label ?? "High";
    if (dom["column-search"]) dom["column-search"].value = state.columnSearch;

    updateTargetSummaryBadge(ds);
    renderBinarizeAndFocusVisibility(ds);
    renderDropChips(ds);
    renderPreviewTable(ds);
  }

  function renderTreeConfigPanel() {
    const ds = getDatasetById(state.selectedDatasetId);
    const panel = dom["tree-config-panel"];
    if (!panel) return;
    if (!ds) {
      setVisible(panel, false);
      return;
    }
    setVisible(panel, true);

    const tc = getConfig(ds).tree_config || {};
    const unlimited = tc.max_depth === null || tc.max_depth === undefined;

    if (dom["chk-unlimited-depth"]) dom["chk-unlimited-depth"].checked = unlimited;
    if (dom["input-max-depth"]) {
      dom["input-max-depth"].disabled = unlimited;
      dom["input-max-depth"].value = unlimited ? 4 : tc.max_depth;
    }
    if (dom["input-min-samples-leaf"]) dom["input-min-samples-leaf"].value = tc.min_samples_leaf ?? 1;
    if (dom["input-ccp-alpha"]) dom["input-ccp-alpha"].value = tc.ccp_alpha ?? 0;
    if (dom["select-criterion"]) dom["select-criterion"].value = tc.criterion || "gini";
    if (dom["select-class-weight"]) {
      dom["select-class-weight"].value = tc.class_weight === "balanced" ? "balanced" : "none";
    }
    if (dom["input-test-size"]) dom["input-test-size"].value = tc.test_size ?? 0.2;
    if (dom["input-folds"]) dom["input-folds"].value = tc.folds ?? 5;
    if (dom["input-repeats"]) dom["input-repeats"].value = tc.repeats ?? 1;
  }

  // ---------- Rendering: Main Stage & Tabs ----------
  function renderMainStage() {
    const trained = state.datasets.filter(isDatasetTrained);
    if (trained.length === 0) {
      setVisible(dom["empty-state"], true);
      setVisible(dom["results-shell"], false);
      return;
    }

    setVisible(dom["empty-state"], false);
    setVisible(dom["results-shell"], true);

    const hasComparison = Boolean(state.comparison) && trained.length >= 2;
    if (state.activeTab === "comparison" && !hasComparison) {
      state.activeTab = trained[0].id;
    } else if (
      state.activeTab !== "comparison" &&
      !trained.some((d) => String(d.id) === String(state.activeTab))
    ) {
      state.activeTab = hasComparison ? "comparison" : trained[0].id;
    }

    renderViewTabs(trained, hasComparison);

    const showComparison = state.activeTab === "comparison" && hasComparison;
    setVisible(dom["comparison-view"], showComparison);
    setVisible(dom["individual-view"], !showComparison);

    if (showComparison) {
      renderComparisonView(trained);
    } else {
      const targetDs = getDatasetById(state.activeTab) || trained[0];
      renderIndividualView(targetDs);
    }

    requestAnimationFrame(() => {
      resizeVisiblePlots();
    });
  }

  function renderViewTabs(trained, hasComparison) {
    const nav = dom["view-tabs"];
    if (!nav) return;

    const tabs = [];
    if (hasComparison) {
      const active = state.activeTab === "comparison";
      tabs.push(
        `<button type="button" class="view-tab ${active ? "active" : ""}" data-tab="comparison">Comparison (${trained.length})</button>`
      );
    }

    for (const ds of trained) {
      const active = String(state.activeTab) === String(ds.id);
      const acc = ds.result?.test_scores?.accuracy;
      const modified = getDatasetStatus(ds) === "modified";
      tabs.push(`
        <button type="button" class="view-tab ${active ? "active" : ""}" data-tab="${escapeHtml(ds.id)}">
          <span>${escapeHtml(ds.name)}</span>
          ${acc !== undefined && acc !== null ? `<span class="muted-meta">${fmtPct(acc)}</span>` : ""}
          ${modified ? `<span title="Configuration changed; retrain to refresh" style="color:var(--amber);">*</span>` : ""}
        </button>
      `);
    }

    nav.innerHTML = tabs.join("");
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    if (tabId !== "comparison") {
      const ds = getDatasetById(tabId);
      if (ds && String(state.selectedDatasetId) !== String(ds.id)) {
        state.selectedDatasetId = ds.id;
        state.columnSearch = "";
        state.previewOpen = false;
        renderDatasetList();
        renderDatasetConfigPanel();
        renderTreeConfigPanel();
        renderTrainButtons();
      }
      state.treeZoom = 1.0;
    }
    renderMainStage();
  }

  // ---------- Insight Strips ----------
  function renderInsightStrips(container, insights) {
    if (!container) return;
    if (!Array.isArray(insights) || insights.length === 0) {
      container.innerHTML = "";
      return;
    }
    container.innerHTML = insights
      .map((item) => {
        if (typeof item === "string") {
          return `<div class="insight-strip">${escapeHtml(item)}</div>`;
        }
        const title = item.title || "Insight";
        const body = item.body || item.detail || "";
        const lower = `${title} ${body}`.toLowerCase();
        let toneCls = "";
        if (lower.includes("overfitting")) toneCls = "is-danger";
        else if (lower.includes("mild overfit")) toneCls = "is-warn";
        else if (lower.includes("good fit") || lower.includes("generalizes cleanest")) toneCls = "is-good";
        return `
          <article class="insight-strip ${toneCls}">
            <strong class="insight-title">${escapeHtml(title)}</strong>
            <span>${escapeHtml(body)}</span>
          </article>
        `;
      })
      .join("");
  }

  // ---------- Comparison View ----------
  function renderComparisonView(trained) {
    const cmp = state.comparison || {};
    renderInsightStrips(dom["cmp-insights"], cmp.insights);
    renderComparisonTable(cmp);
    renderComparisonMetricsChart(cmp);
    renderComparisonGeneralizationChart(cmp, trained);
    renderComparisonOverlayChart(dom["cmp-chart-roc"], cmp.roc_overlay, "roc");
    renderComparisonOverlayChart(dom["cmp-chart-pr"], cmp.pr_overlay, "pr");
    renderComparisonFeaturesChart(cmp);
  }

  function renderComparisonTable(cmp) {
    const wrap = dom["cmp-table-wrap"];
    if (!wrap) return;
    const rows = Array.isArray(cmp.rows) ? cmp.rows : [];
    const bestMap = cmp.best_by_metric || {};

    const isBest = (key, rowId) => bestMap[key] && String(bestMap[key].id) === String(rowId);

    const bestStyle = 'style="font-weight:700;color:var(--sage);background-color:var(--sage-soft);"';

    wrap.innerHTML = `
      <table class="data-table comparison-table">
        <thead>
          <tr>
            <th>Dataset</th>
            <th class="num-cell">Rows</th>
            <th class="num-cell">Features</th>
            <th class="num-cell">Holdout Acc</th>
            <th class="num-cell">Precision</th>
            <th class="num-cell">Recall</th>
            <th class="num-cell">Test F1</th>
            <th class="num-cell">CV F1 (Mean ± Std)</th>
            <th class="num-cell">ROC-AUC</th>
            <th class="num-cell">Leaves / Depth</th>
            <th class="num-cell">Train–Test Gap</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((row) => {
              const gapVal = row.train_test_f1_gap;
              const gapStr =
                gapVal !== null && gapVal !== undefined ? `${gapVal >= 0 ? "+" : ""}${(gapVal * 100).toFixed(1)} pp` : "—";
              return `
                <tr>
                  <td>
                    <button type="button" class="btn btn-ghost btn-sm" data-jump-dataset="${escapeHtml(row.id)}">
                      ${escapeHtml(row.name)}
                    </button>
                  </td>
                  <td class="num-cell">${fmtInt(row.rows)}</td>
                  <td class="num-cell">${fmtInt(row.features)}</td>
                  <td class="num-cell" ${isBest("test_accuracy", row.id) ? bestStyle : ""}>${fmtPct(row.test_accuracy)}</td>
                  <td class="num-cell">${fmtPct(row.test_precision)}</td>
                  <td class="num-cell">${fmtPct(row.test_recall)}</td>
                  <td class="num-cell" ${isBest("test_f1", row.id) ? bestStyle : ""}>${fmtPct(row.test_f1)}</td>
                  <td class="num-cell">${fmtPct(row.cv_f1)} <span class="muted-meta">± ${fmtPct(row.cv_f1_std)}</span></td>
                  <td class="num-cell" ${isBest("roc_auc", row.id) ? bestStyle : ""}>${
                row.roc_auc !== null && row.roc_auc !== undefined ? fmtNum(row.roc_auc, 3) : "—"
              }</td>
                  <td class="num-cell">${fmtInt(row.n_leaves)} / ${fmtInt(row.actual_depth)}</td>
                  <td class="num-cell" ${isBest("smallest_gap", row.id) ? bestStyle : ""}>${escapeHtml(gapStr)}</td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderComparisonMetricsChart(cmp) {
    const el = dom["cmp-chart-metrics"];
    const rows = Array.isArray(cmp.rows) ? cmp.rows : [];
    if (rows.length === 0) {
      purgeAndEmptyChart(el, "Train at least 2 datasets to compare metrics.");
      return;
    }

    const names = rows.map((r) => r.name);
    const metrics = [
      { key: "test_accuracy", label: "Accuracy", color: PALETTE[0] },
      { key: "test_precision", label: "Precision", color: PALETTE[1] },
      { key: "test_recall", label: "Recall", color: PALETTE[2] },
      { key: "test_f1", label: "Test F1", color: PALETTE[3] },
      { key: "roc_auc", label: "ROC-AUC", color: PALETTE[4] },
    ];

    const traces = metrics.map((m) => ({
      type: "bar",
      name: m.label,
      x: names,
      y: rows.map((r) => (r[m.key] !== null && r[m.key] !== undefined ? Number((r[m.key] * 100).toFixed(2)) : null)),
      marker: { color: m.color },
      hovertemplate: `<b>%{x}</b><br>${m.label}: %{y:.1f}%<extra></extra>`,
    }));

    renderPlot(
      el,
      traces,
      baseLayout({
        barmode: "group",
        yaxis: { title: "Score (%)", range: [0, 105], gridcolor: GRID_COLOR, zerolinecolor: GRID_COLOR },
        margin: { l: 54, r: 20, t: 18, b: 64 },
      })
    );
  }

  function renderComparisonGeneralizationChart(cmp, trained) {
    const el = dom["cmp-chart-generalization"];
    const rows = Array.isArray(cmp.rows) ? cmp.rows : [];
    if (rows.length === 0) {
      purgeAndEmptyChart(el, "No generalization data available.");
      return;
    }

    const byId = new Map(trained.map((d) => [String(d.id), d]));
    const names = rows.map((r) => r.name);
    const trainF1s = rows.map((r) => {
      const ds = byId.get(String(r.id));
      const v = ds?.result?.tree_diagnostics?.train_f1;
      return v !== null && v !== undefined ? Number((v * 100).toFixed(2)) : null;
    });
    const cvF1s = rows.map((r) => (r.cv_f1 !== null && r.cv_f1 !== undefined ? Number((r.cv_f1 * 100).toFixed(2)) : null));
    const testF1s = rows.map((r) =>
      r.test_f1 !== null && r.test_f1 !== undefined ? Number((r.test_f1 * 100).toFixed(2)) : null
    );

    const traces = [
      { type: "bar", name: "Train F1", x: names, y: trainF1s, marker: { color: PALETTE[0] } },
      { type: "bar", name: "CV F1", x: names, y: cvF1s, marker: { color: PALETTE[2] } },
      { type: "bar", name: "Test F1", x: names, y: testF1s, marker: { color: PALETTE[1] } },
    ];

    renderPlot(
      el,
      traces,
      baseLayout({
        barmode: "group",
        yaxis: { title: "F1 Score (%)", range: [0, 105], gridcolor: GRID_COLOR, zerolinecolor: GRID_COLOR },
        margin: { l: 54, r: 20, t: 18, b: 64 },
      })
    );
  }

  function renderComparisonOverlayChart(el, curves, kind) {
    if (!Array.isArray(curves) || curves.length === 0) {
      purgeAndEmptyChart(
        el,
        kind === "roc" ? "ROC overlay unavailable for current targets." : "Precision-Recall overlay unavailable."
      );
      return;
    }

    const traces = [];
    if (kind === "roc") {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [0, 1],
        y: [0, 1],
        name: "Random (0.500)",
        line: { color: "#9CA3AF", dash: "dash", width: 1.5 },
        hoverinfo: "skip",
      });
    }

    curves.forEach((curve, idx) => {
      const color = PALETTE[idx % PALETTE.length];
      const nameBase = curve.name || `Dataset ${idx + 1}`;
      if (kind === "roc") {
        const label = curve.auc !== undefined && curve.auc !== null ? `${nameBase} (AUC ${fmtNum(curve.auc, 3)})` : nameBase;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: label,
          x: curve.fpr || [],
          y: curve.tpr || [],
          line: { color, width: 2.2 },
          hovertemplate: `<b>${escapeHtml(nameBase)}</b><br>FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>`,
        });
      } else {
        const label = curve.ap !== undefined && curve.ap !== null ? `${nameBase} (AP ${fmtNum(curve.ap, 3)})` : nameBase;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: label,
          x: curve.recall || [],
          y: curve.precision || [],
          line: { color, width: 2.2 },
          hovertemplate: `<b>${escapeHtml(nameBase)}</b><br>Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>`,
        });
      }
    });

    renderPlot(
      el,
      traces,
      baseLayout({
        xaxis: { title: kind === "roc" ? "False Positive Rate" : "Recall", range: [0, 1.02], gridcolor: GRID_COLOR },
        yaxis: { title: kind === "roc" ? "True Positive Rate" : "Precision", range: [0, 1.04], gridcolor: GRID_COLOR },
        margin: { l: 56, r: 20, t: 18, b: 64 },
      })
    );
  }

  function renderComparisonFeaturesChart(cmp) {
    const el = dom["cmp-chart-features"];
    const groups = (Array.isArray(cmp.top_features_by_dataset) ? cmp.top_features_by_dataset : []).filter(
      (g) => Array.isArray(g.features) && g.features.length > 0
    );

    if (groups.length === 0) {
      purgeAndEmptyChart(el, "No feature importance data available across datasets.");
      return;
    }

    const nCols = Math.min(groups.length, 2);
    const nRows = Math.ceil(groups.length / nCols);
    const traces = [];
    const annotations = [];
    const layoutExtras = {
      grid: { rows: nRows, columns: nCols, pattern: "independent", xgap: 0.22, ygap: 0.3 },
      showlegend: false,
      height: Math.max(320, nRows * 240),
      margin: { l: 140, r: 36, t: 36, b: 42 },
    };

    groups.forEach((group, idx) => {
      const feats = group.features.slice(0, 5).reverse();
      const axisNum = idx + 1;
      const xAxisKey = axisNum === 1 ? "xaxis" : `xaxis${axisNum}`;
      const yAxisKey = axisNum === 1 ? "yaxis" : `yaxis${axisNum}`;
      const xRef = axisNum === 1 ? "x" : `x${axisNum}`;
      const yRef = axisNum === 1 ? "y" : `y${axisNum}`;
      const color = PALETTE[idx % PALETTE.length];

      traces.push({
        type: "bar",
        orientation: "h",
        xaxis: xRef,
        yaxis: yRef,
        name: group.name,
        x: feats.map((f) => Number(((Number(f.importance) || 0) * 100).toFixed(2))),
        y: feats.map((f) => f.feature),
        text: feats.map((f) => `${((Number(f.importance) || 0) * 100).toFixed(1)}%`),
        textposition: "outside",
        cliponaxis: false,
        marker: { color },
        hovertemplate: `<b>${escapeHtml(group.name)}</b><br>%{y}: %{x:.1f}%<extra></extra>`,
      });

      layoutExtras[xAxisKey] = {
        title: idx >= groups.length - nCols ? "Importance (%)" : "",
        gridcolor: GRID_COLOR,
        zerolinecolor: GRID_COLOR,
        rangemode: "tozero",
      };
      layoutExtras[yAxisKey] = {
        automargin: true,
        gridcolor: GRID_COLOR,
      };
      annotations.push({
        text: `<b>${escapeHtml(group.name)}</b>`,
        xref: `${xRef} domain`,
        yref: `${yRef} domain`,
        x: 0,
        y: 1.13,
        xanchor: "left",
        yanchor: "bottom",
        showarrow: false,
        font: { size: 12, color: TEXT_COLOR },
      });
    });

    layoutExtras.annotations = annotations;
    renderPlot(el, traces, baseLayout(layoutExtras));
  }

  // ---------- Individual View ----------
  function renderIndividualView(ds) {
    if (!ds || !ds.result) return;
    const res = ds.result;
    const cfg = getConfig(ds);

    if (dom["ind-header-title"]) {
      dom["ind-header-title"].textContent = ds.name || "Dataset Report";
    }
    if (dom["ind-header-meta"]) {
      dom["ind-header-meta"].textContent = `Target: ${cfg.target_column} · ${fmtInt(
        res.train_samples
      )} train / ${fmtInt(res.test_samples)} test rows · ${fmtInt(res.features_raw)} features · ${
        res.cv_label || "CV"
      }`;
    }

    renderIndividualWarnings(res.warnings);
    renderInsightStrips(dom["ind-insights"], res.insights);
    renderIndividualKpis(ds, res);
    renderConfusionMatrix(res);
    renderFeatureImportanceChart(res);
    renderIndividualCurves(dom["ind-chart-roc"], res.roc_curves, "roc");
    renderIndividualCurves(dom["ind-chart-pr"], res.pr_curves, "pr");
    renderLearningCurve(res.learning_curve);
    renderTreeSvg(res.tree_svg);
    renderRulesList(res.rules, res.train_samples);
    renderUnifiedMetricsTable(res);
  }

  function renderIndividualWarnings(warnings) {
    const el = dom["ind-warnings"];
    if (!el) return;
    if (!Array.isArray(warnings) || warnings.length === 0) {
      setVisible(el, false);
      el.innerHTML = "";
      return;
    }
    setVisible(el, true);
    el.innerHTML = `
      <strong>Validation &amp; Modeling Notes</strong>
      <ul>${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>
    `;
  }

  function renderIndividualKpis(ds, res) {
    const grid = dom["ind-kpi-grid"];
    if (!grid) return;

    const ts = res.test_scores || {};
    const cv = res.cv_scores || {};
    const diag = res.tree_diagnostics || {};
    const cfg = getConfig(ds);

    const acc = ts.accuracy ?? 0;
    const totalTest = res.test_samples ?? 0;
    const correctTest = totalTest ? Math.round(acc * totalTest) : 0;

    const cvF1Mean = cv.f1?.mean;
    const cvF1Std = cv.f1?.std;
    const testF1 = ts.f1;

    const fitStatus = diag.fit_status || "Evaluated";
    const fitLower = fitStatus.toLowerCase();
    const fitPillCls = fitLower.includes("overfitting")
      ? "fit-overfit"
      : fitLower.includes("mild")
      ? "fit-mild"
      : "fit-good";

    const cells = [
      {
        label: "Holdout Test Accuracy",
        value: fmtPct(acc),
        sub: `${fmtInt(correctTest)} / ${fmtInt(totalTest)} test rows correct`,
      },
      {
        label: "CV F1 / Test F1",
        value: `${fmtPct(cvF1Mean)} / ${fmtPct(testF1)}`,
        sub: cvF1Std !== undefined ? `± ${fmtPct(cvF1Std)} (${res.cv_label || "CV"})` : "Cross-validation vs. test",
      },
      {
        label: "Precision",
        value: fmtPct(ts.precision),
        sub: res.focus_class ? `Focus class: ${res.focus_class}` : "Macro average across classes",
      },
      {
        label: "Recall",
        value: fmtPct(ts.recall),
        sub:
          ts.specificity !== null && ts.specificity !== undefined
            ? `Specificity: ${fmtPct(ts.specificity)}`
            : `Target: ${cfg.target_column}`,
      },
      {
        label: "ROC-AUC",
        value: res.roc_auc !== null && res.roc_auc !== undefined ? fmtNum(res.roc_auc, 3) : "N/A",
        sub:
          res.pr_auc !== null && res.pr_auc !== undefined
            ? `PR-AUC: ${fmtNum(res.pr_auc, 3)}`
            : "Probability ranking score",
      },
      {
        label: "Tree Size",
        value: `${fmtInt(diag.n_leaves)} leaves · d=${fmtInt(diag.actual_depth)}`,
        sub: `<span class="status-pill ${fitPillCls}">${escapeHtml(fitStatus)}</span>`,
        rawSub: true,
      },
    ];

    grid.innerHTML = cells
      .map(
        (c) => `
          <div class="kpi-cell">
            <div class="kpi-label">${escapeHtml(c.label)}</div>
            <div class="kpi-value">${escapeHtml(c.value)}</div>
            <div class="kpi-sub">${c.rawSub ? c.sub : escapeHtml(c.sub)}</div>
          </div>
        `
      )
      .join("");
  }

  function renderConfusionMatrix(res) {
    const el = dom["ind-chart-cm"];
    const cmObj = res.confusion_matrix;
    const matrix = cmObj && Array.isArray(cmObj.matrix) ? cmObj.matrix : null;
    const labels = (cmObj && Array.isArray(cmObj.labels) ? cmObj.labels : res.classes || []).map(String);

    if (!matrix || matrix.length === 0) {
      purgeAndEmptyChart(el, "Confusion matrix unavailable.");
      return;
    }

    const maxVal = Math.max(1, ...matrix.flat().map((v) => Number(v) || 0));
    const annotations = [];

    for (let i = 0; i < matrix.length; i++) {
      const rowSum = matrix[i].reduce((sum, v) => sum + (Number(v) || 0), 0) || 1;
      for (let j = 0; j < matrix[i].length; j++) {
        const val = Number(matrix[i][j]) || 0;
        const pct = (val / rowSum) * 100;
        const isDark = val / maxVal > 0.52;
        annotations.push({
          x: labels[j],
          y: labels[i],
          text: `<b>${val}</b><br>${pct.toFixed(1)}%`,
          showarrow: false,
          font: { color: isDark ? "#FFFFFF" : TEXT_COLOR, size: 12 },
        });
      }
    }

    renderPlot(
      el,
      [
        {
          type: "heatmap",
          z: matrix,
          x: labels,
          y: labels,
          showscale: false,
          colorscale: [
            [0, "#F8FAFC"],
            [0.5, "#B8CCE0"],
            [1, "#2E4F6E"],
          ],
          hovertemplate: "True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        },
      ],
      baseLayout({
        annotations,
        xaxis: { title: "Predicted Class", side: "bottom", gridcolor: GRID_COLOR },
        yaxis: { title: "True Class", autorange: "reversed", gridcolor: GRID_COLOR },
        margin: { l: 84, r: 24, t: 18, b: 56 },
      })
    );
  }

  function renderFeatureImportanceChart(res) {
    const el = dom["ind-chart-importance"];
    const items = Array.isArray(res.feature_importance) ? res.feature_importance.slice(0, 12) : [];
    if (items.length === 0) {
      purgeAndEmptyChart(el, "No feature importances reported.");
      return;
    }

    const reversed = [...items].reverse();
    const vals = reversed.map((i) => Number(((Number(i.importance) || 0) * 100).toFixed(2)));
    const maxV = Math.max(10, ...vals);

    renderPlot(
      el,
      [
        {
          type: "bar",
          orientation: "h",
          x: vals,
          y: reversed.map((i) => i.feature),
          text: vals.map((v) => `${v.toFixed(1)}%`),
          textposition: "outside",
          cliponaxis: false,
          marker: { color: PALETTE[0] },
          hovertemplate: "<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
        },
      ],
      baseLayout({
        xaxis: {
          title: "Relative Importance (%)",
          range: [0, Math.min(115, maxV * 1.18)],
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
        },
        yaxis: { automargin: true, gridcolor: GRID_COLOR },
        margin: { l: 140, r: 44, t: 18, b: 48 },
      })
    );
  }

  function renderIndividualCurves(el, rawCurves, kind) {
    const curves = Array.isArray(rawCurves) ? rawCurves : rawCurves ? [rawCurves] : [];
    if (curves.length === 0) {
      purgeAndEmptyChart(
        el,
        kind === "roc"
          ? "ROC curve unavailable for this holdout split."
          : "Precision-Recall curve unavailable for this holdout split."
      );
      return;
    }

    const traces = [];
    if (kind === "roc") {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [0, 1],
        y: [0, 1],
        name: "Random (0.500)",
        line: { color: "#9CA3AF", dash: "dash", width: 1.5 },
        hoverinfo: "skip",
      });
    }

    curves.forEach((curve, idx) => {
      const color = PALETTE[idx % PALETTE.length];
      const baseLabel = curve.label || `Class ${idx + 1}`;
      if (kind === "roc") {
        const label = curve.auc !== undefined && curve.auc !== null ? `${baseLabel} (AUC ${fmtNum(curve.auc, 3)})` : baseLabel;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: label,
          x: curve.fpr || [],
          y: curve.tpr || [],
          line: { color, width: 2.3 },
          hovertemplate: `<b>${escapeHtml(baseLabel)}</b><br>FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>`,
        });
      } else {
        const label = curve.ap !== undefined && curve.ap !== null ? `${baseLabel} (AP ${fmtNum(curve.ap, 3)})` : baseLabel;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: label,
          x: curve.recall || [],
          y: curve.precision || [],
          line: { color, width: 2.3 },
          hovertemplate: `<b>${escapeHtml(baseLabel)}</b><br>Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>`,
        });
      }
    });

    renderPlot(
      el,
      traces,
      baseLayout({
        xaxis: { title: kind === "roc" ? "False Positive Rate" : "Recall", range: [0, 1.02], gridcolor: GRID_COLOR },
        yaxis: { title: kind === "roc" ? "True Positive Rate" : "Precision", range: [0, 1.04], gridcolor: GRID_COLOR },
        margin: { l: 56, r: 20, t: 18, b: 64 },
      })
    );
  }

  function renderLearningCurve(lc) {
    const el = dom["ind-chart-learning"];
    if (!lc || !Array.isArray(lc.sizes) || lc.sizes.length === 0) {
      purgeAndEmptyChart(el, "Learning curve unavailable.");
      return;
    }

    const sizes = lc.sizes;
    const trainMean = (lc.train_mean || []).map((v) => Number((v * 100).toFixed(2)));
    const valMean = (lc.val_mean || []).map((v) => Number((v * 100).toFixed(2)));
    const trainStd = (lc.train_std || []).map((v) => v * 100);
    const valStd = (lc.val_std || []).map((v) => v * 100);

    const traces = [];
    if (trainStd.length === sizes.length) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [...sizes, ...[...sizes].reverse()],
        y: [
          ...trainMean.map((m, i) => Math.min(100, m + trainStd[i])),
          ...trainMean.map((m, i) => Math.max(0, m - trainStd[i])).reverse(),
        ],
        fill: "toself",
        fillcolor: "rgba(46, 79, 110, 0.12)",
        line: { color: "transparent" },
        showlegend: false,
        hoverinfo: "skip",
      });
    }
    if (valStd.length === sizes.length) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [...sizes, ...[...sizes].reverse()],
        y: [
          ...valMean.map((m, i) => Math.min(100, m + valStd[i])),
          ...valMean.map((m, i) => Math.max(0, m - valStd[i])).reverse(),
        ],
        fill: "toself",
        fillcolor: "rgba(63, 106, 88, 0.14)",
        line: { color: "transparent" },
        showlegend: false,
        hoverinfo: "skip",
      });
    }

    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: "Train F1",
      x: sizes,
      y: trainMean,
      line: { color: PALETTE[0], width: 2.3 },
      marker: { size: 6, color: PALETTE[0] },
      hovertemplate: "Rows: %{x}<br>Train F1: %{y:.1f}%<extra></extra>",
    });

    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: "CV F1",
      x: sizes,
      y: valMean,
      line: { color: PALETTE[2], width: 2.3 },
      marker: { size: 6, color: PALETTE[2] },
      hovertemplate: "Rows: %{x}<br>CV F1: %{y:.1f}%<extra></extra>",
    });

    renderPlot(
      el,
      traces,
      baseLayout({
        xaxis: { title: "Training Sample Size (rows)", gridcolor: GRID_COLOR },
        yaxis: { title: "F1 Score (%)", range: [0, 105], gridcolor: GRID_COLOR },
        margin: { l: 56, r: 24, t: 18, b: 64 },
      })
    );
  }

  function renderTreeSvg(svgMarkup) {
    const canvas = dom["ind-tree-canvas"];
    if (!canvas) return;
    if (!svgMarkup || typeof svgMarkup !== "string") {
      canvas.innerHTML = `<div class="muted-meta">Tree diagram unavailable.</div>`;
      return;
    }
    canvas.innerHTML = svgMarkup;
    const svg = canvas.querySelector("svg");
    if (svg) {
      let baseWidth = Number(svg.getAttribute("data-base-width"));
      if (!baseWidth) {
        const vb = svg.getAttribute("viewBox");
        if (vb) {
          const parts = vb.trim().split(/[\s,]+/).map(Number);
          if (parts.length === 4 && parts[2] > 0) baseWidth = parts[2];
        }
        if (!baseWidth) {
          const attrW = parseFloat(svg.getAttribute("width"));
          if (Number.isFinite(attrW) && attrW > 0) baseWidth = attrW;
        }
        if (!baseWidth) {
          baseWidth = svg.getBoundingClientRect().width || 800;
        }
        svg.setAttribute("data-base-width", String(baseWidth));
      }
      applyTreeZoom();
    }
  }

  function applyTreeZoom() {
    const canvas = dom["ind-tree-canvas"];
    if (!canvas) return;
    const svg = canvas.querySelector("svg");
    if (!svg) return;
    const baseWidth = Number(svg.getAttribute("data-base-width")) || 800;
    svg.style.width = `${Math.round(baseWidth * state.treeZoom)}px`;
    svg.style.height = "auto";
    svg.style.maxWidth = "none";
  }

  function adjustTreeZoom(delta, reset = false) {
    state.treeZoom = reset ? 1.0 : Math.min(2.5, Math.max(0.5, Number((state.treeZoom + delta).toFixed(2))));
    applyTreeZoom();
  }

  function renderRulesList(rules, trainSamples) {
    const container = dom["ind-rules-list"];
    if (!container) return;
    if (!Array.isArray(rules) || rules.length === 0) {
      container.innerHTML = `<div class="muted-meta">No decision rules extracted.</div>`;
      return;
    }

    const totalTrain = Number(trainSamples) || 0;

    container.innerHTML = rules
      .map((rule, idx) => {
        const conditions = Array.isArray(rule.conditions) ? rule.conditions : [];
        const samples = Number(rule.samples) || 0;
        const covPct = totalTrain > 0 ? (samples / totalTrain) * 100 : 0;
        const confPct = fmtPct(rule.confidence);

        const condHtml =
          conditions.length > 0
            ? conditions.map((c) => `<code class="rule-cond">${escapeHtml(c)}</code>`).join(" AND ")
            : `<code class="rule-cond">All rows (root leaf)</code>`;

        return `
          <article class="rule-card">
            <div class="rule-card-header">
              <span class="rule-rank">Rule ${idx + 1}</span>
              <span class="status-pill trained">Predict: <strong class="rule-outcome">${escapeHtml(
                rule.prediction
              )}</strong></span>
            </div>
            <div class="rule-body">
              <strong>IF</strong> ${condHtml} <strong>THEN</strong> predict <span class="rule-outcome">${escapeHtml(
          rule.prediction
        )}</span>
            </div>
            <div>
              <div style="height:5px;background:var(--bg-subtle);border-radius:999px;overflow:hidden;margin-bottom:8px;">
                <div style="height:100%;width:${Math.min(100, Math.max(2, covPct)).toFixed(
                  1
                )}%;background:var(--accent-primary);"></div>
              </div>
              <div class="rule-meta">
                <span>${escapeHtml(confPct)} confidence</span>
                <span>${fmtInt(samples)} samples (${covPct.toFixed(1)}%)</span>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderUnifiedMetricsTable(res) {
    const wrap = dom["ind-metrics-table"];
    if (!wrap) return;

    const cv = res.cv_scores || {};
    const ts = res.test_scores || {};
    const diag = res.tree_diagnostics || {};
    const perClass = Array.isArray(res.per_class) ? res.per_class : [];

    const sectionHeader = (title) =>
      `<tr style="background:var(--bg-subtle);"><th colspan="5" style="font-size:11px;text-transform:uppercase;letter-spacing:0.05em;color:var(--ink-secondary);">${escapeHtml(
        title
      )}</th></tr>`;

    const rows = [];
    rows.push(sectionHeader(`Aggregate Performance (${res.cv_label || "CV"} vs. Holdout Test)`));

    const agg = [
      { key: "accuracy", label: "Accuracy" },
      { key: "precision", label: "Precision" },
      { key: "recall", label: "Recall" },
      { key: "f1", label: "F1 Score" },
      { key: "specificity", label: "Specificity" },
    ];
    for (const m of agg) {
      const cvItem = cv[m.key];
      const testVal = ts[m.key];
      if (!cvItem && (testVal === null || testVal === undefined)) continue;
      const cvStr = cvItem ? `${fmtPct(cvItem.mean)} ± ${fmtPct(cvItem.std)}` : "—";
      const note = m.key === "f1" && diag.train_f1 !== undefined ? `Train F1: ${fmtPct(diag.train_f1)}` : "—";
      rows.push(`
        <tr>
          <td>${escapeHtml(m.label)}</td>
          <td class="num-cell">${escapeHtml(cvStr)}</td>
          <td class="num-cell">${fmtPct(testVal)}</td>
          <td colspan="2">${escapeHtml(note)}</td>
        </tr>
      `);
    }

    if (res.roc_auc !== null || res.pr_auc !== null) {
      rows.push(sectionHeader("Probability Ranking Metrics"));
      if (res.roc_auc !== null && res.roc_auc !== undefined) {
        rows.push(
          `<tr><td>ROC-AUC</td><td class="num-cell">—</td><td class="num-cell">${fmtNum(
            res.roc_auc,
            4
          )}</td><td colspan="2">Area under ROC curve</td></tr>`
        );
      }
      if (res.pr_auc !== null && res.pr_auc !== undefined) {
        rows.push(
          `<tr><td>PR-AUC (Average Precision)</td><td class="num-cell">—</td><td class="num-cell">${fmtNum(
            res.pr_auc,
            4
          )}</td><td colspan="2">Area under Precision-Recall curve</td></tr>`
        );
      }
    }

    if (perClass.length > 0) {
      rows.push(sectionHeader("Per-Class Holdout Breakdown"));
      rows.push(
        `<tr style="background:var(--bg-canvas);"><th>Class</th><th class="num-cell">Precision</th><th class="num-cell">Recall</th><th class="num-cell">F1 Score</th><th class="num-cell">Support</th></tr>`
      );
      for (const c of perClass) {
        rows.push(`
          <tr>
            <td><strong>${escapeHtml(c.label)}</strong></td>
            <td class="num-cell">${fmtPct(c.precision)}</td>
            <td class="num-cell">${fmtPct(c.recall)}</td>
            <td class="num-cell">${fmtPct(c.f1)}</td>
            <td class="num-cell">${fmtInt(c.support)}</td>
          </tr>
        `);
      }
    }

    rows.push(sectionHeader("Tree Complexity & Overfitting Diagnostics"));
    rows.push(
      `<tr><td>Tree Size</td><td colspan="4">${fmtInt(diag.n_leaves)} leaves · ${fmtInt(
        diag.actual_depth
      )} max depth</td></tr>`
    );
    const gapVal = diag.train_test_f1_gap;
    const gapStr = gapVal !== null && gapVal !== undefined ? `${gapVal >= 0 ? "+" : ""}${(gapVal * 100).toFixed(1)} pp` : "—";
    rows.push(
      `<tr><td>Train–Test F1 Gap</td><td colspan="4">${escapeHtml(gapStr)} · <strong>${escapeHtml(
        diag.fit_status || "—"
      )}</strong></td></tr>`
    );

    wrap.innerHTML = `
      <table class="data-table metrics-table">
        <thead>
          <tr>
            <th>Metric / Class</th>
            <th class="num-cell">Cross-Validation</th>
            <th class="num-cell">Holdout Test</th>
            <th colspan="2">Notes / Support</th>
          </tr>
        </thead>
        <tbody>${rows.join("")}</tbody>
      </table>
    `;
  }

  // ---------- Event Binding ----------
  function bindEvents() {
    if (dom["btn-load-samples"]) {
      dom["btn-load-samples"].addEventListener("click", loadSamples);
    }
    if (dom["btn-train-all"]) {
      dom["btn-train-all"].addEventListener("click", () => runTraining("all"));
    }
    if (dom["btn-train-selected"]) {
      dom["btn-train-selected"].addEventListener("click", () => runTraining("selected"));
    }
    if (dom["btn-train-pending"]) {
      dom["btn-train-pending"].addEventListener("click", () => runTraining("pending"));
    }

    if (dom["dropzone"] && dom["file-input"]) {
      dom["dropzone"].addEventListener("click", (e) => {
        if (e.target !== dom["file-input"]) dom["file-input"].click();
      });
      dom["dropzone"].addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          dom["file-input"].click();
        }
      });
      dom["dropzone"].addEventListener("dragenter", (e) => {
        e.preventDefault();
        dom["dropzone"].classList.add("is-dragover");
      });
      dom["dropzone"].addEventListener("dragover", (e) => {
        e.preventDefault();
        dom["dropzone"].classList.add("is-dragover");
      });
      dom["dropzone"].addEventListener("dragleave", (e) => {
        if (!dom["dropzone"].contains(e.relatedTarget)) {
          dom["dropzone"].classList.remove("is-dragover");
        }
      });
      dom["dropzone"].addEventListener("drop", (e) => {
        e.preventDefault();
        dom["dropzone"].classList.remove("is-dragover");
        if (e.dataTransfer && e.dataTransfer.files) uploadFiles(e.dataTransfer.files);
      });
      dom["file-input"].addEventListener("change", (e) => {
        if (e.target.files && e.target.files.length > 0) uploadFiles(e.target.files);
      });
    }

    if (dom["dataset-list"]) {
      dom["dataset-list"].addEventListener("click", (e) => {
        const delBtn = e.target.closest("[data-delete-id]");
        if (delBtn) {
          e.stopPropagation();
          deleteDataset(delBtn.getAttribute("data-delete-id"));
          return;
        }
        const card = e.target.closest("[data-dataset-id]");
        if (card) {
          const id = card.getAttribute("data-dataset-id");
          state.selectedDatasetId = id;
          state.columnSearch = "";
          state.previewOpen = false;
          const ds = getDatasetById(id);
          if (ds && isDatasetTrained(ds) && state.activeTab !== "comparison") {
            state.activeTab = ds.id;
            state.treeZoom = 1.0;
          }
          renderAll();
        }
      });
    }

    if (dom["select-target"]) {
      dom["select-target"].addEventListener("change", () => {
        const ds = getDatasetById(state.selectedDatasetId);
        if (!ds) return;
        const cfg = getConfig(ds);
        cfg.target_column = dom["select-target"].value;
        cfg.drop_columns = (cfg.drop_columns || []).filter((c) => c !== cfg.target_column);
        patchDatasetConfig(ds.id, { syncInputs: true });
      });
    }

    if (dom["chk-binarize"]) {
      dom["chk-binarize"].addEventListener("change", () => {
        const ds = getDatasetById(state.selectedDatasetId);
        if (!ds) return;
        getConfig(ds).binarize = dom["chk-binarize"].checked;
        setVisible(dom["binarize-controls"], dom["chk-binarize"].checked);
        patchDatasetConfig(ds.id, { syncInputs: true });
      });
    }

    if (dom["select-focus-class"]) {
      dom["select-focus-class"].addEventListener("change", () => {
        if (state.selectedDatasetId) patchDatasetConfig(state.selectedDatasetId, { syncInputs: false });
      });
    }

    ["input-threshold", "input-low-label", "input-high-label"].forEach((id) => {
      if (dom[id]) {
        dom[id].addEventListener("input", () => {
          if (state.selectedDatasetId) scheduleConfigPatch(state.selectedDatasetId, { syncInputs: false });
        });
      }
    });

    if (dom["column-search"]) {
      dom["column-search"].addEventListener("input", () => {
        state.columnSearch = dom["column-search"].value || "";
        const ds = getDatasetById(state.selectedDatasetId);
        if (ds) renderDropChips(ds);
      });
    }

    if (dom["drop-columns-chips"]) {
      dom["drop-columns-chips"].addEventListener("click", (e) => {
        const chip = e.target.closest("[data-col]");
        if (!chip) return;
        const ds = getDatasetById(state.selectedDatasetId);
        if (!ds) return;
        const cfg = getConfig(ds);
        const col = chip.getAttribute("data-col");
        const dropped = new Set(Array.isArray(cfg.drop_columns) ? cfg.drop_columns : []);
        if (dropped.has(col)) dropped.delete(col);
        else dropped.add(col);
        cfg.drop_columns = Array.from(dropped);
        renderDropChips(ds);
        if (state.previewOpen) renderPreviewTable(ds);
        patchDatasetConfig(ds.id, { syncInputs: false });
      });
    }

    if (dom["btn-clear-drops"]) {
      dom["btn-clear-drops"].addEventListener("click", () => {
        const ds = getDatasetById(state.selectedDatasetId);
        if (!ds) return;
        getConfig(ds).drop_columns = [];
        renderDropChips(ds);
        if (state.previewOpen) renderPreviewTable(ds);
        patchDatasetConfig(ds.id, { syncInputs: false });
      });
    }

    if (dom["btn-toggle-preview"]) {
      dom["btn-toggle-preview"].addEventListener("click", () => {
        state.previewOpen = !state.previewOpen;
        renderPreviewTable(getDatasetById(state.selectedDatasetId));
      });
    }

    if (dom["chk-unlimited-depth"]) {
      dom["chk-unlimited-depth"].addEventListener("change", () => {
        if (dom["input-max-depth"]) dom["input-max-depth"].disabled = dom["chk-unlimited-depth"].checked;
        if (state.selectedDatasetId) patchDatasetConfig(state.selectedDatasetId, { syncInputs: false });
      });
    }

    ["select-criterion", "select-class-weight", "chk-apply-all"].forEach((id) => {
      if (dom[id]) {
        dom[id].addEventListener("change", () => {
          if (state.selectedDatasetId) patchDatasetConfig(state.selectedDatasetId, { syncInputs: false });
        });
      }
    });

    ["input-max-depth", "input-min-samples-leaf", "input-ccp-alpha", "input-test-size", "input-folds", "input-repeats"].forEach(
      (id) => {
        if (dom[id]) {
          dom[id].addEventListener("input", () => {
            if (state.selectedDatasetId) scheduleConfigPatch(state.selectedDatasetId, { syncInputs: false });
          });
        }
      }
    );

    if (dom["view-tabs"]) {
      dom["view-tabs"].addEventListener("click", (e) => {
        const tabBtn = e.target.closest("[data-tab]");
        if (tabBtn) switchTab(tabBtn.getAttribute("data-tab"));
      });
    }

    if (dom["cmp-table-wrap"]) {
      dom["cmp-table-wrap"].addEventListener("click", (e) => {
        const jumpBtn = e.target.closest("[data-jump-dataset]");
        if (jumpBtn) switchTab(jumpBtn.getAttribute("data-jump-dataset"));
      });
    }

    if (dom["btn-download-csv"]) {
      dom["btn-download-csv"].addEventListener("click", () => {
        const ds = getDatasetById(state.activeTab) || getDatasetById(state.selectedDatasetId);
        if (!ds) return;
        window.location.href = `/api/datasets/${encodeURIComponent(ds.id)}/summary.csv`;
      });
    }

    if (dom["btn-tree-zoom-out"]) {
      dom["btn-tree-zoom-out"].addEventListener("click", () => adjustTreeZoom(-0.2));
    }
    if (dom["btn-tree-zoom-reset"]) {
      dom["btn-tree-zoom-reset"].addEventListener("click", () => adjustTreeZoom(0, true));
    }
    if (dom["btn-tree-zoom-in"]) {
      dom["btn-tree-zoom-in"].addEventListener("click", () => adjustTreeZoom(0.2));
    }

    window.addEventListener("resize", () => {
      requestAnimationFrame(resizeVisiblePlots);
    });
  }

  function init() {
    cacheDom();
    bindEvents();
    loadInitialState();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
