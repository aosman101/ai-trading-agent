const statusEl = document.getElementById("status");
const weightsEl = document.getElementById("weights");
const learningEl = document.getElementById("learning");
const tradesEl = document.getElementById("trades");
const predictionsEl = document.getElementById("predictions");
const journalEl = document.getElementById("journal");
const signalSymbolEl = document.getElementById("signalSymbol");
const signalDirectionEl = document.getElementById("signalDirection");
const signalScoreEl = document.getElementById("signalScore");
const signalConfidenceEl = document.getElementById("signalConfidence");
const signalSourceEl = document.getElementById("signalSource");
const signalReasoningEl = document.getElementById("signalReasoning");
const sendSignalButtonEl = document.getElementById("sendSignalButton");
const signalFormStatusEl = document.getElementById("signalFormStatus");
const ctx = document.getElementById("equityChart").getContext("2d");

let equityChart = new Chart(ctx, {
  type: "line",
  data: {
    labels: [],
    datasets: [{ label: "Equity", data: [] }]
  },
  options: {
    responsive: true,
    scales: { y: { beginAtZero: false } }
  }
});

function getApiToken() {
  const query = new URLSearchParams(window.location.search);
  const hash = new URLSearchParams(window.location.hash.startsWith("#") ? window.location.hash.slice(1) : window.location.hash);
  const token = query.get("token") || hash.get("token") || window.localStorage.getItem("dashboardApiToken");
  if (token) {
    window.localStorage.setItem("dashboardApiToken", token);
    if (query.get("token") || hash.get("token")) {
      window.history.replaceState({}, document.title, window.location.pathname);
    }
    return token;
  }
  return "";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

async function apiFetch(path) {
  const headers = {};
  const token = getApiToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const response = await fetch(path, { headers });
  if (response.status === 401) {
    throw new Error("Unauthorized. Add ?token=YOUR_API_BEARER_TOKEN to the dashboard URL or store dashboardApiToken in localStorage.");
  }
  if (!response.ok) {
    throw new Error(`Request failed for ${path}: ${response.status}`);
  }
  return response.json();
}

function renderTable(rows) {
  if (!rows || rows.length === 0) {
    return "<p>No data yet.</p>";
  }
  const headers = Object.keys(rows[0]).slice(0, 8);
  const thead = "<tr>" + headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("") + "</tr>";
  const body = rows
    .map((row) => "<tr>" + headers.map((h) => `<td>${escapeHtml(JSON.stringify(row[h] ?? ""))}</td>`).join("") + "</tr>")
    .join("");
  return `<table><thead>${thead}</thead><tbody>${body}</tbody></table>`;
}

function renderJournal(entries) {
  if (!entries || entries.length === 0) {
    return "<p>No journal entries yet.</p>";
  }
  return entries.map((entry) => `
    <div class="journal-entry">
      <p><strong>${escapeHtml(entry.headline || "Journal entry")}</strong></p>
      <p>${escapeHtml(entry.created_at || "")} · ${escapeHtml(entry.symbol || "n/a")} · ${escapeHtml(entry.event_type || "n/a")}</p>
      <pre>${escapeHtml(entry.body || "")}</pre>
    </div>
  `).join("");
}

async function sendSignal() {
  signalFormStatusEl.textContent = "Sending signal...";
  try {
    const token = getApiToken();
    const headers = { "Content-Type": "application/json" };
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    const response = await fetch("/api/signals", {
      method: "POST",
      headers,
      body: JSON.stringify({
        symbol: signalSymbolEl.value.trim().toUpperCase(),
        direction: signalDirectionEl.value,
        score: Number(signalScoreEl.value),
        confidence: Number(signalConfidenceEl.value),
        source: signalSourceEl.value.trim() || "dashboard",
        reasoning: signalReasoningEl.value.trim(),
      }),
    });
    if (response.status === 401) {
      throw new Error("Unauthorized. Add ?token=YOUR_API_BEARER_TOKEN to the dashboard URL.");
    }
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `Request failed with status ${response.status}`);
    }
    const payload = await response.json();
    signalFormStatusEl.textContent = `Signal accepted for ${payload.symbol} (${payload.direction}).`;
    await refreshDashboard();
  } catch (error) {
    signalFormStatusEl.textContent = error.message;
  }
}

async function setKillSwitch(enabled) {
  const noteEl = document.getElementById("killSwitchStatus");
  try {
    const token = getApiToken();
    const headers = { "Content-Type": "application/json" };
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    const response = await fetch("/api/kill-switch", {
      method: "POST",
      headers,
      body: JSON.stringify({ enabled, reason: "Set from dashboard" }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `Request failed with status ${response.status}`);
    }
    await refreshDashboard();
  } catch (error) {
    if (noteEl) {
      noteEl.textContent = error.message;
    }
  }
}

async function refreshDashboard() {
  try {
    const [status, dashboard, equity, weights, journal] = await Promise.all([
      apiFetch("/api/status"),
      apiFetch("/api/dashboard"),
      apiFetch("/api/equity"),
      apiFetch("/api/model-weights"),
      apiFetch("/api/journal?limit=20"),
    ]);

    statusEl.innerHTML = `
      <p><span class="pill">Mode: ${escapeHtml(status.trading_mode)}</span></p>
      <p>Live Enabled: <strong>${escapeHtml(status.live_enabled)}</strong></p>
      <p>Kill Switch: <strong>${escapeHtml(status.kill_switch)}</strong>
        <button id="killSwitchButton" type="button">${status.kill_switch ? "Release" : "Engage"}</button>
        <span id="killSwitchStatus"></span></p>
      <p>Market Open: <strong>${escapeHtml(status.market_open ?? "n/a")}</strong></p>
      <p>Worker Healthy: <strong>${escapeHtml(status.worker_healthy)}</strong></p>
      <p>DSI Healthy: <strong>${escapeHtml(status.dsi_status?.configured ? (status.dsi_status.available && !(status.dsi_status.missing_models || []).length && !Object.keys(status.dsi_status.errors || {}).length) : "not configured")}</strong></p>
      <p>Broker Mode: <strong>${escapeHtml(status.broker_status?.mode || "n/a")}</strong></p>
      <p>Repository Backend: <strong>${escapeHtml(status.repository_status?.backend || "n/a")}</strong></p>
      <p>Last Cycle: <strong>${escapeHtml(status.last_cycle_at || "n/a")}</strong></p>
      <p>Current Strategy: <strong>${escapeHtml(status.current_strategy || "n/a")}</strong></p>
      <p>Most Influential Model: <strong>${escapeHtml(status.most_influential_model || "n/a")}</strong></p>
      <p>Market Regime: <strong>${escapeHtml(status.market_regime || "n/a")}</strong></p>
      <p>Weight Scope: <strong>${escapeHtml(status.weight_scope || "n/a")}</strong></p>
      <p>Account Equity: <strong>${escapeHtml(status.account_equity)}</strong></p>
      <p>Day PnL: <strong>${escapeHtml(status.day_pnl)}</strong></p>
      <p>Portfolio Heat: <strong>${escapeHtml(status.current_portfolio_heat ?? "n/a")}</strong></p>
      <p>Open Positions: <code>${escapeHtml(JSON.stringify(status.open_positions))}</code></p>
      <p>Last Error: <strong>${escapeHtml(status.last_error || status.worker_error || "none")}</strong></p>
    `;

    document.getElementById("killSwitchButton").addEventListener("click", () => setKillSwitch(!status.kill_switch));

    weightsEl.textContent = JSON.stringify(weights.payload || {}, null, 2);
    learningEl.innerHTML = renderTable(dashboard.learning_events || []);
    tradesEl.innerHTML = renderTable(dashboard.recent_trades || []);
    predictionsEl.innerHTML = renderTable(dashboard.recent_predictions || []);
    journalEl.innerHTML = renderJournal(journal || []);

    const points = (equity || []).slice().reverse();
    equityChart.data.labels = points.map((item) => item.created_at);
    equityChart.data.datasets[0].data = points.map((item) => item.equity);
    equityChart.update();
  } catch (error) {
    statusEl.innerHTML = `<p><strong>Dashboard error:</strong> ${escapeHtml(error.message)}</p>`;
  }
}

// ---------------------------------------------------------------------------
// General agent: tasks, the owner inbox and ventures
// ---------------------------------------------------------------------------

const agentGoalEl = document.getElementById("agentGoal");
const agentRunButtonEl = document.getElementById("agentRunButton");
const agentFormStatusEl = document.getElementById("agentFormStatus");
const agentInboxEl = document.getElementById("agentInbox");
const agentTasksEl = document.getElementById("agentTasks");
const agentVenturesEl = document.getElementById("agentVentures");

async function apiPost(path, body) {
  const headers = { "Content-Type": "application/json" };
  const token = getApiToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const response = await fetch(path, { method: "POST", headers, body: JSON.stringify(body) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed with status ${response.status}`);
  }
  return payload;
}

function renderInbox(items) {
  if (!items || items.length === 0) {
    return "<p>Nothing is waiting for you.</p>";
  }
  return items.map((item) => {
    const isApproval = item.kind === "approval";
    const buttons = isApproval
      ? `<button type="button" data-inbox-id="${escapeHtml(item.id)}" data-decision="approve">Approve and run</button>`
      : `<button type="button" data-inbox-id="${escapeHtml(item.id)}" data-decision="done">I have done this</button>`;
    const call = isApproval ? `<pre>${escapeHtml(item.tool)} ${escapeHtml(JSON.stringify(item.tool_input, null, 2))}</pre>` : "";
    return `
      <div class="inbox-item">
        <p><span class="pill">${isApproval ? "Needs your approval" : "For you to do"}</span></p>
        <p><strong>${escapeHtml(item.title)}</strong></p>
        <p>${escapeHtml(item.detail)}</p>
        ${call}
        <div class="inbox-actions">
          ${buttons}
          <button type="button" class="secondary" data-inbox-id="${escapeHtml(item.id)}" data-decision="reject">Reject</button>
        </div>
      </div>
    `;
  }).join("");
}

function statusPill(status) {
  const safe = escapeHtml(status || "unknown");
  return `<span class="pill ${safe}">${safe}</span>`;
}

function renderUsage(usage) {
  if (!usage || !(usage.input_tokens || usage.output_tokens)) {
    return "";
  }
  const cached = usage.cache_read_input_tokens ? `, ${Number(usage.cache_read_input_tokens).toLocaleString()} read from cache` : "";
  return `<p class="hint">Tokens: ${Number(usage.input_tokens || 0).toLocaleString()} in, ${Number(usage.output_tokens || 0).toLocaleString()} out${cached}.</p>`;
}

function renderTasks(tasks) {
  if (!tasks || tasks.length === 0) {
    return "<p>No tasks yet.</p>";
  }
  return tasks.map((task) => {
    const steps = (task.steps || []).map((step) => `${step.summary || step.tool} [${step.status}]`).join("\n");
    return `
      <div class="task-entry">
        <p>${statusPill(task.status)} <strong>${escapeHtml(task.goal)}</strong></p>
        <p class="hint">${escapeHtml(task.created_at || "")} · ${escapeHtml(task.id)}</p>
        ${steps ? `<pre>${escapeHtml(steps)}</pre>` : ""}
        ${task.result ? `<pre>${escapeHtml(task.result)}</pre>` : ""}
        ${task.error ? `<p><strong>Problem:</strong> ${escapeHtml(task.error)}</p>` : ""}
        ${renderUsage(task.usage)}
      </div>
    `;
  }).join("");
}

function renderVentures(payload) {
  const ventures = payload.ventures || [];
  if (ventures.length === 0) {
    return "<p>No ventures yet. Give the agent a task to start one.</p>";
  }
  const ledger = payload.ledger || [];
  return ventures.map((venture) => {
    const money = ledger
      .filter((row) => row.venture.toLowerCase() === venture.name.toLowerCase())
      .map((row) => `net ${row.net} ${row.currency} (in ${row.revenue}, out ${row.expense})`)
      .join("; ");
    const nextSteps = (venture.next_steps || []).map((step) => `<li>${escapeHtml(step)}</li>`).join("");
    return `
      <div class="inbox-item">
        <p><span class="pill">${escapeHtml(venture.status)}</span> <strong>${escapeHtml(venture.name)}</strong></p>
        <p>${escapeHtml(venture.summary || "")}</p>
        ${money ? `<p class="hint">Recorded so far: ${escapeHtml(money)}</p>` : ""}
        ${nextSteps ? `<ul>${nextSteps}</ul>` : ""}
      </div>
    `;
  }).join("");
}

async function refreshAgent() {
  try {
    const [inbox, tasks, ventures] = await Promise.all([
      apiFetch("/api/agent/inbox"),
      apiFetch("/api/agent/tasks?limit=10"),
      apiFetch("/api/agent/ventures"),
    ]);
    agentInboxEl.innerHTML = renderInbox(inbox);
    agentTasksEl.innerHTML = renderTasks(tasks);
    agentVenturesEl.innerHTML = renderVentures(ventures);
  } catch (error) {
    agentInboxEl.innerHTML = `<p><strong>Agent error:</strong> ${escapeHtml(error.message)}</p>`;
  }
}

async function startAgentTask() {
  const goal = agentGoalEl.value.trim();
  if (goal.length < 3) {
    agentFormStatusEl.textContent = "Describe the task first.";
    return;
  }
  agentFormStatusEl.textContent = "Starting...";
  try {
    const task = await apiPost("/api/agent/tasks", { goal });
    agentFormStatusEl.textContent = `Started ${task.id}. Its report will appear under Agent Tasks.`;
    agentGoalEl.value = "";
    await refreshAgent();
  } catch (error) {
    agentFormStatusEl.textContent = error.message;
  }
}

async function decideInboxItem(button) {
  const { inboxId, decision } = button.dataset;
  button.disabled = true;
  try {
    await apiPost(`/api/agent/inbox/${encodeURIComponent(inboxId)}`, { decision });
  } catch (error) {
    agentFormStatusEl.textContent = error.message;
  }
  await refreshAgent();
}

agentRunButtonEl.addEventListener("click", startAgentTask);
agentInboxEl.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-inbox-id]");
  if (button) {
    decideInboxItem(button);
  }
});

// ---------------------------------------------------------------------------
// Setup check
// ---------------------------------------------------------------------------

const agentSetupEl = document.getElementById("agentSetup");
const setupOnlineButtonEl = document.getElementById("setupOnlineButton");
const SETUP_LABELS = { ok: "ok", warn: "check", missing: "missing", off: "optional" };

function renderSetup(report) {
  const summary = report.ready
    ? "Ready: the agent can run tasks."
    : "Not ready: fix the items marked missing.";
  const items = (report.checks || []).map((check) => {
    const fix = check.fix && check.status !== "ok"
      ? `<div class="fix">${check.status === "off" ? "To set up" : "Fix"}: ${escapeHtml(check.fix)}</div>`
      : "";
    return `
      <li>
        <span class="pill ${escapeHtml(check.status)}">${escapeHtml(SETUP_LABELS[check.status] || check.status)}</span>
        <strong>${escapeHtml(check.label)}</strong>
        <div class="hint">${escapeHtml(check.detail)}</div>
        ${fix}
      </li>
    `;
  }).join("");
  const when = report.online ? "Checked online" : "Checked settings only";
  return `
    <p class="setup-summary">${escapeHtml(summary)}</p>
    <p class="hint">${escapeHtml(when)} at ${escapeHtml(report.checked_at || "")}.</p>
    <ul class="setup-list">${items}</ul>
  `;
}

async function refreshSetup(online = false) {
  setupOnlineButtonEl.disabled = true;
  if (online) {
    agentSetupEl.innerHTML = "<p>Asking Anthropic...</p>";
  }
  try {
    agentSetupEl.innerHTML = renderSetup(await apiFetch(`/api/agent/setup?online=${online}`));
  } catch (error) {
    agentSetupEl.innerHTML = `<p><strong>Setup check failed:</strong> ${escapeHtml(error.message)}</p>`;
  } finally {
    setupOnlineButtonEl.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Agent files
// ---------------------------------------------------------------------------

const agentFilesEl = document.getElementById("agentFiles");
const fileViewerTitleEl = document.getElementById("fileViewerTitle");
const fileViewerActionsEl = document.getElementById("fileViewerActions");
const fileViewerContentEl = document.getElementById("fileViewerContent");
let openFile = null;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function refreshFiles() {
  try {
    const payload = await apiFetch("/api/agent/files");
    const files = payload.files || [];
    if (files.length === 0) {
      agentFilesEl.innerHTML = "<li class=\"hint\">No files yet. The agent saves its work here as it goes.</li>";
      return;
    }
    const rows = files.map((file) => `
      <li>
        <button type="button" data-file-path="${escapeHtml(file.path)}" class="${openFile && openFile.path === file.path ? "active" : ""}">
          ${escapeHtml(file.path)}
          <span class="hint">· ${escapeHtml(formatBytes(file.bytes))} · ${escapeHtml((file.modified_at || "").slice(0, 16).replace("T", " "))}</span>
        </button>
      </li>
    `).join("");
    const more = payload.not_shown ? `<li class="hint">${escapeHtml(payload.not_shown)} more not shown.</li>` : "";
    agentFilesEl.innerHTML = rows + more;
  } catch (error) {
    agentFilesEl.innerHTML = `<li><strong>Files error:</strong> ${escapeHtml(error.message)}</li>`;
  }
}

async function showFile(path) {
  fileViewerTitleEl.textContent = `Opening ${path}...`;
  try {
    const file = await apiFetch(`/api/agent/files/content?path=${encodeURIComponent(path)}`);
    openFile = file;
    fileViewerTitleEl.textContent = `${file.path} (${file.characters} characters)`;
    fileViewerContentEl.textContent = file.content;
    fileViewerContentEl.hidden = false;
    fileViewerActionsEl.hidden = false;
    await refreshFiles();
  } catch (error) {
    fileViewerTitleEl.textContent = error.message;
  }
}

function downloadOpenFile() {
  if (!openFile) return;
  const blob = new Blob([openFile.content], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = openFile.path.split("/").pop() || "agent-file.txt";
  link.click();
  URL.revokeObjectURL(link.href);
}

async function copyOpenFile() {
  if (!openFile) return;
  try {
    await navigator.clipboard.writeText(openFile.content);
    fileViewerTitleEl.textContent = `${openFile.path}: copied.`;
  } catch (error) {
    fileViewerTitleEl.textContent = "Copying needs HTTPS or localhost; select the text instead.";
  }
}

agentFilesEl.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-file-path]");
  if (button) {
    showFile(button.dataset.filePath);
  }
});
document.getElementById("filesRefreshButton").addEventListener("click", refreshFiles);
document.getElementById("fileDownloadButton").addEventListener("click", downloadOpenFile);
document.getElementById("fileCopyButton").addEventListener("click", copyOpenFile);
setupOnlineButtonEl.addEventListener("click", () => refreshSetup(true));

refreshDashboard();
refreshAgent();
refreshFiles();
refreshSetup(false);
setInterval(refreshDashboard, 10000);
setInterval(refreshAgent, 10000);
setInterval(refreshFiles, 30000);
sendSignalButtonEl.addEventListener("click", sendSignal);
