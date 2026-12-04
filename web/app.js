// Tableau de bord SmartDoc : interroge GET /api/recent toutes les 30 s.
// Toutes les données reçues sont insérées avec textContent (jamais innerHTML).
"use strict";

const REFRESH_MS = 30_000;
const params = new URLSearchParams(location.search);
const API_BASE = (params.get("api") || window.SMARTDOC_CONFIG?.apiBase || "").replace(/\/+$/, "");
const RECENT_URL = `${API_BASE}/api/recent`;

const STATUS_LABEL = { done: "Traité", rejected: "Rejeté", error: "Erreur" };
const $ = (id) => document.getElementById(id);
let chart = null;
let timer = null;

// ---------------------------------------------------------------- formatage

const nf = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });
const timeFmt = new Intl.DateTimeFormat("fr-FR", { dateStyle: "short", timeStyle: "medium" });

function ms(value) {
  if (value == null || Number.isNaN(value)) return "–";
  return value >= 10_000 ? `${nf1.format(value / 1000)} s` : `${nf.format(value)} ms`;
}
function bytes(value) {
  if (value == null) return "–";
  if (value < 1024) return `${value} o`;
  if (value < 1024 * 1024) return `${nf1.format(value / 1024)} Ko`;
  return `${nf1.format(value / 1024 / 1024)} Mo`;
}
function when(iso) {
  const d = iso ? new Date(iso) : null;
  return d && !Number.isNaN(d.getTime()) ? timeFmt.format(d) : "–";
}
function median(values) {
  const v = values.filter((x) => typeof x === "number").sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}
function cssVar(name) {
  return getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
}

// ---------------------------------------------------------------- rendu

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function renderTable(items) {
  const tbody = $("rows");
  tbody.replaceChildren();
  if (!items.length) {
    const tr = document.createElement("tr");
    const td = cell("Aucun document traité pour l'instant. Déposez une image dans le conteneur input/.", "muted");
    td.colSpan = 10;
    tr.append(td);
    tbody.append(tr);
    return;
  }
  for (const it of items) {
    const tr = document.createElement("tr");
    const status = document.createElement("span");
    status.className = `status ${it.status}`;
    status.textContent = STATUS_LABEL[it.status] || it.status;
    const statusTd = document.createElement("td");
    statusTd.append(status);
    if (it.attempts > 1) statusTd.append(` (${it.attempts} tentatives)`);

    const file = cell(it.fileName, "file");
    file.title = `${it.fileName}\nETag ${it.etag}`;
    const model = it.model ? `${it.model} ${it.modelVersion || ""}`.trim() : "–";
    const detail = it.status === "done" ? (it.outputImage || "") : (it.reason || "");

    tr.append(
      cell(when(it.processedAt)), file, statusTd, cell(model),
      cell(bytes(it.inputBytes), "num"), cell(bytes(it.outputBytes), "num"),
      cell(ms(it.inferenceMs), "num"), cell(ms(it.apiCallMs), "num"), cell(ms(it.endToEndMs), "num"),
      cell(detail, "detail"),
    );
    tbody.append(tr);
  }
}

function renderTiles(items) {
  const count = (s) => items.filter((i) => i.status === s).length;
  const done = items.filter((i) => i.status === "done");
  $("t-done").textContent = count("done");
  $("t-rejected").textContent = count("rejected");
  $("t-error").textContent = count("error");
  $("t-model").textContent = ms(median(done.map((i) => i.inferenceMs)));
  $("t-e2e").textContent = ms(median(done.map((i) => i.endToEndMs)));
}

function renderChart(items) {
  const done = items.filter((i) => i.status === "done").reverse(); // chronologique
  $("chart-empty").hidden = done.length > 0;
  $("latency").hidden = done.length === 0;
  if (!window.Chart) return; // CDN indisponible : la table reste la vue complète

  const labels = done.map((i) => i.fileName);
  const series = [
    { label: "Appel API (réseau inclus)", data: done.map((i) => i.apiCallMs ?? null), color: cssVar("--series-1") },
    { label: "Modèle seul", data: done.map((i) => i.inferenceMs ?? null), color: cssVar("--series-2") },
  ];
  const grid = cssVar("--grid");
  const ink = cssVar("--text-secondary");

  if (chart) {
    chart.data.labels = labels;
    series.forEach((s, k) => { chart.data.datasets[k].data = s.data; });
    chart.update("none");
    return;
  }
  chart = new Chart($("latency"), {
    type: "line",
    data: {
      labels,
      datasets: series.map((s) => ({
        label: s.label, data: s.data, borderColor: s.color, backgroundColor: s.color,
        borderWidth: 2, pointRadius: 4, pointHoverRadius: 6, pointBorderColor: cssVar("--surface-1"),
        pointBorderWidth: 2, tension: 0, spanGaps: true,
      })),
    },
    options: {
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false }, // un seul tooltip pour les deux séries
      scales: {
        x: { grid: { display: false }, border: { color: cssVar("--axis") },
             ticks: { color: ink, maxRotation: 0, autoSkip: true,
                      callback(v) { const l = this.getLabelForValue(v); return l.length > 14 ? `${l.slice(0, 13)}…` : l; } } },
        y: { beginAtZero: true, grid: { color: grid }, border: { display: false },
             title: { display: true, text: "ms", color: ink }, ticks: { color: ink } },
      },
      plugins: {
        legend: { position: "top", align: "start",
                  labels: { color: ink, boxWidth: 18, boxHeight: 3 } }, // clé en trait, couleur de la série
        tooltip: { callbacks: { label: (c) => ` ${ms(c.parsed.y)}  ${c.dataset.label}` } },
      },
    },
  });
}

// ---------------------------------------------------------------- actualisation

async function refresh() {
  clearTimeout(timer);
  try {
    const response = await fetch(RECENT_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const body = await response.json();
    const items = Array.isArray(body.items) ? body.items : [];
    renderTiles(items);
    renderTable(items);
    renderChart(items);
    setState(true, `${items.length} traitement(s)`);
  } catch (err) {
    setState(false, `Source injoignable (${err.message})`);
  } finally {
    $("updated").textContent = `mis à jour à ${new Date().toLocaleTimeString("fr-FR")}`;
    timer = setTimeout(refresh, REFRESH_MS);
  }
}

function setState(ok, text) {
  const el = $("state");
  el.className = `state ${ok ? "ok" : "ko"}`;
  el.textContent = text;
}

document.addEventListener("DOMContentLoaded", () => {
  $("source").textContent = RECENT_URL;
  $("reload").addEventListener("click", refresh);
  refresh();
});
