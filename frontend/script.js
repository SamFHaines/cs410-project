// SciFact Retrieval Lab - live API client
const METHODS = {
  bm25: { label: "Keyword / BM25" },
  qld: { label: "QLD" },
  dense: { label: "Dense Vector" },
  hybrid: { label: "Hybrid Search (RRF)" }
};

let activeMethod = "bm25";
let retrievalRequest = 0;
let currentQuery = "";
const tabs = document.querySelectorAll(".method-tab");
const activeMethodLabel = document.querySelector("#active-method-label");
const searchForm = document.querySelector("#search-form");
const searchInput = document.querySelector("#search-input");
const searchButton = document.querySelector("#search-button");
const resultsList = document.querySelector("#results-list");
const resultCount = document.querySelector("#result-count");
const emptyState = document.querySelector("#empty-state");
const errorState = document.querySelector("#error-state");
const latencyLabel = document.querySelector("#latency-label");
const connectionStatus = document.querySelector("#connection-status");

function selectMethod(methodKey) {
  if (!METHODS[methodKey]) return;
  activeMethod = methodKey;
  tabs.forEach((tab) => {
    const selected = tab.dataset.method === methodKey;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-pressed", String(selected));
  });
  activeMethodLabel.textContent = METHODS[methodKey].label;
  if (currentQuery) runSearch(currentQuery);
}

function setLoading(loading) {
  searchButton.disabled = loading;
  searchButton.textContent = loading ? "Searching\u2026" : "Search \u2192";
}

function showError(message) {
  errorState.textContent = message;
  errorState.classList.remove("hidden");
  emptyState.classList.add("hidden");
  resultsList.replaceChildren();
  resultCount.textContent = "Search unavailable";
  latencyLabel.textContent = "";
}

function renderResults(data) {
  resultsList.replaceChildren();
  errorState.classList.add("hidden");
  const hits = data.hits || [];
  resultCount.textContent = `${hits.length} result${hits.length === 1 ? "" : "s"}`;
  latencyLabel.textContent = `Search completed in ${data.elapsed_ms} ms`;
  emptyState.classList.toggle("hidden", hits.length !== 0);

  hits.forEach((doc) => {
    const article = document.createElement("article");
    article.className = "result-card";
    const topLine = document.createElement("div");
    topLine.className = "result-topline";
    const rank = document.createElement("div");
    rank.className = "rank";
    rank.textContent = String(doc.rank).padStart(2, "0");
    const main = document.createElement("div");
    main.className = "result-main";
    const title = document.createElement("h4");
    title.className = "result-title";
    title.textContent = doc.title || `SciFact document ${doc.doc_id}`;
    const excerpt = document.createElement("p");
    excerpt.className = "result-excerpt";
    excerpt.textContent = doc.abstract || "No abstract text available.";
    const meta = document.createElement("div");
    meta.className = "result-meta";
    const id = document.createElement("span");
    id.className = "source-tag";
    id.textContent = `Document ID: ${doc.doc_id}`;
    const method = document.createElement("span");
    method.className = "source-tag";
    method.textContent = METHODS[data.method].label;
    const score = document.createElement("span");
    score.className = "score";
    score.textContent = `Score ${Number(doc.score).toFixed(4)}`;
    meta.append(id, method, score);
    main.append(title, excerpt, meta);
    topLine.append(rank, main);
    article.append(topLine);
    resultsList.append(article);
  });
}

async function runSearch(query) {
  const trimmed = query.trim();
  if (!trimmed) return;
  const method = activeMethod;
  const request = ++retrievalRequest;
  currentQuery = trimmed;
  setLoading(true);
  resultsList.replaceChildren();
  errorState.classList.add("hidden");
  emptyState.classList.add("hidden");
  resultCount.textContent = "Searching the SciFact corpus\u2026";
  latencyLabel.textContent = "";
  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: trimmed, method: method, top_k: 10 })
    });
    const payload = await response.json();
    if (request !== retrievalRequest) return;
    if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
    renderResults(payload);
  } catch (error) {
    if (request !== retrievalRequest) return;
    showError(error.message || "Could not connect to the retrieval API.");
  } finally {
    if (request === retrievalRequest) setLoading(false);
    if (method === "dense" || method === "hybrid") {
      void checkApiStatus();
    }
  }
}

let apiStatusRequest = 0;

async function checkApiStatus() {
  const request = ++apiStatusRequest;
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error("API status unavailable");
    const status = await response.json();
    if (request !== apiStatusRequest) return;

    const errors = status.errors || {};
    const denseError = errors.dense;
    const note = document.querySelector("#dense-status-note");

    note.textContent = denseError
      ? `Dense and Hybrid retrieval are unavailable. ${denseError}`
      : "";
    note.classList.toggle("hidden", !denseError);

    const readyCount = Object.values(status.methods).filter(Boolean).length;
    connectionStatus.textContent = status.ready
      ? `API READY \u00b7 ${status.documents.toLocaleString()} DOCS ` +
        `\u00b7 ${readyCount}/4 METHODS LOADED`
      : "DATASET NOT LOADED";
    connectionStatus.title = Object.entries(errors)
      .map(([key, message]) => `${key}: ${message}`)
      .join("\n");
  } catch (_) {
    if (request === apiStatusRequest) {
      connectionStatus.textContent = "API OFFLINE";
    }
  }
}

tabs.forEach((tab) => tab.addEventListener("click", () => selectMethod(tab.dataset.method)));
searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  runSearch(searchInput.value);
});
checkApiStatus();

// Fixed-claim Performance Overview
const benchmarkMethods = {
  bm25: "Keyword / BM25",
  qld: "QLD",
  dense: "Dense Vector",
  hybrid: "Hybrid Search (RRF)"
};
const benchmarkMetricDefinitions = [
  { key: "nDCG@10", label: "nDCG@10", note: "Ranking quality" },
  { key: "AP@10", label: "AP@10", note: "Average precision" },
  { key: "P@10", label: "P@10", note: "Precision at 10" },
  { key: "R@10", label: "R@10", note: "Recall at 10" },
  { key: "R@100", label: "R@100", note: "Recall at 100" }
];
let benchmarkRequest = 0;
const benchmarkTopicButtons = document.querySelectorAll(".benchmark-topic");
const benchmarkStatus = document.querySelector("#benchmark-status");
const benchmarkTopicLabel = document.querySelector("#benchmark-topic-label");
const benchmarkClaimId = document.querySelector("#benchmark-claim-id");
const benchmarkClaimText = document.querySelector("#benchmark-claim-text");
const benchmarkSplitNote = document.querySelector("#benchmark-split-note");
const benchmarkError = document.querySelector("#benchmark-error");
const benchmarkBestMetrics = document.querySelector("#benchmark-best-metrics");
const benchmarkComparisonBody = document.querySelector("#benchmark-comparison-body");

function formatMetric(value) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(4) : "\u2014";
}

function renderBenchmark(data) {
  benchmarkTopicLabel.textContent = data.topic;
  benchmarkClaimId.textContent = `SciFact claim ${data.claim_id}`;
  benchmarkClaimText.textContent = data.claim_text;
  benchmarkSplitNote.textContent = `Judged ${data.split} split \u00b7 ${data.relevant_documents} relevant document${data.relevant_documents === 1 ? "" : "s"} \u00b7 retrieved up to 100 documents per method`;

  const available = Object.entries(data.methods).filter(([, result]) => result.metrics);
  benchmarkBestMetrics.replaceChildren();
  benchmarkMetricDefinitions.forEach((definition) => {
    const values = available
      .map(([method, result]) => ({ method, value: Number(result.metrics[definition.key]) }))
      .filter((item) => Number.isFinite(item.value));
    const best = values.length ? values.reduce((a, b) => (b.value > a.value ? b : a)) : null;
    const card = document.createElement("article");
    card.className = "metric-card";
    const name = document.createElement("div");
    name.className = "metric-name";
    name.textContent = definition.label;
    const value = document.createElement("div");
    value.className = "metric-value";
    value.textContent = best ? best.value.toFixed(4) : "\u2014";
    const note = document.createElement("div");
    note.className = "metric-subtitle";
    note.textContent = best
      ? `Best: ${benchmarkMethods[best.method]}`
      : "No method result available";
    card.append(name, value, note);
    benchmarkBestMetrics.append(card);
  });

  benchmarkComparisonBody.replaceChildren();
  Object.entries(benchmarkMethods).forEach(([method, label]) => {
    const result = data.methods[method] || {};
    const row = document.createElement("tr");
    const methodCell = document.createElement("td");
    methodCell.textContent = label;
    row.append(methodCell);
    if (result.metrics) {
      benchmarkMetricDefinitions.forEach(({ key }) => {
        const cell = document.createElement("td");
        cell.textContent = formatMetric(result.metrics[key]);
        row.append(cell);
      });
      row.title = `${result.returned} documents retrieved in ${result.elapsed_ms} ms`;
    } else {
      const cell = document.createElement("td");
      cell.colSpan = 5;
      cell.textContent = `Unavailable: ${result.error || "No result returned"}`;
      row.append(cell);
    }
    benchmarkComparisonBody.append(row);
  });

  const failed = Object.values(data.methods).filter((result) => result.error).length;
  benchmarkStatus.textContent = failed
    ? `${4 - failed}/4 methods evaluated`
    : "All 4 methods evaluated";
}

async function loadBenchmark(topic) {
  const request = ++benchmarkRequest;
  benchmarkTopicButtons.forEach((button) => {
    const selected = button.dataset.topic === topic;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
  benchmarkError.classList.add("hidden");
  benchmarkStatus.textContent = "Running four retrieval methods\u2026";
  benchmarkClaimText.textContent = "Loading selected SciFact claim\u2026";
  benchmarkComparisonBody.innerHTML =
    '<tr><td colspan="6">Calculating real benchmark metrics&hellip;</td></tr>';
  try {
    const response = await fetch(`/api/benchmark/${encodeURIComponent(topic)}`);
    const payload = await response.json();
    if (request !== benchmarkRequest) return;
    if (!response.ok)
      throw new Error(payload.detail || `Benchmark request failed (${response.status})`);
    renderBenchmark(payload);
    void checkApiStatus();
  } catch (error) {
    if (request !== benchmarkRequest) return;
    benchmarkStatus.textContent = "Benchmark unavailable";
    benchmarkError.textContent = error.message || "Could not load benchmark metrics.";
    benchmarkError.classList.remove("hidden");
    benchmarkComparisonBody.innerHTML =
      '<tr><td colspan="6">Benchmark results could not be loaded.</td></tr>';
    benchmarkBestMetrics.replaceChildren();
  }
}

benchmarkTopicButtons.forEach((button) => {
  button.addEventListener("click", () => loadBenchmark(button.dataset.topic));
});
loadBenchmark("vitamin");
