// SciFact Retrieval Lab — live API client 
const METHODS = {
  bm25: { label: "Keyword / BM25" },
  qld: { label: "QLD" },
  dense: { label: "Dense Vector" },
  hybrid: { label: "Hybrid Search" }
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
  searchButton.textContent = loading ? "Searching…" : "Search →";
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
  resultCount.textContent = "Searching the SciFact corpus…";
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
      ? `API READY · ${status.documents.toLocaleString()} DOCS · ${readyCount}/4 METHODS`
      : "DATASET NOT LOADED";
    connectionStatus.title = Object.entries(errors)
      .map(([key, message]) => `${key}: ${message}`).join("\n");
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
