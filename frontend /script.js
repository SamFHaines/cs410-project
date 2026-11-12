// =========================
// Retrieval Lab — interactions
// Replace MOCK_DOCUMENTS and MOCK_METRICS with API data when ready.
// =========================

const METHODS = {
  bm25: { label: "Keyword / BM25" },
  dense: { label: "Dense Vector" },
  hybrid: { label: "Hybrid Search" },
  rerank: { label: "Reranking" }
};

const MOCK_DOCUMENTS = [
  {
    id: "doc-001",
    title: "Introduction to Information Retrieval",
    source: "textbook/chapter-1",
    excerpt: "Information retrieval is the process of finding material, usually documents, that satisfies an information need from a large collection of information resources.",
    terms: ["information retrieval", "search", "bm25", "keyword", "documents"],
    scores: { bm25: 0.94, dense: 0.86, hybrid: 0.92, rerank: 0.97 }
  },
  {
    id: "doc-002",
    title: "Modern Approaches to Semantic Search",
    source: "research/semantic-search",
    excerpt: "Dense retrieval represents queries and passages as vectors in an embedding space, allowing semantically similar content to be retrieved even when exact terms differ.",
    terms: ["semantic search", "dense", "vector", "embedding", "meaning"],
    scores: { bm25: 0.78, dense: 0.96, hybrid: 0.95, rerank: 0.93 }
  },
  {
    id: "doc-003",
    title: "Evaluating Retrieval-Augmented Systems",
    source: "research/evaluation",
    excerpt: "Evaluation metrics such as precision, recall, mean reciprocal rank, and normalized discounted cumulative gain help assess the quality of ranked retrieval results.",
    terms: ["evaluation", "precision", "recall", "ndcg", "mrr", "metrics"],
    scores: { bm25: 0.81, dense: 0.88, hybrid: 0.91, rerank: 0.95 }
  },
  {
    id: "doc-004",
    title: "BM25 and Probabilistic Ranking",
    source: "notes/ranking-models",
    excerpt: "BM25 is a lexical ranking function that scores documents using term frequency, inverse document frequency, and document-length normalization.",
    terms: ["bm25", "keyword", "lexical", "ranking", "term frequency"],
    scores: { bm25: 0.91, dense: 0.73, hybrid: 0.87, rerank: 0.89 }
  },
  {
    id: "doc-005",
    title: "Combining Lexical and Dense Retrieval",
    source: "research/hybrid-retrieval",
    excerpt: "Hybrid retrieval combines lexical matching with semantic vector search to balance exact-term matching and conceptual similarity.",
    terms: ["hybrid", "lexical", "dense", "vector", "semantic", "combining"],
    scores: { bm25: 0.83, dense: 0.89, hybrid: 0.98, rerank: 0.96 }
  }
];

// Placeholder numbers for UI development only — not real benchmark results.
const MOCK_METRICS = {
  bm25:   { precision: 0.84, recall: 0.91, ndcg: 0.79, mrr: 0.82, latency: 42 },
  dense:  { precision: 0.88, recall: 0.93, ndcg: 0.86, mrr: 0.87, latency: 68 },
  hybrid: { precision: 0.91, recall: 0.95, ndcg: 0.90, mrr: 0.92, latency: 83 },
  rerank: { precision: 0.94, recall: 0.92, ndcg: 0.94, mrr: 0.95, latency: 126 }
};

let activeMethod = "bm25";
let currentQuery = "";

const tabs = document.querySelectorAll(".method-tab");
const activeMethodLabel = document.querySelector("#active-method-label");
const searchForm = document.querySelector("#search-form");
const searchInput = document.querySelector("#search-input");
const resultsList = document.querySelector("#results-list");
const resultCount = document.querySelector("#result-count");
const emptyState = document.querySelector("#empty-state");
const metricCards = document.querySelector("#metric-cards");
const comparisonBody = document.querySelector("#comparison-body");

function selectMethod(methodKey) {
  if (!METHODS[methodKey]) return;
  activeMethod = methodKey;

  tabs.forEach((tab) => {
    const selected = tab.dataset.method === methodKey;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-pressed", String(selected));
  });

  activeMethodLabel.textContent = METHODS[methodKey].label;
  renderResults();
  renderMetrics();
  renderComparison();
}

function getMatchingDocuments(query) {
  const normalizedQuery = query.trim().toLowerCase();

  return MOCK_DOCUMENTS
    .filter((doc) => {
      if (!normalizedQuery) return true;
      const searchableText = [
        doc.title,
        doc.excerpt,
        doc.source,
        ...doc.terms
      ].join(" ").toLowerCase();

      // Simple mock filtering for the shell. Replace with your retrieval API.
      return normalizedQuery.split(/\s+/).some((term) => searchableText.includes(term));
    })
    .sort((a, b) => b.scores[activeMethod] - a.scores[activeMethod]);
}

function renderResults() {
  const documents = getMatchingDocuments(currentQuery);
  resultCount.textContent = `${documents.length} result${documents.length === 1 ? "" : "s"}`;
  resultsList.innerHTML = "";
  emptyState.classList.toggle("hidden", documents.length !== 0);

  documents.forEach((doc, index) => {
    const article = document.createElement("article");
    article.className = "result-card";

    const topLine = document.createElement("div");
    topLine.className = "result-topline";

    const rank = document.createElement("div");
    rank.className = "rank";
    rank.textContent = String(index + 1).padStart(2, "0");

    const main = document.createElement("div");
    main.className = "result-main";

    const title = document.createElement("h4");
    title.className = "result-title";
    title.textContent = doc.title;

    const excerpt = document.createElement("p");
    excerpt.className = "result-excerpt";
    excerpt.textContent = doc.excerpt;

    const meta = document.createElement("div");
    meta.className = "result-meta";

    const source = document.createElement("span");
    source.className = "source-tag";
    source.textContent = doc.source;

    const method = document.createElement("span");
    method.className = "source-tag";
    method.textContent = METHODS[activeMethod].label;

    const score = document.createElement("span");
    score.className = "score";
    score.textContent = `Score ${doc.scores[activeMethod].toFixed(2)}`;

    meta.append(source, method, score);
    main.append(title, excerpt, meta);
    topLine.append(rank, main);
    article.append(topLine);
    resultsList.append(article);
  });
}

function renderMetrics() {
  const metrics = MOCK_METRICS[activeMethod];
  const definitions = [
    { label: "Precision@10", value: metrics.precision.toFixed(2), note: "Relevant results / retrieved" },
    { label: "Recall@10", value: metrics.recall.toFixed(2), note: "Relevant results found" },
    { label: "NDCG@10", value: metrics.ndcg.toFixed(2), note: "Ranking quality" },
    { label: "MRR", value: metrics.mrr.toFixed(2), note: "First relevant result" },
    { label: "Latency", value: `${metrics.latency} ms`, note: "Illustrative response time" }
  ];

  metricCards.innerHTML = definitions.map((metric) => `
    <article class="metric-card">
      <div class="metric-name">${metric.label}</div>
      <div class="metric-value">${metric.value}</div>
      <div class="metric-subtitle">${metric.note}</div>
    </article>
  `).join("");
}

function renderComparison() {
  comparisonBody.innerHTML = Object.entries(METHODS).map(([key, method]) => {
    const metrics = MOCK_METRICS[key];
    const selectedClass = key === activeMethod ? "selected-row" : "";
    return `
      <tr class="${selectedClass}">
        <td><span class="method-dot"></span>${method.label}</td>
        <td>${metrics.precision.toFixed(2)}</td>
        <td>${metrics.recall.toFixed(2)}</td>
        <td>${metrics.ndcg.toFixed(2)}</td>
        <td>${metrics.mrr.toFixed(2)}</td>
        <td>${metrics.latency} ms</td>
      </tr>
    `;
  }).join("");
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => selectMethod(tab.dataset.method));
});

searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  currentQuery = searchInput.value;
  renderResults();
});

// Initial render
selectMethod(activeMethod);
