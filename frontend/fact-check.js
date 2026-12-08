const STANCES = {
  SUPPORT: { label: "Supports", className: "stance-support" },
  CONTRADICT: { label: "Contradicts", className: "stance-contradict" },
  NEI: { label: "Not enough info", className: "stance-nei" }
};
const FACT_CHECK_TOP_K = 3;

const factCheckButton = document.querySelector("#fact-check-button");
const factCheckNote = document.querySelector("#fact-check-note");
let factCheckRequest = 0;
let factCheckRunning = false;
let factCheckModel = "the LLM";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderFactCheckRow(row, method) {
  const article = element("article", "result-card");
  const topLine = element("div", "result-topline");
  const main = element("div", "result-main");
  const heading = element("div", "fact-check-heading");
  heading.append(
    element("h4", "result-title", row.abstract.title || `SciFact document ${row.abstract.doc_id}`)
  );

  const evidence = new Set((row.assessment?.evidence || []).map((sentence) => sentence.index));
  if (row.assessment) {
    const stance = STANCES[row.assessment.stance];
    heading.append(element("span", `stance-badge ${stance.className}`, stance.label));
    main.append(heading, element("p", "fact-check-explanation", row.assessment.explanation));
  } else {
    heading.append(element("span", "stance-badge stance-error", "Unavailable"));
    main.append(
      heading,
      element(
        "p",
        "fact-check-explanation fact-check-error",
        `Assessment unavailable: ${row.error}`
      )
    );
  }

  const abstract = element("p", "result-excerpt");
  row.abstract.sentences.forEach((sentence) => {
    abstract.append(
      evidence.has(sentence.index)
        ? element("mark", "evidence-sentence", sentence.text)
        : document.createTextNode(sentence.text)
    );
    abstract.append(" ");
  });

  const meta = element("div", "result-meta");
  meta.append(
    element("span", "source-tag", `Document ID: ${row.abstract.doc_id}`),
    element("span", "source-tag", METHODS[method].label),
    element("span", "score", `Score ${Number(row.score).toFixed(4)}`)
  );
  main.append(abstract, meta);
  topLine.append(element("div", "rank", String(row.rank).padStart(2, "0")), main);
  article.append(topLine);
  return article;
}

function renderFactCheck(data) {
  resultsList.replaceChildren(...data.results.map((row) => renderFactCheckRow(row, data.method)));
  errorState.classList.add("hidden");
  emptyState.classList.toggle("hidden", data.results.length !== 0);
  const counts = { SUPPORT: 0, CONTRADICT: 0, NEI: 0 };
  data.results.forEach((row) => {
    if (row.assessment) counts[row.assessment.stance] += 1;
  });
  const failed = data.results.filter((row) => !row.assessment).length;
  resultCount.textContent = [
    `${data.results.length} abstract${data.results.length === 1 ? "" : "s"} checked`,
    `${counts.SUPPORT} support`,
    `${counts.CONTRADICT} contradict`,
    `${counts.NEI} not enough info`,
    ...(failed ? [`${failed} unavailable`] : [])
  ].join(" \u00b7 ");
  latencyLabel.textContent = `Fact check by ${data.model} in ${(data.elapsed_ms / 1000).toFixed(1)} s`;
}

async function runFactCheck() {
  const claim = searchInput.value.trim();
  if (!claim || searchButton.disabled) return;
  const method = activeMethod;
  const request = ++factCheckRequest;
  currentQuery = claim;
  setFactCheckRunning(true);
  resultsList.replaceChildren();
  errorState.classList.add("hidden");
  emptyState.classList.add("hidden");
  resultCount.textContent = `Checking the top ${FACT_CHECK_TOP_K} abstracts with ${factCheckModel}. This can take a minute\u2026`;
  latencyLabel.textContent = "";
  try {
    const response = await fetch("/api/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ claim, method: method, top_k: FACT_CHECK_TOP_K })
    });
    const payload = await response.json().catch(() => ({}));
    if (request !== factCheckRequest) return;
    if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
    renderFactCheck(payload);
  } catch (error) {
    if (request !== factCheckRequest) return;
    showError(error.message || "Could not connect to the fact-check API.");
    resultCount.textContent = "Fact check unavailable";
  } finally {
    if (request === factCheckRequest) setFactCheckRunning(false);
    if (method === "dense" || method === "hybrid") {
      void checkApiStatus();
    }
  }
}

async function loadFactCheckStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error();
    const status = await response.json();
    factCheckModel = status.fact_check.model;
    factCheckButton.disabled = !status.fact_check.configured;
    factCheckNote.textContent = status.fact_check.configured
      ? `Fact-check asks ${factCheckModel} whether each of the top ${FACT_CHECK_TOP_K} abstracts supports or contradicts the claim.`
      : "Fact checking needs OPENAI_API_KEY in the environment or the project's .env file.";
  } catch (_) {
    factCheckNote.textContent = "Fact checking is unavailable because the API is offline.";
  }
  factCheckNote.classList.remove("hidden");
}

function setFactCheckRunning(running) {
  factCheckRunning = running;
  factCheckButton.disabled = running;
  factCheckButton.textContent = running ? "Checking\u2026" : "Fact-check";
}

function cancelFactCheck() {
  if (!factCheckRunning) return;
  factCheckRequest += 1;
  setFactCheckRunning(false);
}

factCheckButton.addEventListener("click", runFactCheck);
searchForm.addEventListener("submit", cancelFactCheck, { capture: true });
tabs.forEach((tab) => tab.addEventListener("click", cancelFactCheck, { capture: true }));
loadFactCheckStatus();
