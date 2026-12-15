"use strict";

const API_BASE = window.TRIALMATCH_API_BASE || "";
const byId = id => document.getElementById(id);
const form = byId("match-form");
const textarea = byId("narrative");
const submitBtn = byId("submit-btn");
const examples = form.querySelectorAll("[data-case]");
const matches = byId("matches");
const progress = byId("progress");
const results = byId("results");
const narrow = window.matchMedia("(max-width: 850px)");
const steps = [...byId("steps").children];
const stepIcons = steps.map(step => step.querySelector("use").getAttribute("href"));
let busy = false;
let overBudget = false;
let submittedText = null;

const cases = {
  breast: "A 52-year-old woman has HER2-positive metastatic breast cancer with liver metastases. She previously received trastuzumab and paclitaxel. Imaging shows disease progression. ECOG performance status is 1. No known brain metastases.",
  diabetes: "A 58-year-old man has had type 2 diabetes for eight years. His latest HbA1c is 8.4% on metformin. He also has hypertension controlled with lisinopril. He has never used insulin and has no history of heart failure.",
  asthma: "A 34-year-old woman has persistent asthma despite daily inhaled corticosteroid therapy. She needed two courses of oral steroids in the past year. Blood eosinophil count is 420 cells/µL. She has never smoked.",
};

function element(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text != null) el.textContent = text;
  return el;
}

function updateControls() {
  textarea.readOnly = busy;
  byId("clear").disabled = busy || !textarea.value;
  for (const button of examples) {
    button.disabled = busy;
    button.setAttribute("aria-pressed", String(textarea.value === cases[button.dataset.case]));
  }
  byId("char-count").textContent = textarea.value.length.toLocaleString("en-US") + " / 4,000";
  submitBtn.disabled = busy || overBudget;
  submitBtn.querySelector("span").textContent = busy ? "Matching trials…" :
    overBudget ? "Daily budget reached" : "Find matching trials";
  byId("limit").hidden = !overBudget || busy;
}

async function getJSON(path) {
  const response = await fetch(API_BASE + path, { cache: "no-store" });
  if (!response.ok) throw new Error();
  return response.json();
}

async function refreshQuota() {
  const budget = byId("quota-bar");
  const meter = document.querySelector(".meter");
  try {
    const { calls_used_today: used, daily_cap: cap, remaining } = await getJSON("/quota");
    if (![used, cap, remaining].every(Number.isFinite)) throw new Error();
    budget.textContent = `${used}/${cap} Gemini calls used today · ${remaining} left`;
    meter.style.setProperty("--used", Math.min(100, cap ? used / cap * 100 : 100) + "%");
    // /match/stream reserves one extraction call plus LIVE_TOP_N (5).
    overBudget = remaining < 6;
  } catch {
    budget.textContent = "Today’s Gemini usage is unavailable.";
    meter.style.removeProperty("--used");
    overBudget = false;
  }
  budget.closest(".budget").classList.toggle("low", overBudget);
  updateControls();
}

function snapshotLabel(iso) {
  const date = new Date(iso + "T00:00:00Z");
  return isNaN(date) ? iso : date.toLocaleDateString("en-GB", {
    day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
  });
}

async function loadMeta() {
  const mode = byId("mode");
  const note = byId("data-note");
  try {
    const meta = await getJSON("/meta");
    if (meta.retrieval === "ctgov") {
      mode.textContent = "ClinicalTrials.gov live search";
      note.textContent = "This lightweight search sends only profile terms to ClinicalTrials.gov. Your narrative stays out of the registry query. This is not the evaluated BM25 + dense retrieval pipeline over the TREC snapshot. Criterion checks are unchanged.";
    } else if (meta.retrieval === "local" && meta.corpus_snapshot) {
      mode.textContent = "TREC snapshot · " + snapshotLabel(meta.corpus_snapshot);
      note.textContent = "Trial criteria come from the ClinicalTrials.gov snapshot. " +
        (meta.recruiting_filter
          ? "We check recruitment live on ClinicalTrials.gov for trials open to patients. If that check fails, results show snapshot status."
          : "Recruitment status also comes from the snapshot. There is no live check.") +
        " Confirm current criteria and status with the trial team.";
    } else {
      throw new Error();
    }
  } catch {
    mode.textContent = "Unavailable";
    note.textContent = "We could not verify the trial data source. Status and criteria may be outdated. Confirm both on ClinicalTrials.gov.";
  }
}

function showProfile({ profile, dropped }) {
  const facts = byId("facts");
  byId("profile").hidden = false;
  const list = element("dl");
  const fields = {
    conditions: "Conditions", biomarkers: "Biomarkers", prior_treatments: "Prior treatments",
    labs: "Lab results", comorbidities: "Comorbidities",
  };
  function add(label, value) {
    const row = element("div");
    const description = element("dd");
    description.append(value);
    row.append(element("dt", "", label), description);
    list.append(row);
  }
  if (profile?.age) add("Age", element("span", "", `${profile.age.value} ${profile.age.unit}`));
  if (profile?.sex) add("Sex", element("span", "", profile.sex.value));
  for (const [key, label] of Object.entries(fields)) {
    if (!profile?.[key]?.length) continue;
    const items = element("ul");
    for (const item of profile[key]) {
      const entry = element("li", "", item.name);
      if (item.status === "negated") entry.prepend(element("span", "negated", "Negated · "));
      items.append(entry);
    }
    add(label, items);
  }
  facts.replaceChildren(list.children.length ? list : element("p", "",
    profile ? "No profile facts could be verified." : "Profile extraction failed. Review any results with extra care."));
  byId("profile").open = !narrow.matches || !list.children.length;
  if (dropped?.length) facts.append(element("p", "", `Unverified profile entries omitted: ${dropped.length}.`));
}

const outcomes = [
  ["satisfied", "Met"], ["violated", "Not met"],
  ["unverifiable", "Unverifiable"], ["not_assessed", "Not assessed"],
];
const reasons = new Map([
  ["criterion_quote_not_in_criterion", "Criterion quote missing from trial text"],
  ["patient_evidence_empty", "No narrative evidence cited"],
  ["patient_evidence_not_in_narrative", "Quote missing from narrative"],
  ["criterion_idx_bad", "Could not match answer to criterion"],
  ["label_invalid", "Invalid assessment label"],
]);

function criterionRow(row) {
  const item = element("li", "criterion");
  const [key, label] = outcomes.find(([key]) => key === row.label) || outcomes[2];
  item.append(element("strong", "outcome " + key, label));
  const quotes = element("div", "quotes");
  for (const [title, quote] of [["Trial criterion", row.criterion_quote], ["Patient narrative", row.patient_evidence]]) {
    const block = element("div");
    block.append(element("h5", "", title), quote
      ? element("blockquote", "", quote)
      : element("p", "missing", "No quote provided."));
    quotes.append(block);
  }
  item.append(quotes);
  if (key === "unverifiable") {
    item.append(element("p", "explanation", row.reasoning || "The available information cannot settle this criterion."));
  } else if (row.reasoning) item.append(element("p", "reasoning", row.reasoning));
  return item;
}

function evidence(card) {
  const details = element("details", "evidence");
  details.append(element("summary", "", "Criterion evidence"));
  for (const [key, label] of [["inclusion", "Inclusion"], ["exclusion", "Exclusion"], ["unknown", "Unspecified section"]]) {
    const rows = card.criteria.filter(row => (row.section || "unknown") === key);
    if (!rows.length) continue;
    details.append(element("h4", "", `${label} (${rows.length})`));
    if (key === "exclusion") {
      details.append(element("p", "reasoning",
        "For exclusions, “Met” means the exclusion does not apply. “Not met” means it applies."));
    }
    const decided = element("ul");
    const unknown = element("ul");
    for (const row of rows) {
      (row.label === "unverifiable" ? unknown : decided).append(criterionRow(row));
    }
    if (decided.children.length) details.append(decided);
    if (unknown.children.length) {
      const group = element("details", "undetermined");
      group.append(element("summary", "",
        `Unverifiable (${unknown.children.length}) · Insufficient information`), unknown);
      details.append(group);
    }
  }
  return details;
}

function renderTrialCard(card) {
  const article = element("article", "trial-card");
  const top = element("div", "trial-top");
  const rank = element("span", "rank");
  const id = card.nct_id;
  const valid = /^NCT\d{8}$/.test(id);
  const identifier = element(valid ? "a" : "span", "nct", id);
  if (valid) {
    identifier.href = "https://clinicaltrials.gov/study/" + encodeURIComponent(id);
    identifier.target = "_blank";
    identifier.rel = "noopener noreferrer";
    identifier.title = "Open on ClinicalTrials.gov in a new tab";
    identifier.append(byId("link-icon").content.cloneNode(true));
  }
  top.append(rank, identifier);
  if (card.phase) top.append(element("span", "phase", card.phase));
  top.append(element("strong", "status", card.status || "Status unknown"));
  const source = "Status source: " + (card.status_source || "unknown") +
    (card.status_last_update ? " · Registry updated " + card.status_last_update : "");
  article.append(top, element("h3", "", card.title || "Untitled trial"), element("p", "source", source));
  const headline = card.n_criteria ? card.headline : "No criteria available for assessment. Clinician review required.";
  // Separate the assessment, verified fraction and review notice for scanning.
  const summary = element("p", "headline");
  const parts = headline.split(" — ");
  if (parts.length === 3) {
    const [assessment, fraction, review] = parts;
    summary.append(element("strong", "", assessment), element("span", "",
      ` (${fraction}). ${review.charAt(0).toUpperCase()}${review.slice(1)}`));
  } else {
    summary.textContent = headline;
  }
  article.append(summary);

  const bar = element("div", "bar");
  bar.setAttribute("aria-hidden", "true");
  const legend = element("ul", "legend");
  for (const [key, label] of outcomes) {
    const count = Number(card["n_" + key]) || 0;
    if (count > 0) {
      const segment = element("span", key);
      segment.style.flexGrow = count;
      bar.append(segment);
    }
    legend.append(element("li", key, count + " " + label));
  }
  article.append(bar, legend);
  if (card.n_not_assessed) {
    const note = element("div", "not-assessed",
      `No verified answer for ${card.n_not_assessed} of ${card.n_criteria} criteria. These remain unresolved and never disqualify a patient.`);
    for (const [key, count] of Object.entries(card.not_assessed_reasons || {})) {
      note.append(element("p", "", `${reasons.get(key) || key} (${count})`));
    }
    article.append(note);
  }
  if (card.criteria.length) article.append(evidence(card));
  return article;
}

// Minimal Server-Sent Events reader over fetch(): EventSource can only GET,
// and the narrative must not travel in a URL. Yields {event, data} per
// message; handles \r\n (sse-starlette's default) and ": ping" comments.
async function* readSSE(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let pendingCR = false; // a chunk may end between the "\r" and "\n" of one "\r\n"
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    let chunk = decoder.decode(value, { stream: true });
    if (pendingCR) { chunk = "\r" + chunk; pendingCR = false; }
    if (chunk.endsWith("\r")) { pendingCR = true; chunk = chunk.slice(0, -1); }
    buf += chunk.replace(/\r\n?/g, "\n");
    let sep;
    while ((sep = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (!line || line.startsWith(":")) continue;
        const i = line.indexOf(":");
        const field = i === -1 ? line : line.slice(0, i);
        const val = i === -1 ? "" : line.slice(i + 1).replace(/^ /, "");
        if (field === "event") event = val;
        else if (field === "data") data.push(val);
      }
      if (data.length) yield { event, data: data.join("\n") };
    }
  }
}

function setStep(index, message) {
  steps.forEach((step, i) => {
    step.classList.toggle("complete", i < index);
    if (i === index) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
    step.querySelector("use").setAttribute("href", i < index ? "#check" : stepIcons[i]);
  });
  progress.textContent = message;
}

function setState(state, label) {
  byId("state").textContent = label;
  matches.dataset.state = state;
  document.querySelector(".workspace").classList.toggle("active", Boolean(state));
  byId("empty").hidden = Boolean(state);
}

function resetResults() {
  results.replaceChildren();
  byId("errors").replaceChildren();
  byId("facts").replaceChildren();
  byId("profile").hidden = true;
  byId("search-note").hidden = true;
  byId("search-note").textContent = "";
  byId("unknown-note").hidden = true;
  submittedText = null;
  setState("", "");
  setStep(-1, "");
}

function syncNarrative() {
  // A restored form value can change without firing an input event.
  if (submittedText !== null && textarea.value !== submittedText) resetResults();
  updateControls();
}

function edit() {
  byId("validation").textContent = "";
  textarea.removeAttribute("aria-invalid");
  syncNarrative();
}

textarea.addEventListener("input", edit);
textarea.addEventListener("change", syncNarrative);
window.addEventListener("pageshow", syncNarrative);
function fill(text) {
  resetResults();
  textarea.value = text;
  edit();
  textarea.focus();
}
byId("clear").addEventListener("click", () => fill(""));
for (const button of examples) {
  button.addEventListener("click", () => fill(cases[button.dataset.case]));
}

function showSearch(info) {
  if (!info) return;
  const note = byId("search-note");
  note.hidden = false;
  note.classList.toggle("warning", Boolean(info.error));
  if (info.source === "ctgov_search") {
    note.textContent = info.error
      ? `ClinicalTrials.gov search failed (${info.error}).`
      : `ClinicalTrials.gov${info.query ? " · “" + info.query + "”" : ""} · ${info.found} open trials found, ${info.checked ?? info.found} checked, ${info.demographic_excluded} excluded by age or sex, ${info.no_criteria} without readable criteria.`;
  } else if (info.applied) {
    note.textContent = `ClinicalTrials.gov listed ${info.open} of ${info.checked} trials checked as open to patients.`;
  } else {
    note.textContent = (info.error ? `Live status check failed (${info.error}). ` : "") +
      `Unfiltered trials. Recruitment status is from the ${info.corpus_snapshot} snapshot and may be outdated.`;
  }
}

function reportError(message) {
  byId("errors").append(element("p", "", message));
}

function fail(message) {
  setState("failed", "Interrupted");
  steps.forEach(step => step.removeAttribute("aria-current"));
  progress.textContent = results.childElementCount ? "Partial results only. Ranking is incomplete." : "";
  reportError(message || "Search failed. Please try again.");
}

async function runMatch(narrative) {
  const cards = new Map();
  let total = 0;
  let skipped = 0;
  let searchError;

  function updateProgress() {
    const processed = cards.size + skipped;
    if (processed >= total && cards.size) setStep(3, "Ranking trials…");
    else setStep(2, `Checking criteria · ${processed} of ${total} trials processed`);
  }

  const handlers = {
    stage({ stage }) {
      if (stage === "extracting") setStep(0, "Extracting patient profile…");
      if (stage === "retrieving") setStep(1, "Searching for candidate trials…");
    },
    profile: showProfile,
    candidates({ nct_ids, status_filter }) {
      total = nct_ids.length;
      showSearch(status_filter);
      if (status_filter?.source === "ctgov_search") searchError = status_filter.error;
      if (total) updateProgress();
    },
    trial_result(card) {
      byId("unknown-note").hidden = false;
      const article = renderTrialCard(card);
      cards.set(card.nct_id, article);
      results.append(article);
      updateProgress();
    },
    trial_error({ message }) {
      skipped++;
      reportError("One trial was skipped. " + message);
      updateProgress();
    },
    done({ ranked, elapsed_seconds }) {
      if (searchError) {
        fail(searchError === "no condition extracted from the narrative"
          ? "Check that the narrative includes a condition, then try again."
          : "The registry search could not finish. Please try again later.");
        return;
      }
      if (!cards.size) {
        if (total) fail("No trial assessments were returned. Please try again.");
        else {
          setState("done", "No matches");
          setStep(2, "No candidate trials found. Try another case or add condition details.");
          steps[2].removeAttribute("aria-current");
        }
        return;
      }
      // The stream arrives in completion order. Only done.ranked supplies ranks.
      const focused = results.contains(document.activeElement) && document.activeElement;
      ranked.forEach((id, index) => {
        const article = cards.get(id);
        if (!article) return;
        article.querySelector(".rank").textContent = "#" + (index + 1);
        results.append(article);
      });
      if (focused) focused.focus();
      setState("done", skipped ? "With errors" : "Complete");
      setStep(4, `${cards.size} ${cards.size === 1 ? "trial" : "trials"} ranked in ${elapsed_seconds}s${skipped ? " · " + skipped + " skipped" : ""}`);
    },
    error({ message }) {
      if (message?.includes("het ngan sach")) fail("The daily Gemini budget is exhausted. Try again tomorrow.");
      else if (message?.includes("vuot gioi han request")) fail("Hourly search limit reached. Please try again later.");
      else if (message?.includes("demo dang ban")) fail("The demo is busy. Please try again in a few seconds.");
      else fail(message);
    },
  };

  const response = await fetch(API_BASE + "/match/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ narrative }),
  });
  if (!response.ok || !response.body) {
    fail(`Request failed (HTTP ${response.status}). Please try again.`);
    return;
  }
  for await (const { event, data } of readSSE(response)) {
    if (textarea.value !== submittedText) {
      resetResults();
      return;
    }
    if (!Object.hasOwn(handlers, event)) continue;
    handlers[event](JSON.parse(data));
    if (event === "done" || event === "error") return;
  }
  fail("The stream ended unexpectedly. Please try again.");
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || overBudget) return;
  const narrative = textarea.value.trim();
  if (!narrative || textarea.value.length > 4000) {
    byId("validation").textContent = "Enter a narrative of up to 4,000 characters.";
    textarea.setAttribute("aria-invalid", "true");
    textarea.focus();
    return;
  }
  busy = true;
  updateControls();
  resetResults();
  submittedText = textarea.value;
  setState("busy", "In progress");
  setStep(0, "Connecting…");
  if (narrow.matches) {
    matches.focus({ preventScroll: true });
    matches.scrollIntoView({ block: "start" });
  }
  try {
    await runMatch(narrative);
  } catch {
    fail("Could not read the trial search response. Check your connection and try again.");
  } finally {
    busy = false;
    updateControls();
    refreshQuota();
  }
});

updateControls();
loadMeta();
refreshQuota();
setInterval(refreshQuota, 20000);
