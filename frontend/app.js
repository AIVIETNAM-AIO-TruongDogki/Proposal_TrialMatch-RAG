// Backend URL — set via window.TRIALMATCH_API_BASE in index.html before this
// script loads. Empty string means same-origin (only works if something else
// proxies /quota, /meta and /match/stream to the API on this same host).
const API_BASE = window.TRIALMATCH_API_BASE || "";

const form = document.getElementById("match-form");
const textarea = document.getElementById("narrative");
const charCount = document.getElementById("char-count");
const submitBtn = document.getElementById("submit-btn");
const progressEl = document.getElementById("progress");
const resultsEl = document.getElementById("results");
const quotaBar = document.getElementById("quota-bar");
const dataNote = document.getElementById("data-note");

const STAGE_LABELS = {
  extracting: "Extracting patient profile…",
  retrieving: "Retrieving candidate trials (lexical + dense)…",
};

textarea.addEventListener("input", () => {
  charCount.textContent = `${textarea.value.length} / 4000`;
});

async function refreshQuota() {
  try {
    const r = await fetch(`${API_BASE}/quota`);
    const q = await r.json();
    quotaBar.textContent =
      `Live demo budget today: ${q.calls_used_today}/${q.daily_cap} Gemini calls used ` +
      `(${q.remaining} remaining).`;
  } catch {
    quotaBar.textContent = "Demo budget: unavailable.";
  }
}
refreshQuota();
setInterval(refreshQuota, 20000);

// Corpus snapshot date + where the recruitment status comes from. Shown
// permanently: every trial in the index is as of this date, not today.
function snapshotLabel(iso) {
  const d = new Date(`${iso}T00:00:00Z`);
  return isNaN(d) ? iso : d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}
let corpusSnapshot = "2021-04-27";
async function loadMeta() {
  try {
    const m = await (await fetch(`${API_BASE}/meta`)).json();
    if (m.retrieval === "ctgov") {
      dataNote.innerHTML =
        "<strong>Data:</strong> trials are searched live on ClinicalTrials.gov at query time, " +
        "open to patients only; only the extracted condition names are sent there, never your text. " +
        "<strong>Lightweight deployment:</strong> retrieval here is the registry's own search, not the " +
        "evaluated BM25 + dense pipeline over the TREC snapshot; criterion checking is the same. " +
        "Always confirm eligibility with the trial team.";
      return;
    }
    corpusSnapshot = m.corpus_snapshot || corpusSnapshot;
    dataNote.innerHTML =
      `<strong>Data:</strong> trials come from a ClinicalTrials.gov snapshot dated ` +
      `<strong>${escapeHtml(snapshotLabel(corpusSnapshot))}</strong> (TREC Clinical Trials benchmark). ` +
      (m.recruiting_filter
        ? "Only trials that ClinicalTrials.gov lists as open to patients <em>today</em> are shown; " +
          "status is checked live at query time. Criteria text is still the 2021 version — confirm on ClinicalTrials.gov."
        : "Recruitment status shown is as of that snapshot and is likely out of date — confirm on ClinicalTrials.gov.");
  } catch {
    dataNote.innerHTML =
      `<strong>Data:</strong> trials come from a ClinicalTrials.gov snapshot dated ` +
      `<strong>${escapeHtml(snapshotLabel(corpusSnapshot))}</strong>; status and criteria may be out of date.`;
  }
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s ?? "";
  return d.innerHTML;
}

function badgeClass(label) {
  if (label === "satisfied") return "sat";
  if (label === "violated") return "vio";
  return "unv";
}

function setProgress(lines) {
  progressEl.hidden = false;
  progressEl.innerHTML = lines
    .map((l) => `<div class="line ${l.active ? "active" : ""}">${escapeHtml(l.text)}</div>`)
    .join("");
}

function renderCriterionRow(row) {
  const evidenceLine =
    row.label === "unverifiable"
      ? `<div class="unv-note">${escapeHtml(row.label_display)}</div>`
      : `<div class="crit-evidence"><span class="tag">patient narrative:</span> "${escapeHtml(row.patient_evidence)}"</div>`;
  return `
    <div class="crit-row">
      <span class="crit-label ${row.label}">${escapeHtml(row.label)}</span>
      <span class="crit-section">(${escapeHtml(row.section)})</span>
      <div class="crit-quote"><span class="tag">criterion:</span> "${escapeHtml(row.criterion_quote)}"</div>
      ${evidenceLine}
      ${row.reasoning ? `<div class="crit-reasoning">${escapeHtml(row.reasoning)}</div>` : ""}
    </div>`;
}

// Why a criterion has no decision — keys are verify.check()'s rejection reasons.
const NOT_ASSESSED_COPY = {
  criterion_quote_not_in_criterion: "quoted criterion text not found in the trial",
  patient_evidence_empty: "no supporting text cited from the narrative",
  patient_evidence_not_in_narrative: "cited text not found in the narrative",
  criterion_idx_bad: "model answer could not be matched to a criterion",
  label_invalid: "invalid label returned",
};

function notAssessedNote(card) {
  const n = card.n_not_assessed || 0;
  if (!n) return "";
  const reasons = Object.entries(card.not_assessed_reasons || {})
    .map(([k, v]) => `${NOT_ASSESSED_COPY[k] || k} (${v})`)
    .join("; ");
  return `<div class="not-assessed-note">${n} of ${card.n_criteria} criteria were not assessed — ` +
    `the model's answer could not be verified against the source text` +
    `${reasons ? `: ${escapeHtml(reasons)}` : ""}. They count as undetermined, never as disqualifying.</div>`;
}

function renderTrialCard(card) {
  const el = document.createElement("details");
  el.className = "trial-card";
  el.id = `trial-${card.nct_id}`;
  // Unverifiable rows are collapsed, not hidden: on the dev sample they are 60%
  // of all decisions, and one trial had 62 of them — listing each one buries the
  // handful of criteria that actually decided anything.
  const decisive = card.criteria.filter((r) => r.label !== "unverifiable");
  const unknown = card.criteria.filter((r) => r.label === "unverifiable");
  el.innerHTML = `
    <summary>
      <div class="trial-head">
        <div>
          <span class="nct">${escapeHtml(card.nct_id)}</span>
          <h3>${escapeHtml(card.title)}</h3>
          <div class="trial-meta">${escapeHtml(card.phase || "")} ·
            <span class="status">${escapeHtml(card.status || "status unknown")}</span>
            <span class="status-src">(${escapeHtml(card.status_source || "")}${card.status_last_update ? `, registry updated ${escapeHtml(card.status_last_update)}` : ""})</span>
            · <a href="https://clinicaltrials.gov/study/${encodeURIComponent(card.nct_id)}" target="_blank" rel="noopener">view on ClinicalTrials.gov</a></div>
        </div>
      </div>
      <div class="headline">${escapeHtml(card.headline || "")}</div>
      <div class="badge-row">
        <span class="badge sat">${card.n_satisfied} satisfied</span>
        <span class="badge vio">${card.n_violated} violated</span>
        <span class="badge unv">${card.n_unverifiable} unverifiable</span>
        ${card.n_not_assessed ? `<span class="badge na">${card.n_not_assessed} not assessed</span>` : ""}
      </div>
    </summary>
    <div class="criteria-table">
      ${notAssessedNote(card)}
      ${decisive.map(renderCriterionRow).join("")}
      ${unknown.length ? `
        <details class="unknown-group">
          <summary>${unknown.length} criteria could not be determined from the available information</summary>
          ${unknown.map(renderCriterionRow).join("")}
        </details>` : ""}
    </div>`;
  return el;
}

loadMeta();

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

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const narrative = textarea.value.trim();
  if (!narrative) return;

  submitBtn.disabled = true;
  resultsEl.innerHTML = "";
  setProgress([{ text: "Connecting…", active: true }]);

  const showError = (message) => {
    const box = document.createElement("div");
    box.className = "error-box";
    box.textContent = message;
    resultsEl.prepend(box);
  };

  const handlers = {
    stage({ stage }) {
      setProgress([{ text: STAGE_LABELS[stage] || stage, active: true }]);
    },

    profile({ profile }) {
      const note = profile
        ? "Patient profile extracted."
        : "Extraction failed — falling back to raw narrative for retrieval.";
      setProgress([
        { text: "Extracting patient profile… done", active: false },
        { text: note, active: true },
      ]);
    },

    candidates({ nct_ids, status_filter: sf }) {
      const lines = [{ text: "Retrieving candidate trials… done", active: false }];
      if (sf && sf.source === "ctgov_search") {
        lines.push({ text: sf.error
          ? `ClinicalTrials.gov search failed (${sf.error}).`
          : `Searched ClinicalTrials.gov for "${sf.query}": ${sf.found} open trials screened, ` +
            `${sf.demographic_excluded} excluded by age/sex, ${sf.no_criteria} without parseable criteria.`,
          active: false });
      } else if (sf && sf.applied) {
        lines.push({ text: `Checked current status of ${sf.checked} top-ranked trials on ClinicalTrials.gov — ${sf.open} open to patients today.`, active: false });
      } else if (sf && sf.source === "snapshot" && sf.error) {
        lines.push({ text: `Could not reach ClinicalTrials.gov (${sf.error}) — showing unfiltered results; status shown is from the ${sf.corpus_snapshot} snapshot.`, active: false });
      }
      if (!nct_ids.length) {
        lines.push({ text: "No currently-open trial found among the top-ranked candidates.", active: false });
      } else {
        lines.push({ text: `Reasoning over ${nct_ids.length} candidate trials — 0/${nct_ids.length} done`, active: true });
      }
      setProgress(lines);
      progressEl.dataset.lines = JSON.stringify(nct_ids.length ? lines.slice(0, -1) : lines);
      progressEl.dataset.total = nct_ids.length;
      progressEl.dataset.done = "0";
    },

    trial_result(card) {
      resultsEl.appendChild(renderTrialCard(card));
      const total = Number(progressEl.dataset.total || "0");
      const done = Number(progressEl.dataset.done || "0") + 1;
      progressEl.dataset.done = String(done);
      const prev = JSON.parse(progressEl.dataset.lines || "[]");
      setProgress([...prev,
        { text: `Reasoning over ${total} candidate trials — ${done}/${total} done`, active: done < total }]);
    },

    trial_error({ message }) {
      const box = document.createElement("div");
      box.className = "error-box";
      box.textContent = `One trial failed and was skipped: ${message}`;
      resultsEl.appendChild(box);
    },

    done({ ranked, elapsed_seconds }) {
      // Xep lai the theo dung thu tu cuoi cung — trial_result den khong theo thu tu.
      ranked.forEach((nct) => {
        const el = document.getElementById(`trial-${nct}`);
        if (el) resultsEl.appendChild(el);
      });
      const prev = JSON.parse(progressEl.dataset.lines || "[]");
      setProgress([...prev, { text: `Done in ${elapsed_seconds}s.`, active: false }]);
      refreshQuota();
    },

    error({ message }) {
      showError(message || "Request failed.");
    },
  };

  try {
    const resp = await fetch(`${API_BASE}/match/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ narrative }),
    });
    if (!resp.ok || !resp.body) {
      showError(`Request failed (HTTP ${resp.status}).`);
      return;
    }
    for await (const { event, data } of readSSE(resp)) {
      const h = handlers[event];
      if (!h) continue;
      let payload = {};
      try { payload = JSON.parse(data); } catch { /* keep {} */ }
      h(payload);
      if (event === "done" || event === "error") break;
    }
  } catch {
    showError("Connection lost.");
  } finally {
    submitBtn.disabled = false;
  }
});
