/* Card Advisor UI — vanilla JS, talks to the FastAPI backend on the same origin. */

const $ = (sel) => document.querySelector(sel);
const fmt = (n) => "$" + Number(n).toLocaleString(undefined, { maximumFractionDigits: 2 });
const nice = (cat) => cat.replaceAll("_", " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- tabs ---------- */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $("#" + btn.dataset.tab).classList.add("active");
  });
});

/* ---------- dashboard ---------- */
async function loadDashboard() {
  try {
    const prof = await (await fetch("/profile")).json();
    $("#stat-spend").textContent = fmt(prof.total_spend);
    $("#stat-txs").textContent = prof.n_transactions;

    $("#profile-bars").innerHTML = prof.categories.slice(0, 8).map((c) => `
      <div class="bar-row">
        <span class="bar-cat" title="${esc(c.top_merchants.join(", "))}">${nice(c.category)}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${c.share_pct}%"></div></div>
        <span class="bar-amt">${fmt(c.total)}</span>
      </div>`).join("");
  } catch {
    $("#profile-bars").innerHTML = `<p class="muted">No Plaid data — run <code>scripts/fetch_plaid.py</code></p>`;
  }

  try {
    const fc = await (await fetch("/forecast")).json();
    if (fc.error) throw new Error(fc.error);
    $("#stat-rewards").textContent = fmt(fc.projected_total_rewards_best_cards) + "/mo";
    $("#stat-extra").textContent = "+" + fmt(fc.extra_rewards_per_month) + "/mo";
    $("#forecast-model").textContent = `trained on ${fc.model.dataset} · MAE ${fmt(fc.model.metrics.mae_model)}`;
    $("#forecast-table").innerHTML = `
      <table>
        <tr><th>Category</th><th>Predicted spend</th><th>Best card</th><th>Rewards</th></tr>
        ${fc.categories.map((r) => `
          <tr>
            <td>${nice(r.category)}</td>
            <td class="num">${fmt(r.predicted_spend)}</td>
            <td>${esc(r.best_card)}</td>
            <td class="num pos">${fmt(r.projected_rewards)}</td>
          </tr>`).join("")}
      </table>`;
  } catch (e) {
    $("#forecast-table").innerHTML = `<p class="muted">${esc(e.message || "Forecast unavailable")} — run <code>scripts/train_spend_model.py</code></p>`;
  }

  try {
    const reco = await (await fetch("/recommendations")).json();
    $("#reco-list").innerHTML = reco.recommendations.map((r) => `
      <div class="reco">
        <div class="cat">${nice(r.category)} · ${r.share_pct}% of spend</div>
        <div class="card-name">${esc(r.best_card)}</div>
        <div class="meta">${fmt(r.monthly_spend)} spent · earns ${r.effective_return_pct}%<br>
          ${esc((r.top_merchants || []).slice(0, 3).join(", "))}</div>
        <div class="gain">+${fmt(r.missed_rewards_vs_1pct_card)} vs a 1% card</div>
      </div>`).join("");
  } catch {
    $("#reco-list").innerHTML = `<p class="muted">Recommendations unavailable.</p>`;
  }
}

/* ---------- chat ---------- */
const log = $("#chat-log");

function addMsg(cls, html) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerHTML = html;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

async function sendChat(text) {
  addMsg("user", esc(text));
  const pending = addMsg("bot", `<span class="muted">Thinking…</span>`);
  const btn = $("#chat-form button");
  btn.disabled = true;
  try {
    const r = await (await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    })).json();

    const cards = (r.recommendations || []).map((c) => `
      <div class="mini-card"><b>${esc(c.card)}</b> · ${esc(c.country)}<br>
        <span class="pct">${c.effective_return_pct}% back</span> · fee ${esc(c.annual_fee)}</div>`).join("");

    const tags = (r.semantic_matches || []).map((m) =>
      `<span class="chip" title="${esc(m.issuer)}">${esc(m.name)}</span>`).join("");

    pending.innerHTML = `
      <p>${esc(r.explanation)}</p>
      ${cards ? `<div class="cards-row">${cards}</div>` : ""}
      ${tags ? `<div class="tags">${tags}</div>` : ""}
      <p class="muted" style="margin-top:8px;font-size:11.5px">
        detected: ${nice(r.detected_category)}${r.detected_country ? " · " + r.detected_country : ""} ·
        ${r.llm_used ? "LLM answer (Ollama)" : "template answer — install Ollama for LLM reasoning"}</p>`;
  } catch {
    pending.innerHTML = `<p class="muted">Something went wrong — is the server running?</p>`;
  }
  btn.disabled = false;
  log.scrollTop = log.scrollHeight;
}

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  sendChat(text);
});

document.querySelectorAll(".suggest").forEach((b) =>
  b.addEventListener("click", () => sendChat(b.textContent)));

/* ---------- explore ---------- */
let country = "";
let searchTimer;

$("#country-chips").addEventListener("click", (e) => {
  if (!e.target.dataset || e.target.dataset.country === undefined) return;
  document.querySelectorAll("#country-chips .chip").forEach((c) => c.classList.remove("active"));
  e.target.classList.add("active");
  country = e.target.dataset.country;
  runSearch();
});

$("#search-input").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(runSearch, 350);
});

async function runSearch() {
  const q = $("#search-input").value.trim();
  const box = $("#search-results");
  if (q.length < 3) {
    box.innerHTML = `<p class="muted">Type at least 3 characters to search the full card knowledge base.</p>`;
    return;
  }
  box.innerHTML = `<p class="muted">Searching…</p>`;
  try {
    const params = new URLSearchParams({ q, k: 12 });
    if (country) params.set("country", country);
    const results = await (await fetch("/cards/search?" + params)).json();
    if (!results.length) {
      box.innerHTML = `<p class="muted">No matches.</p>`;
      return;
    }
    box.innerHTML = results.map((r) => `
      <div class="result">
        <div class="top">
          <span class="name">${esc(r.name)}</span>
          <span class="flag">${esc(r.country)} · ${esc(r.annual_fee)}</span>
        </div>
        <span class="issuer">${esc(r.issuer)} · source: ${esc(r.source)}</span>
        <p class="doc">${esc(r.document)}</p>
      </div>`).join("");
  } catch {
    box.innerHTML = `<p class="muted">Search failed — is the index built? Run <code>scripts/ingest.py</code></p>`;
  }
}

/* ---------- valuations ---------- */
async function loadValuations() {
  try {
    const data = await (await fetch("/valuations")).json();
    $("#tpg-date").textContent = data.as_of || "";
    const groups = {};
    (data.valuations || []).forEach((v) => (groups[v.category] = groups[v.category] || []).push(v));
    $("#valuation-tables").innerHTML = Object.entries(groups).map(([cat, rows]) => `
      <h2 style="margin-top:18px">${esc(cat)}</h2>
      <table>
        <tr><th>Program</th><th>Cents / point</th><th>Notes</th></tr>
        ${rows.sort((a, b) => b.cents_per_point - a.cents_per_point).map((v) => `
          <tr>
            <td>${esc(v.program)}</td>
            <td class="num pos">${v.cents_per_point.toFixed(2)}¢</td>
            <td class="muted">${esc(v.notes || "")}</td>
          </tr>`).join("")}
      </table>`).join("");
  } catch {
    $("#valuation-tables").innerHTML = `<p class="muted">Valuations unavailable — run <code>scripts/fetch_knowledge.py --only tpg</code></p>`;
  }
}

loadDashboard();
loadValuations();
