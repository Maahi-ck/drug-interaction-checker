const API = location.port === "5500" ? "http://localhost:8000/api" : "/api";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const pct = (x) => (x * 100).toFixed(1) + "%";
const looksLikeSmiles = (s) => /[=#()\[\]@]|^[A-Za-z0-9]*[cnos]1/.test(s) && !/\s/.test(s);
const ref = (s) => (looksLikeSmiles(s) ? {smiles: s, name: "query molecule"} : s);

async function api(path, body) {
  const r = await fetch(API + path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
const busy = (el) => { el.innerHTML = `<p class="muted">Working…</p>`; };
const fail = (el, e) => { el.innerHTML = `<p class="err">${esc(e.message)}</p>`; };

const loaded = {};
document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
  document.querySelectorAll(".tab,[data-p]").forEach((e) => e.classList.remove("on"));
  t.classList.add("on");
  document.querySelector(`[data-p="${t.dataset.t}"]`).classList.add("on");
  if (!loaded[t.dataset.t]) { loaded[t.dataset.t] = true; ({model: loadModel, data: loadData, drug: runDrug, regimen: runRegimen})[t.dataset.t]?.(); }
});

function autocomplete(input, onPick) {
  const box = input.parentElement.querySelector(".sugg");
  let timer, items = [], hl = -1;
  const close = () => { box.classList.remove("on"); hl = -1; };
  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (q.length < 2 || looksLikeSmiles(q)) return close();
    timer = setTimeout(async () => {
      items = await api(`/v2/search?q=${encodeURIComponent(q)}&limit=8`).catch(() => []);
      box.innerHTML = items.map((d, i) => `<div data-i="${i}">${esc(d.name)} <small>${esc(d.drug_id)} · ${d.known_interactions} known${d.matched !== d.name ? " · " + esc(d.matched) : ""}</small></div>`).join("");
      box.classList.toggle("on", items.length > 0);
    }, 150);
  });
  box.addEventListener("mousedown", (e) => { const el = e.target.closest("[data-i]"); if (el) { pick(+el.dataset.i); e.preventDefault(); } });
  input.addEventListener("keydown", (e) => {
    if (!box.classList.contains("on")) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      hl = (hl + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      box.querySelectorAll("div").forEach((d, i) => d.classList.toggle("hl", i === hl));
      e.preventDefault();
    } else if (e.key === "Enter" && hl >= 0) { pick(hl); e.preventDefault(); }
    else if (e.key === "Escape") close();
  });
  input.addEventListener("blur", () => setTimeout(close, 150));
  function pick(i) { input.value = items[i].name; close(); onPick?.(items[i]); }
}

const tags = (x) => `<span class="tag sev ${x.severity}">${x.severity}</span><span class="tag ${x.kind.toLowerCase()}" title="${esc(x.kind_text)}">${x.kind === "PK" ? "Pharmacokinetic" : "Pharmacodynamic"} · ${esc(x.stage)}</span><span class="tag">${esc(x.system)}</span>`;
const bar = (label, v, extra = "") => `<div class="bar"><div class="track"><div class="fill" style="width:${Math.max(1, v * 100)}%"></div><div class="lbl" title="${esc(label)}">${esc(label)}</div></div><div class="val">${extra || pct(v)}</div></div>`;

// ---------- pair ----------
autocomplete($("pa")); autocomplete($("pb"));
$("pairForm").onsubmit = (e) => { e.preventDefault(); runPair(); };
document.querySelectorAll("[data-pair]").forEach((a) => a.onclick = (e) => { e.preventDefault(); const v = a.dataset.pair.split("|"); $("pa").value = v[0]; $("pb").value = v[1]; runPair(); });

async function runPair() {
  const out = $("pairOut"); busy(out);
  try {
    const r = await api("/v2/pair", {a: ref($("pa").value), b: ref($("pb").value), explain: true, top_k: 3});
    let h = "";
    for (const d of r.directions) {
      const top = d.documented || d.predictions[0];
      h += `<div class="card dir ${top ? top.severity : ""}"><h3>${esc(d.perpetrator)} &rarr; ${esc(d.victim)}</h3>`;
      if (d.documented) h += `<div class="doc"><b>Documented in DrugBank:</b> ${esc(d.documented.text)}<br>${tags(d.documented)}<div class="muted">Monitor: ${esc(d.documented.monitor)}</div></div>`;
      else h += `<p class="muted">No documented interaction this direction. Model prediction below.</p>`;
      h += `<div class="muted">Model top predictions (SafeRx-Net)</div>` + d.predictions.map((p) => bar(p.text, p.probability)).join("");
      if (!d.documented && d.predictions[0]) h += `<div>${tags(d.predictions[0])}<div class="muted">Monitor: ${esc(d.predictions[0].monitor)}</div></div>`;
      h += `</div>`;
    }
    if (r.explanation) {
      const e = r.explanation;
      h += `<div class="card"><h3>Why this prediction?</h3><p>Top predicted mechanism: <b>${esc(e.text)}</b>. Highlighted atoms contributed most to the model's decision (<span style="color:var(--major)">red = pushes toward</span>, <span style="color:var(--blue)">blue = pushes against</span>).</p><div class="cols2">
        <div><div class="muted">${esc(e.drug_a.name)}</div><div class="mol">${e.drug_a.heatmap_svg}</div></div>
        <div><div class="muted">${esc(e.drug_b.name)}</div><div class="mol">${e.drug_b.heatmap_svg}</div></div></div>
        <h3>Nearest documented analogues</h3><p class="muted">Known pairs of the same type with structurally similar drugs — case-based evidence.</p>
        <div class="scroll"><table><tr><th>Perpetrator</th><th>Victim</th><th class="num">sim. A</th><th class="num">sim. B</th></tr>
        ${e.analogues.map((a) => `<tr><td>${esc(a.perpetrator)}</td><td>${esc(a.victim)}</td><td class="num">${a.similarity_a}</td><td class="num">${a.similarity_b}</td></tr>`).join("")}</table></div></div>`;
    }
    out.innerHTML = h;
  } catch (e) { fail(out, e); }
}

// ---------- regimen ----------
const reg = ["warfarin", "aspirin", "simvastatin", "clarithromycin", "omeprazole"];
autocomplete($("regIn"), (d) => { if (!reg.includes(d.name)) reg.push(d.name); $("regIn").value = ""; regChips(); });
$("regIn").addEventListener("keydown", (e) => { if (e.key === "Enter" && !$("regIn").parentElement.querySelector(".sugg").classList.contains("on")) { e.preventDefault(); const v = $("regIn").value.trim(); if (v) { reg.push(v); $("regIn").value = ""; regChips(); } } });
function regChips() { $("regChips").innerHTML = reg.map((d, i) => `<span class="chip">${esc(d)} <button type="button" data-i="${i}">&times;</button></span>`).join(""); }
$("regChips").onclick = (e) => { if (e.target.dataset.i != null) { reg.splice(+e.target.dataset.i, 1); regChips(); } };
$("regForm").onsubmit = (e) => { e.preventDefault(); runRegimen(); };

async function runRegimen() {
  regChips();
  const out = $("regOut"); if (reg.length < 2) { out.innerHTML = `<p class="muted">Add at least two drugs.</p>`; return; }
  busy(out);
  try {
    const num = (id) => $(id).value === "" ? null : Number($(id).value);
    const patient = {age: num("rAge"), egfr: num("rEgfr"), pregnant: $("rPreg").checked, allergies: $("rAll").value.split(",").map((s) => s.trim()).filter(Boolean)};
    const r = await api("/v2/regimen", {drugs: reg.map(ref), patient});
    const L = {high: "High risk", moderate: "Moderate risk", low: "Low risk", none: "No interactions found"};
    let h = `<div class="risk ${r.risk_level}">${L[r.risk_level]}</div>
      <div class="kpis"><div class="kpi"><b>${r.n_drugs}</b>drugs</div><div class="kpi"><b>${r.pairs_checked}</b>ordered pairs</div><div class="kpi"><b>${r.risk_score}</b>risk score</div><div class="kpi"><b>${r.findings.length}</b>findings</div></div>`;
    if (r.polypharmacy) h += `<p class="muted">⚠ Polypharmacy (≥5 drugs): higher risk of adverse events and prescribing cascades.</p>`;
    const sys = Object.entries(r.system_burden); const mx = Math.max(1, ...sys.map((s) => s[1]));
    if (sys.length) h += `<h3>Organ-system burden</h3>` + sys.map(([k, v]) => bar(k, v / mx, v.toFixed(1))).join("");
    if (r.patient_alerts?.length) { h += `<h3>Patient-specific alerts</h3>`; for (const a of r.patient_alerts) h += `<div class="card dir ${a.level}"><b>${esc(a.type)}</b> <span class="tag sev ${a.level}">${a.level}</span><p>${esc(a.message)}</p></div>`; }
    h += `<h3>Interactions (ranked)</h3><div class="scroll"><table><tr><th>Drug A</th><th>Drug B</th><th>Effect</th><th>Severity</th><th class="num">Conf.</th><th>Source</th></tr>`;
    for (const f of r.findings) h += `<tr><td>${esc(f.perpetrator)}</td><td>${esc(f.victim)}</td><td>${esc(f.text)}<br><span class="muted">Monitor: ${esc(f.monitor)}</span></td><td><span class="tag sev ${f.severity}">${f.severity}</span></td><td class="num">${pct(f.probability)}</td><td class="muted">${esc(f.source)}</td></tr>`;
    out.innerHTML = h + `</table></div>`;
  } catch (e) { fail(out, e); }
}

// ---------- drug profile ----------
autocomplete($("dq"));
$("drugForm").onsubmit = (e) => { e.preventDefault(); runDrug(); };
async function runDrug() {
  const out = $("drugOut"); busy(out);
  try {
    const d = await api(`/v2/drug/${encodeURIComponent($("dq").value.trim())}`);
    const dd = d.descriptors;
    out.innerHTML = `<div class="card"><div class="cols2">
      <div><h2>${esc(d.name)}</h2><p class="muted">${esc(d.drug_id)} · ${d.known_interactions} documented interactions · ${d.lipinski_violations} Lipinski violation(s)</p>
        <div class="mol">${d.structure_svg}</div>
        <p class="muted">Synonyms: ${d.synonyms.map(esc).join(", ") || "—"}</p></div>
      <div><h3>Molecular descriptors</h3><div class="scroll"><table>
        <tr><td>Molecular weight</td><td class="num">${dd.mol_wt}</td></tr>
        <tr><td>LogP (lipophilicity)</td><td class="num">${dd.logp}</td></tr>
        <tr><td>TPSA</td><td class="num">${dd.tpsa}</td></tr>
        <tr><td>H-bond donors / acceptors</td><td class="num">${dd.h_donors} / ${dd.h_acceptors}</td></tr>
        <tr><td>Rotatable bonds</td><td class="num">${dd.rot_bonds}</td></tr>
        <tr><td>Aromatic rings</td><td class="num">${dd.aromatic_rings}</td></tr>
        <tr><td>Fraction sp³ carbons</td><td class="num">${dd.frac_csp3}</td></tr>
        <tr><td>QED (drug-likeness)</td><td class="num">${dd.qed}</td></tr></table></div>
        <h3>Most common interaction types</h3>${d.top_interaction_types.map((t) => `<div class="doc">${esc(t.text)} <span class="muted">(${t.count}×)</span><br>${tags(t)}</div>`).join("")}</div>
      </div></div>`;
  } catch (e) { fail(out, e); }
}

// ---------- model benchmark ----------
async function loadModel() {
  const out = $("modelOut"); busy(out);
  try {
    const rows = await api("/v2/benchmark");
    if (!rows.length) { out.innerHTML = `<div class="card"><p class="muted">Benchmark still running. Check back after training completes.</p></div>`; return; }
    const splits = [...new Set(rows.map((r) => r.split))];
    let h = `<div class="card"><h2>Model benchmark</h2><p class="muted">Multi-class prediction of the interaction <b>type</b> (86 classes) on DrugBank. <b>Random split</b>: pairs split randomly. <b>Cold-drug split</b>: 20% of drugs held out entirely, so test pairs contain a drug never seen in training — the realistic "new drug" setting.</p>`;
    for (const sp of splits) {
      const rs = rows.filter((r) => r.split === sp).sort((a, b) => b.accuracy - a.accuracy);
      const best = rs[0].accuracy;
      h += `<h3>${sp === "random" ? "Random split" : "Cold-drug (inductive) split"}</h3><div class="scroll"><table>
        <tr><th>Model</th><th class="num">Accuracy</th><th class="num">Macro-F1</th><th class="num">Top-3 acc</th><th class="num">Cohen κ</th><th class="num">Params</th><th class="num">Train (min)</th></tr>
        ${rs.map((r) => `<tr class="${r.accuracy === best ? "best" : ""}"><td>${esc(labelModel(r.model))}</td><td class="num">${pct(r.accuracy)}</td><td class="num">${r.macro_f1.toFixed(3)}</td><td class="num">${pct(r.top3_accuracy)}</td><td class="num">${r.cohen_kappa.toFixed(3)}</td><td class="num">${fmt(r.params)}</td><td class="num">${r.train_minutes}</td></tr>`).join("")}
      </table></div>`;
    }
    const sr = rows.find((r) => r.model === "saferx_net" && r.split === "random" && r.history?.length);
    if (sr) h += `<h3>SafeRx-Net training curve (random split)</h3><div class="chart">${curve(sr.history)}</div>`;
    out.innerHTML = h + `</div>`;
  } catch (e) { fail(out, e); }
}
const labelModel = (m) => ({logistic_regression: "Logistic regression (baseline)", random_forest: "Random forest", deepddi_mlp: "DeepDDI MLP", gin: "GIN (graph NN)", saferx_net: "SafeRx-Net (proposed)"}[m] || m);
const fmt = (n) => n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "k" : n;
function curve(hist) {
  const W = 680, H = 240, p = 36, n = hist.length;
  const x = (i) => p + i * (W - 2 * p) / Math.max(1, n - 1);
  const y = (v) => H - p - v * (H - 2 * p);
  const line = (key, col) => hist.map((d, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(d[key]).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" style="stroke-width:2;font:12px Inter">
    <line x1="${p}" y1="${H - p}" x2="${W - p}" y2="${H - p}" stroke="var(--line)"/><line x1="${p}" y1="${p}" x2="${p}" y2="${H - p}" stroke="var(--line)"/>
    ${[0, .5, 1].map((v) => `<text x="6" y="${y(v) + 4}" fill="var(--muted)">${v}</text>`).join("")}
    <path d="${line("valid_acc", 0)}" fill="none" stroke="var(--green)"/><path d="${line("valid_macro_f1", 0)}" fill="none" stroke="var(--blue)"/>
    <text x="${W - p}" y="${y(hist.at(-1).valid_acc) - 6}" text-anchor="end" fill="var(--green)">validation accuracy</text>
    <text x="${W - p}" y="${y(hist.at(-1).valid_macro_f1) + 14}" text-anchor="end" fill="var(--blue)">macro-F1</text>
    <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="var(--muted)">epoch</text></svg>`;
}

// ---------- taxonomy ----------
let dataset;
async function loadData() {
  const out = $("dataOut"); busy(out);
  try {
    dataset = await api("/v2/dataset");
    const systems = [...new Set(dataset.types.map((t) => t.system))].sort();
    out.innerHTML = `<div class="card"><h2>Interaction taxonomy</h2>
      <div class="kpis"><div class="kpi"><b>${fmt(dataset.n_drugs)}</b>drugs</div><div class="kpi"><b>${fmt(dataset.n_interactions)}</b>interactions</div><div class="kpi"><b>${dataset.n_types}</b>mechanism types</div><div class="kpi"><b>${dataset.model_loaded ? "yes" : "no"}</b>model loaded</div></div>
      <p class="muted">Every interaction type is classified as pharmacokinetic (changes drug levels) or pharmacodynamic (same/opposing effect), with an organ system and a rule-based severity prior.</p>
      <div class="filters"><select id="fKind"><option value="">All kinds</option><option value="PK">Pharmacokinetic</option><option value="PD">Pharmacodynamic</option></select>
      <select id="fSev"><option value="">All severities</option><option>major</option><option>moderate</option><option>minor</option></select>
      <select id="fSys"><option value="">All systems</option>${systems.map((s) => `<option>${esc(s)}</option>`).join("")}</select></div>
      <div class="scroll"><table id="taxTable"></table></div></div>`;
    ["fKind", "fSev", "fSys"].forEach((id) => $(id).onchange = renderTax);
    renderTax();
  } catch (e) { fail(out, e); }
}
function renderTax() {
  const k = $("fKind").value, s = $("fSev").value, sy = $("fSys").value;
  const rows = dataset.types.filter((t) => (!k || t.kind === k) && (!s || t.severity === s) && (!sy || t.system === sy)).sort((a, b) => b.count - a.count);
  const mx = Math.max(...dataset.types.map((t) => t.count));
  $("taxTable").innerHTML = `<tr><th>#</th><th>Mechanism</th><th>Kind</th><th>System</th><th>Severity</th><th class="num">Pairs</th></tr>` +
    rows.map((t) => `<tr><td class="muted">${t.type}</td><td>${esc(t.text.replace(/#Drug1/g, "A").replace(/#Drug2/g, "B"))}</td><td><span class="tag ${t.kind.toLowerCase()}">${t.kind}</span></td><td>${esc(t.system)}</td><td><span class="tag sev ${t.severity}">${t.severity}</span></td><td class="num">${fmt(t.count)}<div class="track" style="height:4px;margin-top:3px"><div class="fill" style="position:static;height:4px;width:${(t.count / mx * 100).toFixed(1)}%"></div></div></td></tr>`).join("");
}

// ---------- clinical rules (v1 curated) ----------
$("clinForm").onsubmit = async (e) => {
  e.preventDefault(); const out = $("clinOut"); busy(out);
  try {
    const drugs = $("cq").value.split(",").map((s) => s.trim()).filter(Boolean);
    const r = await api("/check", {drugs});
    let h = `<div class="risk ${r.risk_level === "safe" ? "none" : r.risk_level}">${r.risk_level.toUpperCase()}</div>`;
    if (r.unknown_drugs.length) h += `<p class="muted">Not in curated set: ${r.unknown_drugs.map(esc).join(", ")}</p>`;
    for (const i of r.interactions) h += `<div class="card dir ${i.severity}"><h3>${esc(i.drug_a)} + ${esc(i.drug_b)} <span class="tag sev ${i.severity}">${i.severity}</span></h3><p><b>Effect:</b> ${esc(i.effect)}</p><p><b>Mechanism:</b> ${esc(i.mechanism)}</p><p><b>Management:</b> ${esc(i.management)}</p>${(i.alternatives || []).map((a) => `<p style="color:var(--green)">Replace ${esc(a.replace)} with ${esc(a.with)}</p>`).join("")}</div>`;
    out.innerHTML = h;
  } catch (e) { fail(out, e); }
};

runPair();
