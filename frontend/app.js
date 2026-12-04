const API = location.port === "5500" ? "http://localhost:8000/api" : "/api";
const selected = [];
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Tabs
document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
  document.querySelectorAll(".tab, .panel").forEach((e) => e.classList.remove("active"));
  t.classList.add("active"); $(t.dataset.tab).classList.add("active");
  if (t.dataset.tab === "network") drawNetwork();
  if (t.dataset.tab === "history") loadHistory();
  if (t.dataset.tab === "about") loadMetrics();
});

// Drug input
fetch(`${API}/drugs`).then((r) => r.json()).then((ds) => {
  $("drugList").innerHTML = ds.map((d) => `<option value="${esc(d.name)}">${esc(d.class)}</option>`).join("");
});
function renderChips() {
  $("chips").innerHTML = selected.map((d, i) => `<span class="chip">${esc(d)}<span data-i="${i}">✕</span></span>`).join("");
  $("chips").querySelectorAll("span[data-i]").forEach((x) => x.onclick = () => { selected.splice(+x.dataset.i, 1); renderChips(); });
}
function addDrug() {
  const v = $("drugInput").value.trim().toLowerCase();
  if (v && !selected.includes(v)) selected.push(v);
  $("drugInput").value = ""; renderChips();
}
$("addDrug").onclick = addDrug;
$("drugInput").onkeydown = (e) => { if (e.key === "Enter") addDrug(); };

// Check
$("checkBtn").onclick = async () => {
  if (selected.length === 0) return alert("Add at least one medicine");
  const num = (id) => ($(id).value === "" ? null : Number($(id).value));
  const body = {
    drugs: selected, patient_name: $("pName").value || null, save: $("pSave").checked,
    patient: { age: num("pAge"), egfr: num("pEgfr"), pregnant: $("pPreg").checked,
      allergies: $("pAllergy").value.split(",").map((s) => s.trim()).filter(Boolean) },
  };
  const r = await fetch(`${API}/check`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  renderResults(await r.json());
};

function renderResults(res) {
  const labels = { high: "⛔ High risk", moderate: "⚠️ Moderate risk", low: "ℹ️ Low risk", safe: "✅ No interactions found" };
  let h = `<div class="risk ${res.risk_level}">${labels[res.risk_level]}</div>`;
  if (res.unknown_drugs?.length) h += `<p class="muted">Not in database: ${res.unknown_drugs.map(esc).join(", ")}</p>`;
  if (res.interactions.length) h += `<h3>Drug–drug interactions (${res.interactions.length})</h3>`;
  for (const i of res.interactions) {
    h += `<div class="item ${i.severity}">
      <h4>${esc(i.drug_a)} + ${esc(i.drug_b)} <span class="badge ${i.severity}">${i.severity}</span></h4>
      <p><b>Effect:</b> ${esc(i.effect)}</p><p><b>Mechanism:</b> ${esc(i.mechanism)}</p>
      <p><b>Management:</b> ${esc(i.management)}</p>
      <p class="muted">Source: ${esc(i.source)}${i.ml_probability != null ? ` · ML score ${(i.ml_probability * 100).toFixed(0)}%` : ""}</p>
      ${(i.alternatives || []).map((a) => `<p class="alt">↻ Replace <b>${esc(a.replace)}</b> with <b>${esc(a.with)}</b></p>`).join("")}
    </div>`;
  }
  if (res.patient_alerts.length) h += `<h3>Patient-specific alerts</h3>`;
  for (const a of res.patient_alerts)
    h += `<div class="item ${a.level}"><h4>${esc(a.type)} <span class="badge ${a.level}">${a.level}</span></h4><p>${esc(a.message)}</p></div>`;
  if (res.record_id) h += `<p class="muted">Saved as record #${res.record_id}</p>`;
  $("results").innerHTML = h;
}

// Network graph
let drawn = false;
async function drawNetwork() {
  if (drawn) return; drawn = true;
  const data = await (await fetch(`${API}/network`)).json();
  const linked = new Set(data.links.flatMap((l) => [l.source, l.target]));
  data.nodes = data.nodes.filter((n) => linked.has(n.id));
  const svg = d3.select("#graph"), W = svg.node().clientWidth, H = 600;
  const color = { major: "#dc2626", moderate: "#ea8a0c", minor: "#9ca3af" };
  const sim = d3.forceSimulation(data.nodes)
    .force("link", d3.forceLink(data.links).id((d) => d.id).distance(70))
    .force("charge", d3.forceManyBody().strength(-160))
    .force("center", d3.forceCenter(W / 2, H / 2))
    .force("collide", d3.forceCollide(22));
  const link = svg.append("g").selectAll("line").data(data.links).join("line")
    .attr("stroke", (d) => color[d.severity]).attr("stroke-width", (d) => (d.severity === "major" ? 2.5 : 1.3));
  const node = svg.append("g").selectAll("g").data(data.nodes).join("g")
    .call(d3.drag().on("start", (e, d) => { if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
      .on("drag", (e, d) => { d.fx = e.x; d.fy = e.y; })
      .on("end", (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = d.fy = null; }));
  node.append("circle").attr("r", 7).attr("fill", "#2563eb");
  node.append("text").text((d) => d.id).attr("x", 9).attr("y", 4).attr("font-size", 11).attr("fill", "currentColor");
  node.append("title").text((d) => `${d.id} (${d.cls})`);
  sim.on("tick", () => {
    data.nodes.forEach((d) => { d.x = Math.max(10, Math.min(W - 60, d.x)); d.y = Math.max(10, Math.min(H - 10, d.y)); });
    link.attr("x1", (d) => d.source.x).attr("y1", (d) => d.source.y).attr("x2", (d) => d.target.x).attr("y2", (d) => d.target.y);
    node.attr("transform", (d) => `translate(${d.x},${d.y})`);
  });
}

async function loadHistory() {
  const rows = await (await fetch(`${API}/history`)).json();
  $("histTable").innerHTML = rows.length ? `<table><tr><th>#</th><th>Patient</th><th>Date</th><th>Drugs</th><th>Risk</th></tr>${rows.map((r) =>
    `<tr><td>${r.id}</td><td>${esc(r.patient_name || "-")}</td><td>${new Date(r.created_at).toLocaleString()}</td><td>${r.drugs.map(esc).join(", ")}</td><td>${esc(r.risk_level)}</td></tr>`).join("")}</table>`
    : `<p class="muted">No saved checks yet. Tick "Save to history" when checking.</p>`;
}

async function loadMetrics() {
  const r = await fetch(`${API}/model/metrics`);
  $("metrics").textContent = r.ok ? JSON.stringify(await r.json(), null, 2) : "Model not trained yet (python -m ml.train)";
}
