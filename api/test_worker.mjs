import worker from "./worker.js";

async function hit(method, url, body, env) {
  const init = { method };
  if (body !== undefined) {
    init.body = typeof body === "string" ? body : JSON.stringify(body);
    init.headers = { "content-type": "application/json" };
  }
  const res = await worker.fetch(new Request("https://x" + url, init), env);
  const txt = await res.text();
  let j; try { j = JSON.parse(txt); } catch { j = txt; }
  return { status: res.status, j, cache: res.headers.get("cache-control"), headers: res.headers };
}

const a = await hit("GET", "/v1/estimate?params_b=7&arch=blackwell&precision=nf4");
console.log("GET 7B blackwell:", a.status, a.j.delta_pct, a.j.basis, a.j.confidence, a.j.window_class);

const b = await hit("GET", "/v1/estimate?q=" + encodeURIComponent("13B on A100 int8 batch 32 ctx 8k"));
console.log("GET q=:", b.status, b.j.input, b.j.delta_pct, b.j.modelled);

const c = await hit("POST", "/v1/estimate", { params_b: 3, arch: "ada", precision: "NF4" });
console.log("POST 3B ada:", c.status, c.j.delta_pct, c.j.basis);

const d = await hit("GET", "/v1/estimate?arch=ampere");
console.log("missing params_b:", d.status, d.j.error);

const e = await hit("GET", "/v1/architectures");
console.log("architectures:", e.status, Object.keys(e.j).join(","));

const f = await hit("GET", "/openapi.json");
console.log("openapi:", f.status, f.j.info && f.j.info.title);

const g = await hit("GET", "/nope");
console.log("404:", g.status);

const o1 = await hit("GET", "/v1/optimize?params_b=7&arch=ada&objective=min_energy&max_latency_ms=50&max_vram_gb=16");
console.log("optimize ada 7B:", o1.status, o1.j.recommended && o1.j.recommended.summary, "| feas:", o1.j.feasible_count);

const o2 = await hit("POST", "/v1/optimize", { params_b: 7, arch: "blackwell", objective: "max_throughput", max_vram_gb: 32 });
console.log("optimize blackwell 7B max_tput:", o2.status, o2.j.recommended && o2.j.recommended.summary, "| pareto:", o2.j.pareto_energy_latency && o2.j.pareto_energy_latency.length);

const o3 = await hit("GET", "/v1/optimize?arch=ada");
console.log("optimize missing params_b:", o3.status, o3.j.error);

const o4 = await hit("GET", "/v1/optimize?params_b=7&arch=ada&max_vram_gb=4");
console.log("optimize infeasible:", o4.status, "recommended=", o4.j.recommended, "| closest:", o4.j.closest_infeasible && o4.j.closest_infeasible.summary);

// Caching: successful GETs are edge-cacheable, everything else is not.
console.log("\ncache GET estimate:", a.cache);
console.log("cache POST estimate:", c.cache);
console.log("cache 400:", d.cache, "| nosniff:", a.headers.get("x-content-type-options"));

// Oversized body is refused before it is parsed.
const big = await hit("POST", "/v1/estimate", '{"q":"' + "x".repeat(9000) + '"}');
console.log("oversized body:", big.status, big.j.error);
const arr = await hit("POST", "/v1/estimate", "[1,2,3]");
console.log("array body:", arr.status, arr.j.error);


// Funnel beacon: accepted without a binding (202), written as an Analytics
// Engine data point with one, bad names rejected.
const pts = [];
const ae = { writeDataPoint: (p) => { pts.push(p); } };
const ok = await hit("POST", "/v1/track", JSON.stringify({ event: "cta_hero_click", props: { view: "estimate" }, path: "/" }), { FUNNEL: ae });
console.log("track ok:", ok.status, ok.j.ok, "| x-funnel:", ok.headers.get("x-funnel"),
  "| index:", pts[0] && pts[0].indexes[0], "| blob1:", pts[0] && pts[0].blobs[0],
  "| blob2-props:", pts[0] && JSON.parse(pts[0].blobs[1]).view);
const nokv = await hit("POST", "/v1/track", JSON.stringify({ event: "estimate", props: { params_b: 7 } }));
console.log("track no-binding:", nokv.status, nokv.j.ok, "| x-funnel:", nokv.headers.get("x-funnel"));
const bad = await hit("POST", "/v1/track", JSON.stringify({ event: "bad name!" }));
console.log("track bad name:", bad.status, bad.j.error);
const get = await hit("GET", "/v1/track");
console.log("track GET:", get.status, get.j.error);

// Funnel hardening: batched pagehide beacons, kill switch, and the promise
// that /v1/track never answers 429 (beacons have no retry).
const tFail = [];
const tpts = [];
const tae = { writeDataPoint: (p) => { tpts.push(p); } };
const batch = await hit("POST", "/v1/track", JSON.stringify({ events: [
  { event: "open_estimator", path: "/" },
  { event: "copy_install", path: "/", props: { which: "docker" } },
  { event: "click_github", path: "/" },
] }), { FUNNEL: tae });
if (batch.status !== 202 || tpts.length !== 3 || batch.headers.get("x-funnel") !== "ok:3")
  tFail.push(`batch: status=${batch.status} pts=${tpts.length} x-funnel=${batch.headers.get("x-funnel")}`);
if (tpts[1] && (tpts[1].indexes[0] !== "copy_install" || JSON.parse(tpts[1].blobs[1]).which !== "docker"))
  tFail.push("batch: row order or props");
// invalid rows inside a batch are dropped silently, valid rows still written
tpts.length = 0;
const mixed = await hit("POST", "/v1/track", JSON.stringify({ events: [{ event: "ok_event", path: "/" }, { event: "bad name!" }, "junk", null] }), { FUNNEL: tae });
if (mixed.status !== 202 || tpts.length !== 1 || mixed.headers.get("x-funnel") !== "ok:1")
  tFail.push(`mixed batch: status=${mixed.status} pts=${tpts.length} x-funnel=${mixed.headers.get("x-funnel")}`);
// batch bounds: empty and >32 refused
const tooMany = await hit("POST", "/v1/track", JSON.stringify({ events: Array.from({ length: 33 }, () => ({ event: "x" })) }), { FUNNEL: tae });
if (tooMany.status !== 400) tFail.push(`batch >32: status=${tooMany.status}`);
const emptyBatch = await hit("POST", "/v1/track", JSON.stringify({ events: [] }), { FUNNEL: tae });
if (emptyBatch.status !== 400) tFail.push(`empty batch: status=${emptyBatch.status}`);
// kill switch: 202, nothing written, body not even needed
tpts.length = 0;
const off = await hit("POST", "/v1/track", JSON.stringify({ event: "estimate" }), { FUNNEL: tae, TRACK_OFF: "1" });
if (off.status !== 202 || tpts.length !== 0 || off.headers.get("x-funnel") !== "off")
  tFail.push(`TRACK_OFF: status=${off.status} pts=${tpts.length} x-funnel=${off.headers.get("x-funnel")}`);
// over the per-IP limit: track drops with 202 instead of 429 ...
tpts.length = 0;
const refusing = { API_RATE_LIMIT: { limit: async () => ({ success: false }) } };
const tlimited = await hit("POST", "/v1/track", JSON.stringify({ event: "estimate" }), { FUNNEL: tae, ...refusing });
if (tlimited.status !== 202 || tpts.length !== 0 || tlimited.headers.get("x-funnel") !== "throttled")
  tFail.push(`track throttled: status=${tlimited.status} pts=${tpts.length} x-funnel=${tlimited.headers.get("x-funnel")}`);
// ... while the estimator endpoints on the same env still answer 429
const stillLimited = await hit("GET", "/v1/estimate?params_b=7&arch=ada", undefined, refusing);
if (stillLimited.status !== 429) tFail.push(`estimate 429 regression: status=${stillLimited.status}`);
if (tFail.length) { console.error("FAIL track: " + tFail.join("; ")); process.exit(1); }
console.log("funnel hardening: batch/mixed/bounds/TRACK_OFF/never-429 ok");

// Rate limiting is optional: absent binding behaves as before, a refusing one 429s.
const noEnv = await hit("GET", "/v1/architectures", undefined, {});
console.log("no limiter bound:", noEnv.status);
const limitedEnv = { API_RATE_LIMIT: { limit: async () => ({ success: false }) } };
const rl = await hit("GET", "/v1/estimate?params_b=7&arch=ada", undefined, limitedEnv);
console.log("limiter refuses:", rl.status, rl.headers.get("retry-after"));
const brokenEnv = { API_RATE_LIMIT: { limit: async () => { throw new Error("down"); } } };
const rb = await hit("GET", "/v1/estimate?params_b=7&arch=ada", undefined, brokenEnv);
console.log("limiter throws -> fail open:", rb.status);

// ---- MCP endpoint: JSON-RPC 2.0, stateless streamable HTTP ----
const m1 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "t", version: "0" } } });
console.log("mcp initialize:", m1.status, m1.j.result.serverInfo.name, m1.j.result.protocolVersion, m1.j.result.instructions ? "instructions-ok" : "NO-instructions");

const m2 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 2, method: "tools/list" });
const toolNames = m2.j.result.tools.map((t) => t.name).join(",");
console.log("mcp tools/list:", m2.status, toolNames, "| schemas:", m2.j.result.tools.every((t) => t.inputSchema && t.description) ? "ok" : "BROKEN");

const m3 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "estimate_quantization_energy", arguments: { params_b: 7, arch: "ada", precision: "NF4" } } });
const t3 = m3.j.result.content[0].text;
console.log("mcp estimate 7B ada:", m3.status, m3.j.result.content[0].type, "| -28.5 in text:", t3.includes("-28"), "| basis:", t3.includes("basis: measured"), "| scope:", t3.includes("package power"), "| window class text:", t3.includes("window class: legacy-generation-window"), "| structured:", m3.j.result.structuredContent && m3.j.result.structuredContent.delta_pct, m3.j.result.structuredContent && m3.j.result.structuredContent.window_class);

const m3b = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 33, method: "tools/call", params: { name: "estimate_quantization_energy", arguments: { q: "13B on A100 int8 batch 32" } } });
console.log("mcp estimate via q:", m3b.status, m3b.j.result.structuredContent && m3b.j.result.structuredContent.delta_pct, m3b.j.result.structuredContent && m3b.j.result.structuredContent.basis);

const m3c = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 34, method: "tools/call", params: { name: "estimate_quantization_energy", arguments: { arch: "ada" } } });
console.log("mcp estimate missing params_b:", m3c.status, m3c.j.result.isError === true ? "isError-ok" : "NO-error");

const m4 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "get_quantization_crossover", arguments: {} } });
const t4 = m4.j.result.content[0].text;
console.log("mcp crossover:", m4.status, "| ada 3.7 pooled:", t4.includes("3.7"), "| per-card 2.7:", t4.includes("2.7"), "| 4090D:", t4.includes("4090D"), "| ampere unresolved:", t4.toLowerCase().includes("unresolved"), "| INT8 none:", t4.toLowerCase().includes("none"), "| stack note:", t4.includes("software-stack") || t4.includes("card + software"));

const m5 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "list_data_coverage", arguments: {} } });
const t5 = m5.j.result.content[0].text;
console.log("mcp coverage:", m5.status, "| measured:", t5.includes("measured (direct NVML)"), "| estimated:", t5.includes("borrowed"), "| gaps:", t5.includes("gaps"), "| hopper:", t5.includes("Hopper"));

const m6 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "search_measurements", arguments: { query: "TinyLlama" } } });
console.log("mcp search TinyLlama:", m6.status, m6.j.result.structuredContent.matches.length, "matches | first:", m6.j.result.structuredContent.matches[0] && m6.j.result.structuredContent.matches[0].dE_pct_vs_fp16, "| class:", m6.j.result.structuredContent.matches[0] && m6.j.result.structuredContent.matches[0].window_class);

const m6b = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 61, method: "tools/call", params: { name: "search_measurements", arguments: { query: "A800" } } });
console.log("mcp search A800:", m6b.status, m6b.j.result.structuredContent.matches.length, "matches");

const m7 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 7, method: "ping" });
console.log("mcp ping:", m7.status, JSON.stringify(m7.j.result));

const m8 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 8, method: "no/such/method" });
console.log("mcp bad method:", m8.status, m8.j.error.code);

const m9 = await hit("POST", "/mcp", { jsonrpc: "2.0", method: "notifications/initialized" });
console.log("mcp notification -> 202 no body:", m9.status, m9.j === "" || m9.j === null ? "empty-ok" : m9.j);

const m10 = await hit("GET", "/mcp");
console.log("mcp GET -> 405:", m10.status);

const m11 = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "no_such_tool", arguments: {} } });
console.log("mcp unknown tool:", m11.status, m11.j.error.code, m11.j.error.message.includes("tools/list") ? "hint-ok" : "no-hint");

const m12 = await hit("POST", "/mcp", [{ jsonrpc: "2.0", id: 12, method: "ping" }, { jsonrpc: "2.0", method: "notifications/initialized" }]);
console.log("mcp batch (ping + notification):", m12.status, Array.isArray(m12.j) && m12.j.length === 1 ? "one-response-ok" : m12.j);

// MCP funnel: initialize + tools/call are recorded server-side (same
// data-point shape as /v1/track); ping/notifications are not; free-text args
// never land in the stored props.
const mpts = [];
const menv = { FUNNEL: { writeDataPoint: (p) => { mpts.push(p); } } };
await hit("POST", "/mcp", { jsonrpc: "2.0", id: 41, method: "initialize", params: { protocolVersion: "2025-06-18", clientInfo: { name: "test-client", version: "0" } } }, menv);
await hit("POST", "/mcp", { jsonrpc: "2.0", id: 42, method: "tools/call", params: { name: "estimate_quantization_energy", arguments: { params_b: 7, arch: "ada", precision: "NF4" } } }, menv);
await hit("POST", "/mcp", { jsonrpc: "2.0", id: 43, method: "ping" }, menv);
await hit("POST", "/mcp", { jsonrpc: "2.0", id: 44, method: "tools/call", params: { name: "estimate_quantization_energy", arguments: { q: "13B on A100 int8 batch 32" } } }, menv);
const mprops = mpts.map((p) => JSON.parse(p.blobs[1]));
console.log("mcp funnel points:", mpts.length === 3 ? "3-ok" : "WRONG-" + mpts.length,
  "| init:", mpts[0] && mpts[0].indexes[0], mprops[0] && mprops[0].client,
  "| tool:", mprops[1] && mprops[1].tool, "ok=" + (mprops[1] && mprops[1].ok), "params_b=" + (mprops[1] && mprops[1].params_b), "blob1=" + (mpts[1] && mpts[1].blobs[0]),
  "| free-text leak:", mpts[2] && JSON.stringify(mprops[2]).includes('"q"') || mprops[2] && mprops[2].params_b ? "LEAK" : "clean-ok");
const mnoenv = await hit("POST", "/mcp", { jsonrpc: "2.0", id: 45, method: "tools/call", params: { name: "get_quantization_crossover", arguments: {} } });
console.log("mcp funnel no-binding:", mnoenv.status, mnoenv.j.result.content ? "noop-ok" : "BROKEN");

// Every estimator surface must name the curve's measurement-window class so an
// external agent cannot mix legacy generation-window estimates with decode-only
// reports. Fail the smoke test if any surface drops it.
const classFailures = [];
const LEGACY = "legacy-generation-window";
for (const [name, obj] of [["GET /v1/estimate", a.j], ["GET q=", b.j], ["POST /v1/estimate", c.j]]) {
  if (obj.window_class !== LEGACY) classFailures.push(`${name} window_class=${JSON.stringify(obj.window_class)}`);
}
if (m3.j.result.structuredContent.window_class !== LEGACY) classFailures.push("MCP estimate structuredContent.window_class");
if (!t3.includes("not comparable to decode-only")) classFailures.push("MCP estimate text lacks decode-only caveat");
if (m4.j.result.structuredContent.window_class !== LEGACY) classFailures.push("MCP crossover structuredContent.window_class");
if (m5.j.result.structuredContent.window_class !== LEGACY) classFailures.push("MCP coverage structuredContent.window_class");
if (!m6.j.result.structuredContent.matches.every((r) => r.window_class === LEGACY)) classFailures.push("MCP search match window_class");
if (o1.j.window_class !== LEGACY || o1.j.recommended.energy_window_class !== LEGACY) classFailures.push("optimize window_class");
if (classFailures.length) { console.error("FAIL: " + classFailures.join("; ")); process.exit(1); }

console.log("\nOK");
