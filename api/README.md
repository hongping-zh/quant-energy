# EcoCompute estimator API (`estimate.js`)

A small, **deterministic** "should I quantize?" estimator. Given a model size, a GPU
architecture class and a precision, it returns the expected energy change vs FP16
(`ΔE%`), a 95% range, and an honesty label (`measured` / `interpolated` / `estimated`).

It is the single source of truth behind the demo's **"Any model · estimate"** tab, and
it is intentionally packaged as a reusable tool: import it in the browser, in Node, or
register `estimate()` as a function/tool for an LLM agent. The numbers always come from
this function — never from a model "guessing".

- Core module: [`../estimate.js`](../estimate.js)
- Python reference (1:1 logic, used by validation): [`../build/estimate.py`](../build/estimate.py)
- Calibration data: [`../curves.json`](../curves.json), fit offline by
  [`../build/fit_curves.py`](../build/fit_curves.py) from
  [`../build/measured.csv`](../build/measured.csv) (the `ecocompute-ai` dataset).

## How the estimate is produced

Per `(architecture, precision)` we fit a saturating curve to the **measured** anchors:

```
ΔE%(N) = A − S · g(N / N*),   g(x) = x / (1 + x)
  A  = de-quant penalty floor (>0; large when an INT8 kernel is poor, e.g. Ampere INT8)
  S  = max savings as the model becomes memory-bound (capped: NF4 ≤ 75%, INT8 ≤ 50%)
  N* = crossover scale for that GPU class
```

Small N → `ΔE% ≈ A` (penalty); large N → `ΔE% ≈ A − S` (savings). The sign flip is the
**crossover**. Anything outside the measured size range, or an architecture that has no
data of its own (borrowed shape, e.g. Hopper ← Ampere), is labelled `estimated` with a
wider band and lower confidence. Nothing is fabricated.

Every anchor also carries `n`, its number of independent trials (`n_trials` in
`build/measured.csv`). A `measured` value whose anchors are all `n = 1` — the RTX 4090
deep dive — is capped at `confidence: "medium"` and says so in `notes`, and the site draws
those points hollow so a single trial is never read as a replicated (n = 2, CV < 2%) one.

A *degenerate* fit — one whose anchors show no trend (`S = 0`, `Nstar = null`; currently
Ampere NF4, whose anchors span only 6.6 pts) — is capped at `confidence: "low"` and returns
`recommendation: "depends"`: its ≈−1% is a no-trend observation, not a saving, so no
direction is issued.

## Usage — browser

```html
<script src="estimate.js"></script>
<script>
  const r = estimate(13, "ampere", "NF4");
  // -> { delta_pct:-1, ci:[-6.3,4.3], basis:"interpolated", confidence:"low",
  //      (degenerate Ampere NF4 fit: S=0, Nstar=null -> confidence capped at low)
  //      recommendation:"depends", verdict:"...", weight_gb:6.5, weight_gb_fp16:26, ... }

  // also exposed: EcoEstimator.{estimate,parseQuery,weightGB,savingsFactor,CURVES}
</script>
```

## Usage — Node

```js
const { estimate, parseQuery } = require("./estimate.js");

estimate(7, "blackwell", "NF4");            // 7B on RTX 5090, weight-only NF4
estimate(7, "blackwell", "NF4", { batch: 32, ctx: 8192 });   // modelled batch/context
parseQuery("13B on A100, INT8, batch 32, ctx 8k");
// -> { N:13, arch:"ampere", precision:"INT8", batch:32, ctx:8192 }
```

## API

### `estimate(N, arch, precision, opts?) -> result`

| arg | type | notes |
|-----|------|-------|
| `N` | number | model size in **billions** of parameters |
| `arch` | string | `turing` · `ada` · `blackwell` · `ampere` · `hopper` |
| `precision` | string | `NF4` · `INT8` (per-arch availability; see `CURVES`) |
| `opts.batch` | number | default `1`. >1 ⇒ **modelled** adjustment (see below) |
| `opts.ctx` | number | context length in tokens, default `2048` (= measurement baseline) |

`result` fields:

| field | meaning |
|-------|---------|
| `delta_pct` | point estimate of ΔE% vs FP16 (negative = saves energy) |
| `ci` | `[lo, hi]` 95% range |
| `basis` | `measured` · `interpolated` · `estimated` |
| `confidence` | `high` · `medium` · `low` |
| `window_class` | always `legacy-generation-window` — the curves are fitted to legacy generation-window anchors; **not comparable** to decode-only measurements (`measurement.window_class: "decode-only"`, Protocol v1.2) |
| `recommendation` | `quantize` · `do_not_quantize` · `depends` |
| `verdict` | one-line human-readable summary |
| `crossover_b` | crossover size (B) for the arch, or `null` if not pinned down |
| `anchors` | the measured points the curve was fit to |
| `arch_used` | actual arch curve used (differs from `arch` when borrowed) |
| `modelled` | `true` when batch/ctx deviate from the baseline |
| `weight_gb` / `weight_gb_fp16` | approx weight-only memory footprint |
| `notes` | caveats (extrapolation, borrowed shape, modelled batch/ctx) |

### Batch / context (modelled, **not** measured)

`batch=1, ctx≤2048` reproduces the published fitted curve exactly. Those curves and FP16
baselines come from **legacy generation-window anchors** (per-iteration prompt prefill inside the
sampler window; nominal ~20-token prompts in v1.1.0). Current `main`, the `schema-1.4-r13`
container/quickstart assets and the pinned Colab notebook measure decode-only (2048-token prompt
prefilled once per arm outside the sampler), a separate comparability class until the curves are
refreshed. Every estimate therefore carries `window_class: "legacy-generation-window"` (and the
REST/MCP text and `SCOPE_NOTE` say it is not comparable to decode-only runs). When `batch`/`ctx` grow, a transparent, conservative model shrinks **savings toward
zero** (more batched / longer-context work is more compute-bound, so weight-only quant helps less) —
it never invents a new penalty.
Such results are flagged `modelled`, with lower confidence and a wider band.

```
factor = 1/(1 + (batch-1)/8) · 1/(1 + max(0, log2(ctx/2048))·0.12)   // in (0,1]
if delta < 0: delta *= factor                                        // shrink savings only
```

### `parseQuery(text) -> {N?, arch?, precision?, batch?, ctx?}`

Rules-based (no LLM) parser that powers the demo's plain-English box. Recognises sizes
(`13B`, `13 billion`), cards/arch (`A100`/`A800`→ampere, `5090`→blackwell, `T4`→turing,
`4090`→ada, `H100`→hopper), precision (`int8`/`8-bit`, `nf4`/`4-bit`), `batch N` and
`ctx N` (`8k` → 8192). Use it to map free text onto `estimate()` args.

### `weightGB(N, precision)` / `savingsFactor(batch, ctx)`

Helpers exposed for reuse (memory footprint and the batch/ctx factor above).

## REST endpoint (Cloudflare Worker) — live

**Status: deployed and serving; optional.** The website never calls it — `index.html` computes
every number locally with `estimate.js` + `curves.json`, so the tool works with no network
beyond the page itself. The Worker exists for programmatic callers (agents, CI checks).

**Live base URL:** `https://ecocompute-estimator.zhanghongping1982.workers.dev`

> **Reachability.** `*.workers.dev` is blocked at the TLS layer on some networks — most
> notably mainland China, where a request fails with `SSL_ERROR_SYSCALL` during the
> handshake even though DNS resolves to a Cloudflare IP. That is a transit block, not an
> outage: verify from another network (or a Cloudflare-proxied custom domain) before
> concluding the API is down. From a blocked network, call `estimate.js` directly — same
> engine, same numbers, no network.

Try it:

```bash
curl "https://ecocompute-estimator.zhanghongping1982.workers.dev/v1/estimate?params_b=7&arch=blackwell&precision=nf4"
curl "https://ecocompute-estimator.zhanghongping1982.workers.dev/v1/architectures"
curl "https://ecocompute-estimator.zhanghongping1982.workers.dev/openapi.json"
```

A working Worker that wraps `estimate()` and `optimize()` lives in this folder:
[`worker.js`](worker.js) + [`wrangler.toml`](wrangler.toml). It is dependency-free and
bundles to ~36 KiB. CORS is open (`access-control-allow-origin: *`) so browsers and other
agents can call it directly.

Endpoints:

```
GET  /v1/estimate?params_b=13&arch=ampere&precision=nf4&batch=32&ctx=8192
GET  /v1/estimate?q=13B%20on%20A100%20int8%20batch%2032   # plain-English query
POST /v1/estimate   {"params_b":13,"arch":"ampere","precision":"NF4","batch":32}
POST /v1/estimate   {"q":"13B on A100 int8 batch 32"}
GET  /v1/architectures        # supported archs, precisions, measured ranges
GET  /v1/optimize?params_b=7&arch=ada&objective=min_energy&max_latency_ms=50&max_vram_gb=16
POST /v1/optimize   {"params_b":7,"arch":"ada","objective":"min_energy","max_vram_gb":16}
GET  /openapi.json            # so other agents can auto-discover the tool
```

Example response:

```json
{
  "input": { "params_b": 13, "arch": "ampere", "precision": "INT8", "batch": 32, "ctx": 8192 },
  "delta_pct": 108.8, "ci": [19.7, 197.9], "basis": "interpolated",
  "confidence": "low", "window_class": "legacy-generation-window",
  "recommendation": "do_not_quantize", "modelled": true,
  "weight_gb": 13, "weight_gb_fp16": 26, "notes": ["Batch/context effect is modelled ..."]
}
```

### Funnel beacon: `POST /v1/track`

The site's `track()` helper (index.html, zh, container, replications) `sendBeacon()`s first-party
funnel events here — no cookies, no PII, scalar props only (`sanitizeProps` strips everything
else). Two accepted shapes, same 8 KiB body cap:

```json
{ "event": "click_github", "props": { "where": "nav" }, "path": "/" }
{ "events": [ { "event": "open_estimator", "path": "/" }, { "event": "click_github", "props": { "where": "nav" }, "path": "/" } ] }
```

The single form is the legacy shape (still used for key events, flushed immediately); the
`events` batch (1–32 rows) is sent once per page on `pagehide` so a visit costs at most a
couple of Worker requests. Rows with an invalid event name are dropped silently inside a
batch (a bad single event still gets `400`).

The client already thins traffic before it reaches the Worker: events are de-duplicated per
session, high-frequency ones (`pageview_demo`, `explore`, `estimate`, `optimize`, …) are
sampled at `HIGH_SAMPLE = 0.25` (and carry `"s":0.25` in props; set the constant to `0` to
send all), and only key funnel steps are always sent: `open_estimator`, `click_colab`,
`click_github`, and the install-command copies `copy_run_cmd` / `copy_run_cmd_oneliner`
(the `copy_install` step of the funnel). Funnel stages recorded: `cta_hero_click` (first
screen), `open_estimator` (estimator view opened), `estimate` (estimator use), `click_github`
(nav / star CTA, prop `where`), `click_colab`, `copy_install`, `container_page_view`
(arrival), `zh_page_view`, `upload_energy_json` / `overlay_link_open` (JSON overlay),
`deep_validate` and `replication_submit`.

The `/mcp` endpoint feeds the same dataset from the server side (no client cooperation
needed): `mcp_initialize` (props: `client`) and `mcp_tool_call` (props: `tool`, `ok`,
plus whitelisted scalars `params_b`/`arch`/`precision`/`batch`/`ctx` when present —
free-text arguments like `q`/`query` are deliberately never stored). Registry-driven
distribution is thereby measured in the same funnel as the site.

**Never-429 and the kill switch.** `/v1/track` is routed before the per-IP estimator throttle.
It checks the same limiter itself and, when over the limit, answers `202` with
`x-funnel: throttled` and writes nothing (a beacon cannot retry, and an error in the console
is worse than a lost sample). Setting the `TRACK_OFF` variable (see `wrangler.toml [vars]`)
to `"1"` in the Cloudflare dashboard drops every event with `x-funnel: off`, also `202` —
no deploy, no code change, effective for new requests immediately.

**Free-tier budget.** Both free allowances are 100,000/day: Worker requests and Analytics
Engine data points. With session de-dupe + 25 % sampling a full visit costs roughly 1–3
Worker requests and 2–6 data points. Budget targets and playbook:

| Daily peak (Workers requests / AE points) | Action |
|---|---|
| ≤ 30k / ≤ 45k (≤ 30 % / 45 % of free) | normal — no action |
| > 60k / > 60k (> 60 %) | lower `HIGH_SAMPLE` to `0.1` (site deploy), watch for a day |
| > 90k or AE throttling errors in `x-funnel` | set `TRACK_OFF = "1"` in the dashboard; estimator/API stay up (they are separate from funnel writes) |

The `x-funnel` response header (`ok`, `ok:<n>`, `unbound`, `off`, `throttled`, `error:…`)
is the first thing to check when the dashboard is quiet.

Storage is optional: bind a Workers Analytics Engine dataset as `FUNNEL` and each event
becomes one data point (index1 = event, blob1 = path, blob2 = props JSON, timestamp
implicit):

```toml
[[analytics_engine_datasets]]
binding = "FUNNEL"
dataset = "ecocompute_funnel"
```

Analytics Engine is the right storage for this shape: the Workers Free plan includes
100,000 data points/day (KV's free tier allows only 1,000 writes/day — the KV-backed
funnel reached 50% of that cap on 2026-12-10 and was retired before a traffic spike
could exhaust it), writes are fire-and-forget, and the dataset is created automatically
on first write. Query it offline through the SQL REST API (account id + API token,
see developers.cloudflare.com/analytics/analytics-engine/sql-api/):

```sql
SELECT index1 AS event, SUM(_sample_interval) AS n
FROM ecocompute_funnel
WHERE _timestamp > NOW() - INTERVAL '7' DAY
GROUP BY event ORDER BY n DESC
```

Key funnel events (`open_estimator`, `click_colab`, `click_github`, `copy_run_cmd`, …) are
never sampled, so their count is the real number. Noisy events carry `"s":0.25` in `blob2`
(prop `s`) — multiply their count by 4 for a rough total.

**Public summary (aggregates only).** `.github/workflows/funnel-stats.yml` runs daily (and on
`workflow_dispatch`): `build/funnel_stats.py` queries the four key events for the trailing 7 and 30
days through the same SQL API and commits `funnel-stats.json` at the repository root, served at
<https://quantenergy.tech/funnel-stats.json>. It publishes counts for `open_estimator`,
`click_colab`, `click_github` and `copy_run_cmd` only — no IP address, no user agent, no
per-visitor rows — and makes no commit when a count did not change. It reads the repository
secrets `CF_ACCOUNT_ID` and `CF_ANALYTICS_TOKEN` (a read-only *Account Analytics Read* API
token); while they are unset the job skips without failing and the committed file stays a
placeholder with `"updated_at": null`.

Retention is 90 days (the old KV namespace kept 364-day TTL; its dated keys simply
expire in place — list them with
`npx wrangler kv key list --namespace-id 39df24ac9f2b4ffeb1a2c051db2bccea`
until they are gone, and delete the namespace whenever convenient).

Without the binding the endpoint still returns `202` (best-effort, never blocks the beacon).
`api/test_worker.mjs` covers both paths. See also `api/headers-worker.js` — the deployment
recipe for the four missing security headers (GitHub Pages cannot set response headers).
**Status check (2026-12-16): not deployed.** Live responses from `https://quantenergy.tech/` still
come straight from GitHub Pages (`server: GitHub.com`) with no `Content-Security-Policy`,
`Strict-Transport-Security`, `X-Content-Type-Options`, `X-Frame-Options` or `Permissions-Policy`
header; only each page's `<meta>` CSP is active. A `<meta>` CSP cannot carry `frame-ancestors`
or HSTS, so those protections exist only once the domain is moved to a Cloudflare zone and this
Worker is routed, as described in `api/headers-worker.js`.

### Caching and throttling

The estimator is deterministic — the same query returns the same answer until the curves
are refit and the Worker redeployed — so successful `GET`s carry
`cache-control: public, max-age=300, s-maxage=3600` and are served from Cloudflare's edge.
`POST`s, errors and 429s are `no-store`; a refit therefore reaches callers within an hour
at worst. Responses also carry `x-content-type-options: nosniff` and
`referrer-policy: no-referrer`.

`wrangler.toml` declares a `[[ratelimits]]` binding (`API_RATE_LIMIT`, 120 requests per
minute per IP per Cloudflare location) and the Worker answers `429` with `retry-after: 60`
above it. `POST /v1/track` is exempt and drops instead of `429` (see the funnel section).
Two deliberate properties: the Worker **no-ops if the binding is missing** (an
older wrangler can deploy after deleting the block) and it **fails open** if the limiter
itself errors — throttling a free estimator is worth less than serving it. `POST` bodies
above 8 KiB are refused with `413` before being parsed.

Deploy:

```bash
cd api
npx wrangler login            # one-time (or set CLOUDFLARE_API_TOKEN)
npx wrangler deploy           # -> https://ecocompute-estimator.zhanghongping1982.workers.dev
npx wrangler deploy --dry-run --outdir /tmp/build   # build-only sanity check
```

Local smoke test of the handler (no Cloudflare account needed):

```bash
node api/test_worker.mjs
```

## Config optimizer (`optimize.js`) — from static query to constrained optimization

`estimate()` answers *"what happens if I pick this config?"*. `optimize()` answers the
inverse: *"given my constraints, what config should I pick?"* — turning a point estimate
into a **constrained optimization**.

You give a GPU architecture, a model size, optional **budgets** (latency / VRAM /
throughput) and an **objective** (`min_energy` · `min_latency` · `max_throughput` ·
`min_vram`); it exhaustively searches the `precision × batch × context` grid, filters by
the budgets, and returns the objective-optimal config, ranked alternatives, and the
energy↔latency **Pareto frontier**. The grid is small, so the search is exact (global
optimum), not heuristic.

```js
const { optimize } = require("./optimize.js");
optimize({ arch: "ada", params_b: 7, objective: "min_energy",
           max_latency_ms: 50, max_vram_gb: 16 });
// -> { recommended: { precision:"NF4", batch:32, context:512, energy_j_per_1k_tokens,
//        latency_ms_per_token, throughput_tok_s, vram_gb, basis:{...}, confidence },
//      alternatives:[...], pareto_energy_latency:[...], feasible_count, notes:[...] }
```

**Honesty — every number carries its own `basis`:**

| field | basis | source |
|-------|-------|--------|
| energy (`energy_j_per_1k_tokens`, `energy_rel_fp16`) | **measured-anchored** | fitted ΔE% × measured FP16 baseline (`curves.json:fp16_energy`) |
| VRAM (`vram_gb`) | **computed** | weight bytes + KV-cache (standard formula) |
| latency / throughput | **modelled (roofline)** | datasheet mem-bandwidth & compute (`curves.json:hardware`) — *not measured* |

The roofline latency assumes memory-bound decode and ignores dequantization compute
overhead, so quantized-format latency is a best case; energy is the measured signal. All
of this is spelled out in the response `notes`. Reference implementation:
[`../build/optimize.py`](../build/optimize.py); parity + invariants:
`python3 build/test_optimize.py`.

## MCP server (for IDE / copilot agents)

To let other agents (Claude Desktop, Cursor, internal copilots) call the tools natively,
see [`../mcp`](../mcp) — a stdio MCP server exposing `should_i_quantize`,
`list_architectures` and `recommend_config` (the optimizer), reusing the same
`estimate.js` / `optimize.js`. No hosting required.

## Validation

`python3 build/validate.py` checks the fit against the measured data: leave-one-out MAE,
95% band coverage, the S-cap bound, and sign sanity. Current (28 anchors, after folding in the
July 2026 RTX 4090 run): overall LOO MAE ≈ 18.1 pts, band coverage 24/28 (86%).

The Ada class is now the noisy one by construction — it pools two cards (RTX 4090D, n ≤ 2, and
RTX 4090, 10 iterations) whose ΔE% differ by ~20 pts at the same model size, and Ada INT8 is
non-monotone in N (+242% at 0.5B, +181% at 1.5B, +50% at 7B), which a saturating curve cannot
follow: `ada NF4` LOO MAE ≈ 16 pts, `ada INT8` ≈ 43 pts. That scatter is real and it is reported
rather than smoothed away — it lands in `resid_std`, so the 95% bands widen accordingly. The
quiet classes are unchanged (`blackwell` 4.8, `turing` 5.3).

After any refit, mirror the calibration into the browser copy and re-check parity:

```bash
python3 build/fit_curves.py        # measured.csv -> curves.json
python3 build/sync_estimate_js.py  # curves.json  -> inline CURVES in estimate.js
python3 build/test_optimize.py     # fails on any Python/JS drift
python3 build/validate.py
```
