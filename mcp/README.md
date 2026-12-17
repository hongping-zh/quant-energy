# EcoCompute MCP server

Exposes the deterministic **"should I quantize?"** estimator as [MCP](https://modelcontextprotocol.io)
tools, so any MCP client — Claude Desktop, Cursor, Windsurf, an internal copilot — can call it.
The numbers come from [`../estimate.js`](../estimate.js) (curves calibrated to real measured GPU
data); the model never guesses energy figures.

## Tools

| tool | what it does |
|------|--------------|
| `should_i_quantize` | ΔE% vs FP16 for `(params_b, arch, precision[, batch, ctx])`, with 95% range, `measured/interpolated/estimated` label, confidence, recommendation. Also accepts a plain-English `query`. |
| `list_architectures` | supported GPU classes, precisions, measured size ranges and crossover points |
| `recommend_config` | the optimizer: search (precision × batch × context) under latency/VRAM/throughput constraints, return the objective-optimal config, alternatives and the energy↔latency Pareto front. Energy is measured-anchored; latency/throughput are a roofline model, VRAM a standard calculation |

## Install & run

```bash
cd mcp
npm install
node server.js      # stdio transport; "running on stdio" prints to stderr
npm run smoke       # optional: drive it with a real MCP client and print results
```

## Register in a client

**Claude Desktop** — add to `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`):

```json
{
  "mcpServers": {
    "ecocompute": {
      "command": "node",
      "args": ["/absolute/path/to/quant-energy/mcp/server.js"]
    }
  }
}
```

**Cursor** — `~/.cursor/mcp.json` (or *Settings → MCP → Add*), same shape:

```json
{
  "mcpServers": {
    "ecocompute": { "command": "node", "args": ["/absolute/path/to/quant-energy/mcp/server.js"] }
  }
}
```

Restart the client; the three tools appear automatically. Then ask, e.g.
*"Should I quantize a 13B model on an A100 with INT8 at batch 32?"* and the assistant
will call `should_i_quantize` and answer from the returned numbers.

## Example output

```
should_i_quantize { params_b: 7, arch: "blackwell", precision: "NF4" }
-> 7B on Blackwell (RTX 5090), NF4: ΔE% -11.4% (95% range -16.2..-6.7) — measured/high.
   Recommendation: depends (anchors' software stack not recorded; no quantize/stay-FP16 call).
   { delta_pct, ci, basis, confidence, window_class, recommendation, verdict, weight_gb, notes, ... }
```

Each result is also returned as `structuredContent` for programmatic consumers.

## This is a model, not a measurement

The estimate is a curve calibrated to NVML-measured anchors — it is not itself a
measurement. **Do not cite its output as a measured result.** The tool exists to
make a *decision* (quantize or not), not to produce quotable energy numbers; for
those, run the container and cite the dataset (see `../container`). Every answer
carries its basis (`measured` / `interpolated` / `estimated`) — treat anything
below `measured` accordingly — and its measurement-window class: every result
declares `window_class: "legacy-generation-window"` because the fitted curves
are calibrated to legacy generation-window anchors. Do not mix these numbers
with decode-only (2048-token prompt prefilled once per arm) measurements, whose
reports declare `measurement.window_class: "decode-only"` under Protocol v1.2.

## Notes

- `batch=1, ctx<=2048` reproduce the published fitted curve, which comes from legacy
  generation-window anchors (per-iteration prompt prefill included); decode-only current-main
  runs are a separate comparability class until the curves are refreshed. Larger values apply a
  transparent, conservative model (savings shrink toward zero, never invent a penalty) and are
  flagged `modelled` with lower confidence / a wider band.
- Honesty labels are first-class: out-of-range or borrowed-architecture answers come back
  `estimated` with `low` confidence and explanatory `notes`.
- For an HTTP version of the same estimation logic, see [`../api`](../api) (Cloudflare
  Worker). Its remote MCP surface exposes four differently-named tools —
  `estimate_quantization_energy`, `get_quantization_crossover`, `list_data_coverage`,
  `search_measurements` — focused on estimation and dataset lookup. This stdio server
  instead carries `list_architectures` and `recommend_config` (the optimizer), which the
  remote MCP surface does not: the two surfaces share the estimation core, but neither
  is a subset of the other.
