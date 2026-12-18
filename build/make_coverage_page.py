#!/usr/bin/env python3
"""Render /coverage/ - the claim-a-cell page.

Turns the empty cells of the coverage matrix into runnable recipes: one pinned
command per cell, the hardware class it needs, a runtime estimate, and a
pre-filled data-submission issue link. Measured cells show the mean effect and
replication count from data/coverage_matrix.csv, so the page regenerates from
the same file the PNG matrix is drawn from.

    python3 build/make_coverage_page.py           # write coverage/index.html
    python3 build/make_coverage_page.py --check   # CI: fail if the page is stale
"""
import csv
import html
import os
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from coverage_grid import ARCH_LABEL, ROWS, SIZES, SIZE_LABELS, single_known_stack  # noqa: E402
from csp_lib import apply_csp  # noqa: E402

CSV_PATH = os.path.join(ROOT, "data", "coverage_matrix.csv")
OUT_PATH = os.path.join(ROOT, "coverage", "index.html")

# H1 (review 2026-12-16): the page must keep stating the window and the
# comparability split. --check compares committed vs generated; without this
# guard a template edit could drop the sentence and regenerate in lockstep.
DISCLOSURE_MARKERS = (
    "legacy container window with per-iteration prompt prefill",
    "schema-1.4-r14 container and quickstart assets measure decode-only",
    "decode-only runs on current-main, the schema-1.4-r14 container and quickstart, "
    "and the pinned Colab notebook are a separate comparability class",
)


def check_disclosures(page_html):
    missing = [m for m in DISCLOSURE_MARKERS if m not in page_html]
    if missing:
        raise ValueError("coverage page is missing required H1 window disclosure: %s"
                         % "; ".join(missing))
    return page_html

SUBMIT_URL = "https://github.com/hongping-zh/ecocompute-mlcube/issues/new"
RUN_PREFIX = "curl -sSL https://quantenergy.tech/run.sh | bash -s --"

METHOD_LABEL = {
    "bnb NF4": "bitsandbytes NF4",
    "bnb INT8": "bitsandbytes INT8",
    "llama.cpp Q4_0": "llama.cpp Q4_0",
}
PRECISION_FLAG = {"bnb NF4": "nf4", "bnb INT8": "int8"}
PRECISION_NAME = {"bnb NF4": "NF4", "bnb INT8": "INT8", "llama.cpp Q4_0": "Q4_0"}

# One concrete, ungated model per size class - the grid asks for a size class,
# not a specific checkpoint, so any model of that size is a valid submission.
MODEL_RECIPE = {
    0.5: ("--model-id Qwen/Qwen2.5-0.5B-Instruct --params-b 0.5", "Qwen2.5-0.5B"),
    1.1: ("--model tinyllama-1.1b", "TinyLlama-1.1B"),
    1.5: ("--model qwen2.5-1.5b", "Qwen2.5-1.5B"),
    3.0: ("--model qwen2.5-3b", "Qwen2.5-3B"),
    7.0: ("--model qwen2.5-7b", "Qwen2.5-7B"),
    8.0: ("--model-id Qwen/Qwen3-8B --params-b 8", "Qwen3-8B"),
    9.0: ("--model-id 01-ai/Yi-1.5-9B-Chat --params-b 9", "Yi-1.5-9B"),
    14.0: ("--model-id Qwen/Qwen2.5-14B-Instruct --params-b 14", "Qwen2.5-14B"),
}


def load_cells():
    """Measured cells keyed by (method, arch, rounded params_b), from the CSV."""
    with open(CSV_PATH, encoding="utf-8-sig") as fh:
        lines = [line for line in fh if not line.lstrip('"').startswith("#")]
    cells = {}
    for row in csv.DictReader(lines):
        key = (row["method"], row["gpu_arch"], round(float(row["params_b"]), 3))
        cells[key] = row
    return cells


def generated_at():
    with open(CSV_PATH, encoding="utf-8-sig") as fh:
        first = fh.readline().strip().strip('"')
    prefix = "# generated_at:"
    return first[len(prefix):].strip() if first.startswith(prefix) else "unknown"


def cell_slug(method, arch, size):
    tag = {"bnb NF4": "nf4", "bnb INT8": "int8"}.get(method, "llama")
    return "c-%s-%s-%s" % (arch, tag, SIZE_LABELS[SIZES.index(size)].lower())


def claim_url(method, arch, size):
    model = MODEL_RECIPE[size][1]
    title = "Replication: %s · %s %s" % (ARCH_LABEL[arch], model, PRECISION_NAME[method])
    query = urllib.parse.urlencode({"template": "data_submission.yml", "title": title})
    return "%s?%s" % (SUBMIT_URL, query)


def neutral_label(row):
    """Interval shown for stack-unknown / mixed-stack cells (no direction)."""
    lo = float(row["vs_fp16_energy_pct_min"])
    hi = float(row["vs_fp16_energy_pct_max"])
    if abs(hi - lo) < 1e-9:
        return "%+.1f%%" % lo
    if min(abs(lo), abs(hi)) >= 100:
        return "%+.0f\u2026%+.0f%%" % (lo, hi)
    return "%+.1f\u2026%+.1f%%" % (lo, hi)


def stack_note(stack):
    parts = [p.strip() for p in stack.split("+") if p.strip()]
    return "stack unknown" if parts == ["unknown"] else "mixed stacks"


def render(cells):
    measured = sum(1 for m, a in ROWS for s in SIZES if (m, a, round(s, 3)) in cells)
    total = len(ROWS) * len(SIZES)
    empty = total - measured

    grid_rows = []
    for m, a in ROWS:
        tds = []
        for s in SIZES:
            c = cells.get((m, a, round(s, 3)))
            if c:
                v = float(c["vs_fp16_energy_pct_mean"])
                n = c["n_measurements"]
                if single_known_stack(c["stack"]):
                    cls = "good" if v < 0 else "bad"
                    label = "%+.1f%%" % v
                    small = "n=%s" % n
                    note = "single recorded stack - direction shown"
                else:
                    cls = "unk"
                    label = neutral_label(c)
                    small = "n=%s \u00b7 %s" % (n, stack_note(c["stack"]))
                    note = "interval only - no direction"
                title = "n=%s measurement(s); thermal %s; stack %s; %s" % (
                    n, c["thermal_mode"], c["stack"], note)
                tds.append(
                    '<td class="m %s" title="%s"><span>%s</span><small>%s</small></td>'
                    % (cls, html.escape(title, quote=True), html.escape(label),
                       html.escape(small))
                )
            else:
                tds.append('<td class="e"><a href="#%s">claim</a></td>' % cell_slug(m, a, s))
        grid_rows.append(
            "<tr><th>%s<span>%s</span></th>%s</tr>"
            % (METHOD_LABEL[m], ARCH_LABEL[a], "".join(tds))
        )
    size_head = "".join("<th>%s</th>" % label for label in SIZE_LABELS)

    cards = []
    for m, a in ROWS:
        for s in SIZES:
            if (m, a, round(s, 3)) in cells:
                continue
            label = SIZE_LABELS[SIZES.index(s)]
            name = "%s · %s · %s" % (METHOD_LABEL[m], ARCH_LABEL[a], label)
            if m.startswith("llama.cpp"):
                cmd_block = (
                    '<p class="meta">llama.cpp runs use a separate harness - the '
                    'llama.cpp window study on the <a href="/measured/">evidence page</a> '
                    "is the template. Open the form below to coordinate before running.</p>"
                )
            else:
                cmd = "%s %s --precision %s" % (RUN_PREFIX, MODEL_RECIPE[s][0], PRECISION_FLAG[m])
                cmd_block = (
                    '<div class="cmd"><code>%s</code>'
                    '<button class="copy" type="button" data-cmd="%s">Copy</button></div>'
                    % (html.escape(cmd), html.escape(cmd, quote=True))
                )
            cards.append(
                """
  <article class="card cell" id="%s">
    <h3>%s</h3>
    %s
    <p class="meta">~2 min per run with warm caches; budget 15-35 min end-to-end on a
    fresh machine (the first run downloads the container image and the model). The card
    must be an NVIDIA GPU of the <b>%s</b> class - energy needs NVML.</p>
    <p class="meta">Then submit the <code>energy.json</code> through the data-submission
    form and write <b>%s</b> in its Deviations field.</p>
    <a class="btn" href="%s" target="_blank" rel="noopener">Open the data-submission form</a>
  </article>"""
                % (cell_slug(m, a, s), name, cmd_block, ARCH_LABEL[a], name, claim_url(m, a, s))
            )

    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Coverage - claim an empty cell</title>
<meta name="description" content="The EcoCompute coverage matrix has %(total)d cells; %(measured)d are measured and %(empty)d are not. This page turns each empty cell into a one-command recipe plus a submission form: pick a cell, run it on a matching NVIDIA GPU, submit the report." />
<link rel="canonical" href="https://quantenergy.tech/coverage/" />
<meta property="og:title" content="Coverage - claim an empty cell" />
<meta property="og:description" content="%(empty)d empty cells on the EcoCompute coverage matrix, each with a pinned one-line measurement command and a submission form." />
<meta property="og:type" content="article" />
<meta property="og:url" content="https://quantenergy.tech/coverage/" />
<meta property="og:image" content="https://quantenergy.tech/preview.png" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:image" content="https://quantenergy.tech/preview.png" />
<style>
  :root{
    --bg:#0b1020; --card:#121a30; --card2:#0f1730; --line:#243352;
    --txt:#e8edf7; --muted:#94a3b8; --accent:#38bdf8;
    --good:#10b981; --bad:#f43f5e; --unk:#94a3b8;
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;background:radial-gradient(1200px 600px at 50%% -10%%,#16224a 0%%,var(--bg) 55%%);color:var(--txt);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",Roboto,Helvetica,Arial,sans-serif}
  .wrap{max-width:860px;margin:0 auto;padding:32px 20px 56px}
  .top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:22px}
  .brand{font-weight:800;font-size:18px}
  .brand span{color:var(--accent)}
  .nav{display:flex;gap:8px;flex-wrap:wrap;font-size:13px}
  .nav a{color:var(--muted);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:6px 13px;background:var(--card);font-weight:600}
  .nav a:hover{border-color:var(--accent);color:var(--txt)}
  h1{font-size:28px;line-height:1.25;margin:0 0 8px;font-weight:800}
  .sub{font-size:15px;color:var(--muted);line-height:1.65;margin:0 0 18px}
  .sub a{color:var(--accent);text-decoration:none}
  p,li{color:#d3dcf6}
  a{color:var(--accent);text-decoration:none}
  a:hover{text-decoration:underline}
  .card{background:linear-gradient(180deg,var(--card) 0%%,var(--card2) 100%%);border:1px solid var(--line);border-radius:16px;padding:22px 22px 20px;margin-bottom:18px}
  .card h2{font-size:15px;color:var(--muted);margin:0 0 16px;font-weight:600;letter-spacing:.6px;text-transform:uppercase}
  .card h3{font-size:15px;margin:0 0 12px;font-weight:700}
  .meta{font-size:13px;color:var(--muted);line-height:1.6;margin:8px 0}
  .meta a{color:var(--accent)}
  .steps{font-size:14px;line-height:1.75;margin:0;padding-left:20px}
  .steps b{color:var(--txt)}
  .grid{width:100%%;border-collapse:collapse;font-size:12.5px;margin:6px 0 0}
  .grid th,.grid td{border:1px solid var(--line);padding:8px 4px;text-align:center;line-height:1.35}
  .grid thead th{font-size:11px;letter-spacing:.4px;text-transform:uppercase;color:var(--muted);font-weight:700}
  .grid tbody th{text-align:left;padding:8px 10px;font-weight:700;font-size:12.5px;white-space:nowrap}
  .grid tbody th span{display:block;font-weight:600;color:var(--muted);font-size:11px;letter-spacing:.4px;text-transform:uppercase}
  .grid td.m span{display:block;font-weight:700;font-variant-numeric:tabular-nums}
  .grid td.m small{display:block;color:var(--muted);font-size:10.5px;margin-top:1px}
  .grid td.m.good span{color:var(--good)} .grid td.m.bad span{color:var(--bad)}
  .grid td.m.unk{background:rgba(148,163,184,.07)} .grid td.m.unk span{color:var(--unk)}
  .grid td.e a{font-size:11.5px;font-weight:700;color:var(--accent)}
  .cmd{display:flex;align-items:stretch;gap:0;margin:10px 0 12px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#0a1226}
  .cmd code{flex:1;padding:11px 12px;font-size:12.5px;line-height:1.5;color:#cfe3ff;word-break:break-all;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:transparent}
  .cmd button.copy{border:0;border-left:1px solid var(--line);background:var(--card);color:var(--accent);font-weight:700;font-size:12px;padding:0 14px;cursor:pointer}
  .cmd button.copy:hover{background:#17234a}
  .cell .btn{display:inline-block;background:var(--accent);color:#06223a;font-weight:700;font-size:13px;text-decoration:none;padding:9px 14px;border-radius:9px;margin-top:4px}
  .cell .btn:hover{text-decoration:none;transform:translateY(-1px)}
  .footlinks{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin-top:10px}
  footer{font-size:12px;color:var(--muted);line-height:1.7;margin-top:26px}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">Eco<span>Compute</span> · Coverage</div>
    <nav class="nav"><a href="/">Tool</a><a href="/measured/">Evidence</a><a href="/method/">Protocol</a><a href="/changelog/">Changelog</a><a href="/contribute/">Contribute</a><a href="/about/">About</a></nav>
  </div>

  <h1>Coverage - claim an empty cell</h1>
  <p class="sub">The <a href="/measured/">coverage matrix</a> has %(total)d cells (quantization method x GPU architecture x model size).
  <b>%(measured)d are measured; %(empty)d are not.</b> This page turns every empty cell into a concrete run:
  one pinned command, the GPU class it needs, a runtime estimate, and a submission form that lands in the same
  review queue as every other replication.</p>

  <div class="card">
    <h2>How claiming works</h2>
    <ol class="steps">
      <li><b>Pick an empty cell</b> whose architecture row matches the NVIDIA card you can run on (rented is fine - the July anchors were rented).</li>
      <li><b>Run the one-line command</b> shown on the cell. It downloads the pinned release, verifies its checksum,
          and measures the quantized model against its own FP16 baseline on the same card via NVML, writing a
          schema-validated <code>energy.json</code>.</li>
      <li><b>Submit</b> through the data-submission form - paste the validator output and the report verbatim, and write
          the cell name in the Deviations field.</li>
      <li><b>Review.</b> The maintainer re-checks the run against the reference implementation and merges it into
          <code>measured.csv</code>; the grid and this page regenerate from that file. The cell then shows n=1 -
          repeats are welcome and add to n, so a claim is not a reservation.</li>
    </ol>
    <p class="meta" style="margin-top:14px">Measured cells show the mean change in energy per token vs FP16 (or the
    interval when stacks are unknown or mixed) and the measurement count (n), as of the matrix build
    <b>%(generated_at)s</b>. Source:
    <a href="https://github.com/hongping-zh/quant-energy/blob/main/data/coverage_matrix.csv" target="_blank" rel="noopener">data/coverage_matrix.csv</a>.
    Every number states its window (generation-only; bitsandbytes rows are the legacy container window with per-iteration prompt prefill; the schema-1.4-r14 container and quickstart assets measure decode-only, like current-main and the pinned Colab notebook (the r13 container and quickstart assets also measured decode-only but predate the machine-readable fields and are unclassified); decode-only runs on current-main, the schema-1.4-r14 container and quickstart, and the pinned Colab notebook are a separate comparability class), its thermal mode (t) and its software stack (bnb) in the cell tooltip.
    <b>A direction only counts within one stack:</b> the RTX 5090 3B NF4 cell measured +11.7%% in the seed session
    (bnb/torch/cuda not recorded) and &#8722;8.0%%/&#8722;7.4%% when re-measured on bnb 0.50.2. Cells whose anchors carry an
    <i>unknown</i> stack or mix several stacks are therefore shown in neutral grey with an interval only &#8212; no
    green/red direction is assigned, and grey is not a claim of zero effect.</p>
    <p class="meta">This grid holds legacy generation-window measurements only. Decode-only-layer reports (Protocol v1.2
    <code>window_class: decode-only</code>) are a separate comparability class and are never folded into this grid or
    <code>coverage_matrix.csv</code> &#8212; the first archived one, the 2026-12-18 <code>@bochencs</code> A800 r14
    replication (three trials), is listed in the <a href="/replications/">replications gallery</a> and
    <code>data/replications/</code> only.</p>
  </div>

  <div class="card">
    <h2>The grid</h2>
    <table class="grid">
      <thead><tr><th></th>%(size_head)s</tr></thead>
      <tbody>
      %(grid_rows)s
      </tbody>
    </table>
    <p class="meta">Green = quantization saved energy within one recorded stack, red = it cost energy.
    Neutral grey = stack unknown or mixed: interval only, no direction. Click "claim" to jump to the recipe.</p>
  </div>

  <h2 style="font-size:22px;margin:6px 0 12px">Empty cells - pick one</h2>
  %(cards)s

  <footer>
    Energy needs NVIDIA NVML; AMD cards are detected by name but report <code>basis: unavailable</code> rather than a
    number, so no AMD row exists here. The matrix does not include batch&nbsp;&gt;&nbsp;1 or context&nbsp;&ne;&nbsp;2048 -
    that is a separate, larger gap (see the <a href="/method/">protocol</a>).
    <div class="footlinks">
      <a href="/measured/">← Evidence</a>
      <a href="/contribute/">Contribute</a>
      <a href="/changelog/">Changelog</a>
    </div>
    <br>MLCommons, MLPerf and MLCube are trademarks of MLCommons Association, used nominatively.
  </footer>
</div>
<script>
document.addEventListener("click", function (event) {
  var button = event.target.closest("button.copy");
  if (!button) return;
  navigator.clipboard.writeText(button.dataset.cmd || "").then(function () {
    var old = button.textContent;
    button.textContent = "Copied";
    setTimeout(function () { button.textContent = old; }, 1200);
  });
});
</script>
</body>
</html>
""" % {
        "total": total,
        "measured": measured,
        "empty": empty,
        "generated_at": html.escape(generated_at()),
        "size_head": size_head,
        "grid_rows": "\n      ".join(grid_rows),
        "cards": "\n".join(cards),
    }
    return check_disclosures(apply_csp(page))


def main():
    try:
        page = render(load_cells())
    except ValueError as exc:
        print("FAIL: %s" % exc, file=sys.stderr)
        return 1
    if "--check" in sys.argv:
        try:
            with open(OUT_PATH, encoding="utf-8") as fh:
                current = fh.read()
        except FileNotFoundError:
            print("FAIL: %s is missing - run build/make_coverage_page.py" % OUT_PATH,
                  file=sys.stderr)
            return 1
        if current != page:
            print("FAIL: coverage/index.html is stale - run python3 build/make_coverage_page.py",
                  file=sys.stderr)
            return 1
        print("coverage page OK (%d cells, %d empty)" % (
            len(ROWS) * len(SIZES), page.count('class="card cell"')))
        return 0
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    print("wrote coverage/index.html (%d cells, %d empty)" % (
        len(ROWS) * len(SIZES), page.count('class="card cell"')))
    return 0


if __name__ == "__main__":
    sys.exit(main())
