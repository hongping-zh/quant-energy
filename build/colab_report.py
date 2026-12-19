"""Report builder and pinned-validator loader for the Colab notebook.

Stdlib only. This file is embedded verbatim into
notebooks/ecocompute-measure.ipynb by build/make_colab_notebook.py, so the
notebook can write an schema-1.4 report, dump its L0 sidecars and validate the
result against the pinned schema-1.4-r14 schema and validator before writing
energy.json, without importing anything from this repository at runtime.
"""
import datetime
import hashlib
import importlib.util
import json
import pathlib
import urllib.request

SCHEMA_VERSION = "ecocompute-energy/1.4"
PROTOCOL_VERSION = "ecocompute-protocol/1.2"
PINNED_MLCUBE_REF = "schema-1.4-r14"
NOTEBOOK_PIN = "site-2026-12-19b"
PINNED_SCHEMA_SHA256 = "026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408"
PINNED_VALIDATOR_SHA256 = "db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f"
PINNED_SCHEMA_URL = (
    "https://raw.githubusercontent.com/hongping-zh/ecocompute-mlcube/"
    "schema-1.4-r14/schema/energy.schema.json"
)
PINNED_VALIDATOR_URL = (
    "https://raw.githubusercontent.com/hongping-zh/ecocompute-mlcube/"
    "schema-1.4-r14/tools/validate.py"
)

# Same compared pins as entrypoint.py reference_pins() (requirements.txt,
# torch deliberately not pin-compared outside the container image).
PACKAGE_PINS = {
    "transformers": "4.57.6",
    "bitsandbytes": "0.43.3",
    "accelerate": "1.14.0",
    "nvidia-ml-py": "13.610.43",
    "sentencepiece": "0.2.2",
}

TOKENS_PER_RUN = 256
ITERATIONS = 10
WARMUP = 2
BATCH_SIZE = 1

DECODE_ONLY_WINDOW_NOTE = (
    "decode-only window: the prompt is tiled or truncated to context_length "
    "(clamped to the model's maximum positions) and prefilled once per arm "
    "before the power sampler starts; each measured iteration decodes 256 "
    "greedy tokens from that cached KV prefix (the KV cache is rewound to the "
    "prompt length between iterations). Prefill, model load, quantization and "
    "warm-up are excluded from the integral; idle power is not subtracted. "
    "The published v1.1.0 anchors and the r12-and-earlier container/quickstart "
    "assets are legacy generation-window runs that re-prefilled the prompt "
    "inside every iteration; the schema-1.4-r14 container/quickstart assets "
    "measure decode-only and declare measurement.window_class decode-only and "
    "protocol_version ecocompute-protocol/1.2 (the r13 assets also measured "
    "decode-only but predate both fields and are unclassified). A 2048-token "
    "decode-only run is a separate comparability class from those legacy "
    "anchors until reference curves are refreshed."
)


def prepare_trace(samples):
    """Quantize samples to the exact values the sidecar CSV writes (3 decimals)."""
    rows = []
    for t, w in samples:
        qt, qw = round(float(t), 3), round(float(w), 3)
        if rows and qt <= rows[-1][0]:
            raise ValueError(
                "power-trace timestamps must strictly increase at 1 ms resolution "
                f"(got {qt} after {rows[-1][0]})")
        rows.append((qt, qw))
    if len(rows) < 2:
        raise ValueError("power trace needs at least two samples")
    return rows


def trapezoid_joules(rows):
    """trapezoid-csv-v1: same summation order as tools/validate.py."""
    joules = 0.0
    for (t1, w1), (t2, w2) in zip(rows, rows[1:]):
        joules += (w1 + w2) / 2.0 * (t2 - t1)
    return joules


def render_trace_csv(rows):
    lines = ["t_s,power_w"] + ["%.3f,%.3f" % (t, w) for t, w in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def arm_metrics(result):
    """Metrics re-derived from the quantized rows that go into the sidecar."""
    rows = prepare_trace(result["samples"])
    tokens = int(result["tokens_generated"])
    if tokens <= 0:
        raise ValueError("tokens_generated must be positive")
    energy = trapezoid_joules(rows)
    total = round(energy, 6)
    wall = float(result["wall_seconds"])
    if wall <= 0:
        raise ValueError("wall_seconds must be positive")
    span = rows[-1][0] - rows[0][0]
    if span <= 0:
        raise ValueError("power-trace timestamps do not advance")
    return {
        "rows": rows,
        "total_energy_joules": total,
        "tokens_generated": tokens,
        "energy_per_token_mj": round(total / tokens * 1000.0, 3),
        "avg_power_watts": round(sum(w for _, w in rows) / len(rows), 1),
        "throughput_tokens_per_s": round(tokens / wall, 1),
        "sample_rate_achieved_hz": round((len(rows) - 1) / span, 3),
    }


def write_trace_sidecar(directory, role, filename, result, precision=None):
    """Write a measure-window sidecar as LF UTF-8 bytes and return its descriptor."""
    rows = prepare_trace(result["samples"])
    raw = render_trace_csv(rows)
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_bytes(raw)
    integral = round(trapezoid_joules(rows), 6)
    return {
        "role": role,
        "precision": precision or result["precision"],
        "stream": "measure_window",
        "file": filename,
        "samples": len(rows),
        "dropped_samples": int(result.get("dropped_samples", 0)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "sample_window": {"first_sample": 0, "last_sample": len(rows) - 1},
        "integral": {
            "rule": "trapezoid-csv-v1",
            "value": integral,
            "unit": "joules",
            "note": (
                "trapezoid over every decode-only measure-window sample in this "
                "sidecar (trapezoid-csv-v1); recomputed from the CSV bytes as "
                "written on disk, so the headline is re-derivable bit-for-bit"
            ),
        },
    }


def build_software(python_version, packages, torch_cuda, nvidia_driver):
    pkgs = {str(k): str(v) for k, v in packages.items() if v}
    differs = sorted(
        "%s %s != %s" % (name, pkgs.get(name) or "missing", pinned)
        for name, pinned in PACKAGE_PINS.items()
        if pkgs.get(name) != pinned
    )
    sw = {
        "python": str(python_version),
        "packages": pkgs,
        "torch_cuda": torch_cuda if isinstance(torch_cuda, str) else None,
        "nvidia_driver": str(nvidia_driver or "unavailable"),
        "reference_pins": dict(PACKAGE_PINS),
        "matches_reference_pins": not differs,
        "differs_from_reference_pins": differs,
        "comparability_note": (
            "This notebook is an independent re-implementation of Protocol v1.2's "
            "decode-only measurement for Colab, not the EcoCompute MLCube container "
            "image: its Python runtime and dependency set differ from the container "
            "by construction (torch is recorded but not pin-compared). "
            "reference_pins lists the published requirements.txt pins that are "
            "compared. The report was validated against the pinned "
            "schema-1.4-r14 schema and tools/validate.py before being written."
            + (" This run differs from those pins: bitsandbytes/transformers "
               "quantization kernels change between releases, so "
               "vs_fp16_energy_pct may not be directly comparable with reports "
               "produced by the image." if differs else "")
        ),
    }
    return sw


def build_report(primary, baseline, gpu_name, gpu_arch, host, model_name,
                 params_b, params_b_source, requested_context_length, arm_order,
                 arm_order_seed, idle_watts, idle_temp_c, software, trace_entries,
                 timestamp_utc=None):
    precision = primary.get("precision")
    if precision not in ("FP16", "NF4", "INT8"):
        raise ValueError("unsupported precision: %r" % (precision,))
    if primary.get("context_length") is None:
        raise ValueError("primary result is missing context_length")
    if baseline is not None and baseline.get("precision") != "FP16":
        raise ValueError("baseline arm must be precision FP16")
    if baseline is not None and precision == "FP16":
        raise ValueError("an FP16 primary arm has no separate FP16 baseline")

    pm = arm_metrics(primary)
    bm = arm_metrics(baseline) if baseline is not None else None
    expected_tokens = TOKENS_PER_RUN * ITERATIONS
    for label, metrics in (("primary", pm), ("baseline", bm)):
        if metrics is not None and metrics["tokens_generated"] != expected_tokens:
            raise ValueError(
                "%s arm generated %d tokens, expected %d (tokens_per_run %d x "
                "iterations %d)" % (label, metrics["tokens_generated"],
                                    expected_tokens, TOKENS_PER_RUN, ITERATIONS))

    rates = [pm["sample_rate_achieved_hz"]]
    if bm is not None:
        rates.append(bm["sample_rate_achieved_hz"])
    sample_rate_hz = round(min(rates), 3)

    packages = software.get("packages") or {}
    engine_name = "transformers"
    engine_version = str(packages.get("transformers") or "unknown")

    results = {
        "total_energy_joules": pm["total_energy_joules"],
        "tokens_generated": pm["tokens_generated"],
        "energy_per_token_mj": pm["energy_per_token_mj"],
        "avg_power_watts": pm["avg_power_watts"],
        "throughput_tokens_per_s": pm["throughput_tokens_per_s"],
        "basis": "measured",
        "note": (
            "decode-only measure-window headline: total_energy_joules is the "
            "trapezoid of the primary stream=measure_window sidecar; "
            "energy_per_token_mj = total_energy_joules / tokens_generated * 1000."
        ),
    }
    if bm is not None:
        fp16_mj = bm["energy_per_token_mj"]
        if fp16_mj <= 0:
            raise ValueError("FP16 baseline energy per token must be positive")
        vs_fp16 = round(
            (pm["energy_per_token_mj"] / fp16_mj - 1.0) * 100.0, 1)
        results.update({
            "fp16_energy_per_token_mj": fp16_mj,
            "fp16_avg_power_watts": bm["avg_power_watts"],
            "fp16_throughput_tokens_per_s": bm["throughput_tokens_per_s"],
            "vs_fp16_energy_pct": vs_fp16,
            "fp16_cooldown_s": baseline["thermal"].get("cooldown_s"),
            "fp16_cooldown_converged": baseline["thermal"].get("cooldown_converged"),
        })
    elif precision != "FP16":
        results["fp16_energy_per_token_mj"] = None
        results["vs_fp16_energy_pct"] = None

    thermal = dict(primary["thermal"])
    thermal["arm_order"] = "randomized"
    base_note = str(primary.get("thermal", {}).get("note") or "").strip()
    thermal["note"] = (
        "Arm order: randomized (seed %s) produced sequence: %s. "
        "An enforced cooldown to idle ran before every arm. "
        "The idle reference was sampled with the CUDA context active, before any model weights were loaded. "
        % (arm_order_seed, " then ".join(arm_order))
        + (base_note + " " if base_note else "")
        + "Do not compare across thermal modes."
    ).strip()

    measurement = {
        "method": (
            "NVML on-device GPU-package power sampling, trapezoidal integration "
            "(Colab notebook, decode-only window)"
        ),
        "sample_rate_hz": sample_rate_hz,
        "sample_rate_hz_requested": primary.get(
            "sample_rate_hz_requested", 100),
        "sample_rate_hz_note": (
            "sample_rate_hz is the ACHIEVED rate: (n_samples - 1) / timestamp "
            "span recomputed from each arm's stream=measure_window sidecar "
            "timestamps; the report declares the lower arm's value. It is not "
            "the requested rate. The sampler paces against absolute monotonic "
            "deadlines instead of sleeping after each read."
        ),
        "window": "generation",
        "window_class": "decode-only",
        "window_note": DECODE_ONLY_WINDOW_NOTE,
        "tokens_per_run": TOKENS_PER_RUN,
        "tokens_per_run_note": (
            "each iteration decodes exactly 256 greedy tokens from the cached "
            "prompt KV prefix (the cache is rewound to the prompt length between "
            "iterations); prefill happens once per arm outside the sampler window"
        ),
        "iterations": ITERATIONS,
        "iterations_note": "10 decode iterations within one session; this is n=1.",
        "warmup": WARMUP,
        "warmup_runs": WARMUP,
        "context_length": int(primary["context_length"]),
        "cooldown": {
            arm: r["cooldown_before_run"] for arm, r in (
                (("primary", primary),) +
                ((("fp16_baseline", baseline),) if baseline is not None else ()))
        },
        "thermal_per_arm": {
            "primary": primary["thermal"],
            **({"fp16_baseline": baseline["thermal"]}
               if baseline is not None else {}),
        },
        "integration_note": (
            "Energy is the trapezoidal integral of sampled power. On RTX 4090 "
            "the GPU hardware energy counter read on average 14.9% higher "
            "(2.5-31.8%) than integrating the same traces "
            "(doi:10.5281/zenodo.22295184); no counter cross-check is available here."
        ),
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark": "ecocompute-energy-methodology",
        "follows_mlcommons_energy_reporting_conventions": True,
        "certified_benchmark_result": False,
        "scenario": "SingleStream",
        "scenario_note": (
            "Colab notebook measurement, batch=1, decode-only measurement "
            "window; not LoadGen-enforced."
        ),
        "timestamp_utc": timestamp_utc or (
            datetime.datetime.now(datetime.timezone.utc)
            .isoformat().replace("+00:00", "Z")
        ),
        "system_under_test": {
            "gpu": str(gpu_name),
            "gpu_arch": str(gpu_arch or "unknown"),
            "accelerator_count": 1,
            "host": str(host),
            "idle_watts": round(float(idle_watts), 1),
            "idle_temp_c": (None if idle_temp_c is None
                            else round(float(idle_temp_c), 1)),
        },
        "workload": {
            "model_name": str(model_name),
            "params_b": None if params_b is None else float(params_b),
            "params_b_source": str(params_b_source),
            "precision": precision,
            "batch_size": BATCH_SIZE,
            "context_length": int(primary["context_length"]),
            "context_length_requested": int(requested_context_length),
            "prompt_tokens": int(primary["prompt_tokens"]),
            "max_new_tokens": TOKENS_PER_RUN,
            "decoding": "greedy",
        },
        "engine": {
            "name": engine_name,
            "version": engine_version,
            "backend": "bitsandbytes" if precision in ("NF4", "INT8") else "pytorch",
        },
        "measurement_source": "direct-nvml",
        "measurement": measurement,
        "software": software,
        "thermal": thermal,
        "results": results,
        "provenance": {
            "tool": "https://quantenergy.tech",
            "notebook": "EcoCompute Colab notebook (pinned source tag %s)" % NOTEBOOK_PIN,
            "code": "https://github.com/hongping-zh/quant-energy",
            "pinned_mlcube_release": PINNED_MLCUBE_REF,
            "schema_sha256": PINNED_SCHEMA_SHA256,
            "validator_sha256": PINNED_VALIDATOR_SHA256,
            "dataset_doi": "10.5281/zenodo.24709376",
            "reference_values_doi": "10.5281/zenodo.19647290",
        },
        "notice": (
            "Not a certified benchmark result and not an MLPerf result. GPU "
            "package power only (not wall AC). Single observation unless the "
            "repeat cell was used. Schema and validator pinned to MLCube "
            "release %s." % PINNED_MLCUBE_REF
        ),
    }

    if trace_entries:
        report["power_trace"] = {
            "format": "csv",
            "columns": ["t_s", "power_w"],
            "sample_rate_hz": sample_rate_hz,
            "window": "generation",
            "window_class": "decode-only",
            "window_note": (
                "reported energy = trapezoidal integral of a dedicated sampler "
                "running over the decode-only window (the prompt was prefilled "
                "once per arm before the sampler started; prefill, load, "
                "quantization and warm-up excluded; idle power not subtracted). "
                "The sampler's own samples are in the stream=measure_window "
                "sidecars, which carry sha256/bytes/sample_window/integral: the "
                "reported figure is re-derivable from those files bit-for-bit."
            ),
            "l0_revision": "1.3-r7",
            "files": trace_entries,
        }
    return report


def _read_pinned(url, digest, label):
    try:
        raw = urllib.request.urlopen(url, timeout=60).read()
    except Exception as exc:
        raise RuntimeError(
            "cannot download pinned %s from %s: %s" % (label, url, exc)) from exc
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest:
        raise RuntimeError(
            "pinned %s digest mismatch from %s: expected %s, got %s"
            % (label, url, digest, actual))
    return raw


def load_pinned_validator(workdir="ecocompute-out"):
    """Fetch/verify the pinned schema-1.4-r14 schema and validator and load it."""
    root = pathlib.Path(workdir) / "_pinned_mlcube"
    schema_path = root / "schema" / "energy.schema.json"
    validator_path = root / "tools" / "validate.py"
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    validator_path.parent.mkdir(parents=True, exist_ok=True)

    schema_raw = None
    if schema_path.is_file():
        candidate = schema_path.read_bytes()
        if hashlib.sha256(candidate).hexdigest() == PINNED_SCHEMA_SHA256:
            schema_raw = candidate
    if schema_raw is None:
        schema_raw = _read_pinned(
            PINNED_SCHEMA_URL, PINNED_SCHEMA_SHA256, "energy.schema.json")
        schema_path.write_bytes(schema_raw)

    validator_raw = None
    if validator_path.is_file():
        candidate = validator_path.read_bytes()
        if hashlib.sha256(candidate).hexdigest() == PINNED_VALIDATOR_SHA256:
            validator_raw = candidate
    if validator_raw is None:
        validator_raw = _read_pinned(
            PINNED_VALIDATOR_URL, PINNED_VALIDATOR_SHA256, "tools/validate.py")
        validator_path.write_bytes(validator_raw)

    schema = json.loads(schema_raw.decode("utf-8"))
    spec = importlib.util.spec_from_file_location(
        "ecocompute_pinned_validator", str(validator_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, schema
