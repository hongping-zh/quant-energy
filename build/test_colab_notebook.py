#!/usr/bin/env python3
"""Colab notebook report tests: the notebook template must produce a report the
pinned schema-1.4-r14 schema and validator accept before energy.json is written.

Runs standalone (stdlib only; no pytest required): python3 build/test_colab_notebook.py
"""
import hashlib
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BUILD))

import colab_report as cr  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "ecocompute-measure.ipynb"
VENDOR = ROOT / "build" / "vendor" / "mlcube"
VENDOR_SCHEMA = VENDOR / "schema" / "energy.schema.json"
VENDOR_VALIDATOR = VENDOR / "tools" / "validate.py"
NOTEBOOK_TAG = cr.NOTEBOOK_PIN

MATCHING_PACKAGES = {
    "torch": "2.5.1",
    "transformers": "4.57.6",
    "bitsandbytes": "0.43.3",
    "accelerate": "1.14.0",
    "nvidia-ml-py": "13.610.43",
    "sentencepiece": "0.2.2",
}


def _lf_bytes(path):
    return pathlib.Path(path).read_bytes().replace(b"\r\n", b"\n")


def _write_cache(root):
    """Put LF-normalized vendored r14 files in the notebook's cache layout."""
    schema = pathlib.Path(root) / "_pinned_mlcube" / "schema" / "energy.schema.json"
    validator = pathlib.Path(root) / "_pinned_mlcube" / "tools" / "validate.py"
    schema.parent.mkdir(parents=True, exist_ok=True)
    validator.parent.mkdir(parents=True, exist_ok=True)
    schema.write_bytes(_lf_bytes(VENDOR_SCHEMA))
    validator.write_bytes(_lf_bytes(VENDOR_VALIDATOR))


def _result(precision, watts, hz=50.0, samples_n=100, tokens=2560, requested_hz=100):
    dt = 1.0 / hz
    samples = [(round(i * dt, 3), round(float(watts), 3)) for i in range(samples_n)]
    wall = round((samples_n - 1) * dt, 3)
    return {
        "precision": precision,
        "context_length": 2048,
        "prompt_tokens": 2048,
        "tokens_generated": tokens,
        "samples": samples,
        "wall_seconds": wall,
        "dropped_samples": 0,
        "sample_rate_hz_requested": requested_hz,
        "nvml_update_hz_effective": hz,
        "cooldown_before_run": {"waited_seconds": 1.0, "converged": True},
        "thermal": {
            "mode": "cold",
            "basis": "measured",
            "warmup_runs": 2,
            "cooldown_s": 1.0,
            "cooldown_converged": True,
            "temperature_start_c": 30.0,
            "temperature_steady_c": None,
            "temperature_end_c": 35.0,
            "temperature_peak_c": 37.5,
            "steady_state_reached": False,
            "note": "cold mode: enforced cooldown to idle before load; steady_state_reached: false.",
        },
    }


def _report_for(tmpdir, precision="NF4", with_baseline=True, packages=None,
                requested_hz=100):
    primary = _result(precision, 80.0 if precision == "NF4" else 140.0,
                      requested_hz=requested_hz)
    baseline = _result("FP16", 140.0, requested_hz=requested_hz) if with_baseline and precision != "FP16" else None
    entries = [cr.write_trace_sidecar(
        tmpdir, "primary", "energy-trace-primary.csv", primary, precision=precision)]
    if baseline is not None:
        entries.append(cr.write_trace_sidecar(
            tmpdir, "fp16_baseline", "energy-trace-fp16_baseline.csv",
            baseline, precision="FP16"))
    software = cr.build_software("3.12.8", packages or MATCHING_PACKAGES,
                                 "12.1", "550.54.15")
    report = cr.build_report(
        primary=primary,
        baseline=baseline,
        gpu_name="Tesla T4",
        gpu_arch="turing",
        host="Linux-test",
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        params_b=1.1,
        params_b_source="parsed-from-model-name",
        requested_context_length=2048,
        arm_order=["NF4", "FP16"] if baseline is not None else [precision],
        arm_order_seed=123456,
        idle_watts=5.0,
        idle_temp_c=31.0,
        software=software,
        trace_entries=entries,
        timestamp_utc="2026-12-16T00:00:00Z",
    )
    return report, primary, baseline, entries


def test_pinned_files_and_urls():
    assert hashlib.sha256(_lf_bytes(VENDOR_SCHEMA)).hexdigest() == cr.PINNED_SCHEMA_SHA256
    assert hashlib.sha256(_lf_bytes(VENDOR_VALIDATOR)).hexdigest() == cr.PINNED_VALIDATOR_SHA256
    for url in (cr.PINNED_SCHEMA_URL, cr.PINNED_VALIDATOR_URL):
        assert "/schema-1.4-r14/" in url, url
    assert cr.SCHEMA_VERSION == "ecocompute-energy/1.4"
    assert cr.PROTOCOL_VERSION == "ecocompute-protocol/1.2"
    assert len(cr.PINNED_SCHEMA_SHA256) == 64 and len(cr.PINNED_VALIDATOR_SHA256) == 64


def test_offline_pinned_cache_and_nf4_report_validate(tmpdir):
    _write_cache(tmpdir)
    original_urlopen = cr.urllib.request.urlopen

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("network should not be touched with a valid cache")

    cr.urllib.request.urlopen = fail_urlopen
    try:
        validator_mod, schema = cr.load_pinned_validator(tmpdir)
    finally:
        cr.urllib.request.urlopen = original_urlopen
    assert "ecocompute-energy/1.4" in schema["properties"]["schema_version"]["enum"]

    report, primary, baseline, entries = _report_for(tmpdir, "NF4", True)
    workload = report["workload"]
    assert workload["decoding"] == "greedy"
    assert workload["batch_size"] == 1
    assert workload["context_length"] == 2048
    assert workload["context_length_requested"] == 2048
    assert workload["prompt_tokens"] == 2048
    assert workload["max_new_tokens"] == 256
    assert report["engine"] == {"name": "transformers", "version": "4.57.6",
                                "backend": "bitsandbytes"}

    measurement = report["measurement"]
    assert measurement["window"] == "generation"
    assert measurement["window_class"] == "decode-only"
    assert report["protocol_version"] == "ecocompute-protocol/1.2"
    assert "decode-only" in measurement["window_note"]
    assert "prefilled once per arm" in measurement["window_note"]
    assert measurement["sample_rate_hz"] == 50.0, measurement["sample_rate_hz"]
    assert measurement["sample_rate_hz_requested"] == 100
    assert "ACHIEVED" in measurement["sample_rate_hz_note"]
    assert measurement["tokens_per_run"] == 256
    assert measurement["iterations"] == 10
    assert measurement["warmup_runs"] == 2
    assert "primary" in measurement["cooldown"]
    assert "fp16_baseline" in measurement["cooldown"]
    assert set(measurement["thermal_per_arm"]) == {"primary", "fp16_baseline"}

    thermal = report["thermal"]
    assert thermal["mode"] == "cold"
    assert thermal["basis"] == "measured"
    assert thermal["warmup_runs"] == 2
    assert thermal["temperature_peak_c"] >= max(
        thermal["temperature_start_c"], thermal["temperature_end_c"])
    assert thermal["steady_state_reached"] is False
    assert thermal["arm_order"] == "randomized"
    assert "123456" in thermal["note"] and "then" in thermal["note"]
    assert "CUDA context active" in thermal["note"]
    assert "Do not compare across thermal modes" in thermal["note"]
    for old_key in ("warmup_iterations", "gpu_temp_at_start_c", "gpu_temp_at_end_c",
                    "temperature_start_c_raw"):
        assert old_key not in thermal, old_key

    results = report["results"]
    assert results["tokens_generated"] == 2560
    assert results["basis"] == "measured"
    assert results["total_energy_joules"] == round(primary["wall_seconds"] * 80.0, 6)
    assert results["energy_per_token_mj"] == round(
        results["total_energy_joules"] / 2560 * 1000.0, 3)
    fp16_mj = round(baseline["wall_seconds"] * 140.0 / 2560 * 1000.0, 3)
    assert results["fp16_energy_per_token_mj"] == fp16_mj
    assert results["vs_fp16_energy_pct"] == round(
        (results["energy_per_token_mj"] / fp16_mj - 1.0) * 100.0, 1)
    assert results["fp16_cooldown_s"] == 1.0
    assert results["fp16_cooldown_converged"] is True

    trace = report["power_trace"]
    assert trace["format"] == "csv"
    assert trace["columns"] == ["t_s", "power_w"]
    assert trace["l0_revision"] == "1.3-r7"
    assert trace["window_class"] == "decode-only"
    assert "decode-only" in trace["window_note"]
    assert [f["role"] for f in trace["files"]] == ["primary", "fp16_baseline"]
    for entry in trace["files"]:
        assert entry["stream"] == "measure_window"
        assert entry["file"] == pathlib.Path(entry["file"]).name
        raw = (pathlib.Path(tmpdir) / entry["file"]).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
        assert raw.startswith(b"t_s,power_w\n")
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert len(raw) == entry["bytes"]
        lines = raw.decode("utf-8").splitlines()
        assert len(lines) - 1 == entry["samples"]
        assert entry["sample_window"] == {"first_sample": 0,
                                          "last_sample": entry["samples"] - 1}
        rows = [tuple(round(float(x), 3) for x in line.split(","))
                for line in lines[1:]]
        assert abs(cr.trapezoid_joules(rows) - entry["integral"]["value"]) <= 1e-6
        assert entry["integral"]["rule"] == "trapezoid-csv-v1"
    assert trace["files"][0]["integral"]["value"] == results["total_energy_joules"]

    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "v1.1-core", report_dir=pathlib.Path(tmpdir))
    assert verdict == "protocol-conformant" and not violations, (verdict, violations)
    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "dataset-eligible", report_dir=pathlib.Path(tmpdir))
    assert verdict == "dataset-eligible" and not violations, (verdict, violations)

    report_path = pathlib.Path(tmpdir) / "energy.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for profile in ("v1.1-core", "dataset-eligible"):
        proc = subprocess.run(
            [sys.executable, str(VENDOR_VALIDATOR), str(report_path),
             "--schema", str(VENDOR_SCHEMA), "--profile", profile,
             "--json"], capture_output=True, text=True)
        assert proc.returncode == 0, (profile, proc.stdout, proc.stderr)
        payload = json.loads(proc.stdout)
        assert not payload["violations"], (profile, payload["violations"])


def test_corrupt_cache_is_rejected_without_network(tmpdir):
    _write_cache(tmpdir)
    schema_path = pathlib.Path(tmpdir) / "_pinned_mlcube" / "schema" / "energy.schema.json"
    schema_path.write_bytes(b"{}\n")
    original_urlopen = cr.urllib.request.urlopen

    def fail_urlopen(*args, **kwargs):
        raise OSError("offline")

    cr.urllib.request.urlopen = fail_urlopen
    try:
        try:
            cr.load_pinned_validator(tmpdir)
        except RuntimeError as exc:
            assert "pinned energy.schema.json" in str(exc)
        else:
            raise AssertionError("a corrupted cached schema must not be trusted")
    finally:
        cr.urllib.request.urlopen = original_urlopen


def test_fp16_primary_report_validates_both_profiles(tmpdir):
    _write_cache(tmpdir)
    validator_mod, schema = cr.load_pinned_validator(tmpdir)
    for name in ("energy-trace-primary.csv", "energy-trace-fp16_baseline.csv"):
        path = pathlib.Path(tmpdir) / name
        if path.exists():
            path.unlink()
    report, _primary, _baseline, _entries = _report_for(
        tmpdir, "FP16", with_baseline=False)
    results = report["results"]
    assert "fp16_energy_per_token_mj" not in results
    assert "vs_fp16_energy_pct" not in results
    assert report["engine"]["backend"] == "pytorch"
    assert [f["role"] for f in report["power_trace"]["files"]] == ["primary"]
    assert report["thermal"]["arm_order"] == "randomized"
    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "v1.1-core", report_dir=pathlib.Path(tmpdir))
    assert verdict == "protocol-conformant" and not violations, (verdict, violations)
    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "dataset-eligible", report_dir=pathlib.Path(tmpdir))
    assert verdict == "dataset-eligible" and not violations, (verdict, violations)


def test_nf4_without_baseline_is_honestly_flagged(tmpdir):
    _write_cache(tmpdir)
    validator_mod, schema = cr.load_pinned_validator(tmpdir)
    path = pathlib.Path(tmpdir) / "energy-trace-fp16_baseline.csv"
    if path.exists():
        path.unlink()
    report, _primary, _baseline, _entries = _report_for(
        tmpdir, "NF4", with_baseline=False)
    assert report["results"]["fp16_energy_per_token_mj"] is None
    assert report["results"]["vs_fp16_energy_pct"] is None
    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "v1.1-core", report_dir=pathlib.Path(tmpdir))
    assert verdict == "schema-valid", (verdict, violations)
    assert violations, "a quantized measured report without an FP16 baseline must be flagged"
    assert any("FP16" in v or "baseline" in v for v in violations), violations


def test_software_mismatch_is_disclosed_and_still_validates(tmpdir):
    _write_cache(tmpdir)
    validator_mod, schema = cr.load_pinned_validator(tmpdir)
    packages = dict(MATCHING_PACKAGES)
    packages["transformers"] = "4.99.0"
    packages["bitsandbytes"] = "0.45.5"
    software = cr.build_software("3.12.8", packages, "12.1", "550.54.15")
    assert software["matches_reference_pins"] is False
    assert "bitsandbytes 0.45.5 != 0.43.3" in software["differs_from_reference_pins"]
    assert "transformers 4.99.0 != 4.57.6" in software["differs_from_reference_pins"]
    assert all(isinstance(k, str) and isinstance(v, str)
               for k, v in software["reference_pins"].items())
    assert "differs from those pins" in software["comparability_note"]
    report, _primary, _baseline, _entries = _report_for(
        tmpdir, "NF4", True, packages=packages)
    verdict, violations, _ = validator_mod.validate_report(
        report, schema, "v1.1-core", report_dir=pathlib.Path(tmpdir))
    assert verdict == "protocol-conformant" and not violations, (verdict, violations)


def _load_notebook():
    text = NOTEBOOK.read_text(encoding="utf-8").replace("\r\n", "\n")
    return text, json.loads(text)


def _code_cells(nb):
    return ["".join(cell.get("source", [])) for cell in nb["cells"]
            if cell["cell_type"] == "code"]


def test_notebook_is_generated_and_embeds_report_module():
    gen = importlib.import_module("make_colab_notebook")
    text, nb = _load_notebook()
    assert text == gen.render(), "notebook is stale: run python build/make_colab_notebook.py"
    report_src = (BUILD / "colab_report.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    cells = _code_cells(nb)
    assert any(cell.strip("\n") == report_src.strip("\n") for cell in cells), (
        "notebook must embed build/colab_report.py verbatim")
    assert nb["metadata"]["accelerator"] == "GPU"


def test_notebook_code_compiles_and_helpers_work():
    _text, nb = _load_notebook()
    cells = _code_cells(nb)
    for idx, cell in enumerate(cells):
        py = "\n".join(line for line in cell.splitlines()
                       if not line.startswith(("!", "%")))
        compile(py, "<notebook-code-cell-%d>" % idx, "exec")

    engine_src = next(c for c in cells if "class PowerSampler" in c and "def detect_arch" in c)
    ns = {"__name__": "ecocompute_notebook_engine"}
    exec(compile(engine_src, "<engine-cell>", "exec"), ns)

    assert ns["detect_arch"]("NVIDIA A100-SXM4-40GB") == "ampere"
    assert ns["detect_arch"]("Tesla T4") == "turing"
    assert ns["detect_arch"]("NVIDIA GeForce RTX 4090") == "ada"
    assert ns["detect_arch"]("NVIDIA GeForce RTX 5090") == "blackwell"
    assert ns["detect_arch"]("Some Unlisted Card") is None

    class _Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

    fit = ns["_fit_prompt_to_context_length"]
    assert fit(_Tok(), "x", 8) == [1, 2, 3, 1, 2, 3, 1, 2]
    assert fit(_Tok(), "x", 2) == [1, 2]
    assert len(fit(_Tok(), "x", 2048)) == 2048

    class _EmptyTok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": []}

    try:
        fit(_EmptyTok(), "x", 8)
    except ValueError:
        pass
    else:
        raise AssertionError("an empty prompt must be rejected")

    class _FakeTensor:
        def __init__(self, shape, value=None):
            self.shape = tuple(shape)
            self.value = value
            self.device = "cuda:0"

    class _FakeToken:
        def __init__(self, value):
            self.value = value
            self.device = "cuda:0"

    class _FakeLogits:
        def __init__(self, token):
            self._token = token

        def __getitem__(self, key):
            return self

        def argmax(self, dim=-1, keepdim=True):
            return _FakeToken((self._token.value + 1) % 11)

    class _FakeCache:
        def __init__(self, length):
            self.length = length
            self.crop_lengths = []

        def crop(self, length):
            self.crop_lengths.append(length)
            self.length = length

    class _FakeOut:
        def __init__(self, cache, logits):
            self.past_key_values = cache
            self.logits = logits

    class _FakeDecodeModel:
        def __init__(self, cache):
            self.cache = cache
            self.calls = []

        def __call__(self, **kw):
            cache = kw["past_key_values"]
            token = kw["input_ids"]
            mask = kw["attention_mask"]
            pos = kw["position_ids"]
            assert cache is self.cache
            assert mask.shape[1] == cache.length + 1
            assert pos.value == cache.length, (pos.value, cache.length)
            self.calls.append((pos.value, mask.shape[1], token.value))
            cache.length += 1
            return _FakeOut(cache, _FakeLogits(token))

    class _FakeTorch:
        long = "long"

        @staticmethod
        def full(shape, value, dtype=None, device=None):
            return _FakeTensor(shape, value)

        @staticmethod
        def ones(shape, dtype=None, device=None):
            return _FakeTensor(shape)

    prompt_len, tokens, batch = 5, 3, 1
    cache = _FakeCache(prompt_len)
    model = _FakeDecodeModel(cache)
    seed = _FakeToken(0)
    decode = ns["_decode_cached"]
    cache, last, produced = decode(model, cache, seed, prompt_len, tokens, batch, _FakeTorch())
    assert produced == 3 and last.value == 2
    assert cache.length == prompt_len + tokens - 1
    assert model.calls == [(5, 6, 0), (6, 7, 1)]
    model.calls.clear()
    cache, last, produced = decode(model, cache, seed, prompt_len, tokens, batch, _FakeTorch())
    assert produced == 3 and last.value == 2
    assert cache.crop_lengths == [prompt_len, prompt_len]
    assert model.calls == [(5, 6, 0), (6, 7, 1)]

    cache = _FakeCache(5)
    model = _FakeDecodeModel(cache)
    cache, last, produced = decode(
        model, cache, _FakeToken(7), 5, 1, 3, _FakeTorch())
    assert produced == 3 and last.value == 7
    assert model.calls == [] and cache.length == 5

    cache = _FakeCache(4)
    model = _FakeDecodeModel(cache)
    _cache, last, produced = decode(
        model, cache, _FakeToken(9), 4, 0, 4, _FakeTorch())
    assert produced == 0 and last.value == 9 and model.calls == []

    cache = _FakeCache(4)
    model = _FakeDecodeModel(cache)
    _cache, last, produced = decode(
        model, cache, _FakeToken(9), 4, 2, 4, _FakeTorch())
    assert produced == 8 and len(model.calls) == 1
    assert last.value == (9 + 1) % 11

    class _PrefillModel:
        def __call__(self, **kw):
            assert kw["use_cache"] is True
            p_cache.length = kw["input_ids"].shape[1]
            return _FakeOut(p_cache, _FakeLogits(_FakeToken(4)))

    p_cache = _FakeCache(0)
    out_cache, seed = ns["_prefill_for_decode"](
        _PrefillModel(), _FakeTensor((1, 6)), _FakeTensor((1, 6)))
    assert out_cache.length == 6 and seed.value == 5

    legacy_cache = _FakeCache(9)
    same = ns["_crop_past_key_values"](legacy_cache, 5)
    assert same is legacy_cache and legacy_cache.crop_lengths == [5]

    class _LegacyTensor:
        ndim = 4

        def __init__(self, length):
            self.length = length

        def __getitem__(self, idx):
            return _LegacyTensor(idx[2].stop)

    legacy = (("k", "v"), (_LegacyTensor(9), _LegacyTensor(9)))
    cropped = ns["_crop_past_key_values"](legacy, 4)
    assert cropped[0] == ("k", "v")
    assert cropped[1][0].length == 4 and cropped[1][1].length == 4

    try:
        ns["_crop_past_key_values"]({"length": 9}, 4)
    except TypeError as exc:
        assert "unsupported KV cache type" in str(exc)
    else:
        raise AssertionError("an unknown KV cache type must raise TypeError")

    fake_pynvml = types.ModuleType("pynvml")
    fake_pynvml.NVML_TEMPERATURE_GPU = 0
    fake_pynvml.nvmlDeviceGetPowerUsage = lambda handle: 80000
    fake_pynvml.nvmlDeviceGetTemperature = lambda handle, sensor: 41.0
    saved = sys.modules.get("pynvml")
    sys.modules["pynvml"] = fake_pynvml
    try:
        sampler = ns["PowerSampler"]("gpu0", hz=50)
        sampler.samples = [(0.0, 80.0), (0.02, 82.0), (0.04, 82.0)]
        assert abs(sampler.energy_joules() - (81.0 * 0.02 + 82.0 * 0.02)) < 1e-12
        assert abs(sampler.avg_watts() - (80.0 + 82.0 + 82.0) / 3.0) < 1e-12
        assert abs(sampler.achieved_hz() - 50.0) < 1e-9
        assert abs(sampler.nvml_update_hz() - 25.0) < 1e-9
    finally:
        if saved is None:
            sys.modules.pop("pynvml", None)
        else:
            sys.modules["pynvml"] = saved

    assert "next_due += self.period" in engine_src
    assert "time.monotonic() - self.t0" in engine_src
    assert "self._stop_evt.wait(delay)" in engine_src
    assert "time.time()" not in engine_src


def test_notebook_discloses_protocol_and_gates_write_on_validation():
    _text, nb = _load_notebook()
    cells = _code_cells(nb)
    joined = "\n".join(cells)
    for token in (
        "schema-1.4-r14", "PINNED_SCHEMA_SHA256", "PINNED_VALIDATOR_SHA256",
        "r12-and-earlier container/quickstart",
        "validate_report", "load_pinned_validator", "_decode_cached",
        "_prefill_for_decode", "_crop_past_key_values",
        "_fit_prompt_to_context_length", "CONTEXT_LENGTH = 2048",
        '"decoding": "greedy"', '"mode": "cold"', "arm_order_seed",
        "time.monotonic", "sample_rate_hz_requested", "energy.json was NOT written",
    ):
        assert token in joined, token
    for forbidden in (
        "same NVML measurement", "same NVML sampling", "container's schema",
        "same energy.json", "same stack as the container", "same measurement as the container",
        "immutable", "gpu_temp_at_start_c", "gpu_temp_at_end_c", "warmup_iterations",
        "sample_rate_hz_achieved", "time.sleep(self.period)",
    ):
        assert forbidden not in joined, forbidden

    step5 = next(c for c in cells
                 if "load_pinned_validator(OUT_DIR)" in c and "json.dump(report" in c)
    gate_idx = step5.index('if core_verdict == "schema-invalid":')
    write_idx = step5.index("with open(report_path")
    assert gate_idx < write_idx
    gate = step5[gate_idx:write_idx]
    assert "raise RuntimeError" in gate and "energy.json was NOT written" in gate
    assert step5.index("validate_report") < gate_idx
    assert step5.index("load_pinned_validator(OUT_DIR)") < gate_idx


def test_idle_reference_is_taken_with_cuda_context_active():
    _text, nb = _load_notebook()
    cells = _code_cells(nb)
    step4 = next(c for c in cells if "IDLE_WATTS, IDLE_TEMP_C = measure_idle_reference(_handle)" in c)
    ctx_idx = step4.index('torch.zeros(1, device="cuda")')
    ref_idx = step4.index("measure_idle_reference(_handle)")
    assert ctx_idx < ref_idx
    assert "torch.cuda.synchronize()" in step4[ctx_idx:ref_idx]
    assert "time.sleep(" in step4[ctx_idx:ref_idx]
    engine_src = next(c for c in cells if "def measure_idle_reference" in c)
    assert "context already active" in engine_src


def test_colab_links_are_pinned_and_current_copy_has_no_immutable_claim():
    skip_dirs = {".git", "node_modules", "vendor", "__pycache__"}
    # verbatim upstream snapshot mirrored to Hugging Face (see check_notebook_pin)
    skip_prefixes = ("hf/dataset/metadata/",)
    links = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in {".html", ".md", ".json", ".ipynb"}:
            continue
        if path.relative_to(ROOT).as_posix().startswith(skip_prefixes):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "ecocompute-measure.ipynb" not in text:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if "ecocompute-measure.ipynb" in line and "/blob/" in line:
                links.append((path.relative_to(ROOT).as_posix(), lineno, line))
                assert "blob/main/notebooks/ecocompute-measure.ipynb" not in line, (
                    f"{path.relative_to(ROOT)}:{lineno} points at the mutable main branch")
                assert "blob/master/notebooks/ecocompute-measure.ipynb" not in line, (
                    f"{path.relative_to(ROOT)}:{lineno} points at the mutable master branch")
                assert f"blob/{NOTEBOOK_TAG}/notebooks/ecocompute-measure.ipynb" in line, (
                    f"{path.relative_to(ROOT)}:{lineno} is not pinned to {NOTEBOOK_TAG}")
    assert len(links) >= 5, len(links)

    current_facing = [
        "index.html", "404.html", "container/index.html", "contribute/index.html",
        "method/index.html", "measured/index.html", "replications/index.html",
        "zh/index.html", "run.sh", "spec/ecocompute-protocol-v1.1.md",
        "spec/ecocompute-protocol-v1.2.md",
    ]
    for rel in current_facing:
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for phrase in ("same nvml measurement", "same nvml sampling",
                       "same energy.json", "same measurement that produced",
                       "same stack as the container", "immutable release",
                       "immutable, checksummed", "pinned, immutable"):
            assert phrase not in text, (rel, phrase)
        if rel != "spec/ecocompute-protocol-v1.1.md":
            assert "immutable" not in text, rel


def main():
    checks = [
        test_pinned_files_and_urls,
        test_offline_pinned_cache_and_nf4_report_validate,
        test_corrupt_cache_is_rejected_without_network,
        test_fp16_primary_report_validates_both_profiles,
        test_nf4_without_baseline_is_honestly_flagged,
        test_software_mismatch_is_disclosed_and_still_validates,
        test_notebook_is_generated_and_embeds_report_module,
        test_notebook_code_compiles_and_helpers_work,
        test_notebook_discloses_protocol_and_gates_write_on_validation,
        test_colab_links_are_pinned_and_current_copy_has_no_immutable_claim,
        test_idle_reference_is_taken_with_cuda_context_active,
    ]
    failures = []
    for check in checks:
        tmpdir = tempfile.mkdtemp(prefix="ecocompute-colab-")
        try:
            if check.__code__.co_argcount:
                check(tmpdir)
            else:
                check()
        except Exception as exc:
            failures.append((check.__name__, exc))
            print("FAIL: %s: %s" % (check.__name__, exc), file=sys.stderr)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    if failures:
        return 1
    print("colab notebook tests: %d checks passed (pinned r14 validation, "
          "decode-only helpers, pinned links, no container-equivalence/immutable claims)"
          % len(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
