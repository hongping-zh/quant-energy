#!/usr/bin/env python3
"""Generate notebooks/ecocompute-measure.ipynb.

The notebook is a no-Docker, free-Colab-T4 path to a Protocol v1.2 decode-only
measurement. It is an independent re-implementation for Colab (not the MLCube
container image), validates against the pinned schema-1.4-r14 schema and
validator before writing energy.json, and embeds build/colab_report.py so the
report builder is reviewable and testable as plain Python.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = pathlib.Path(__file__).resolve().parent
CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


md(r"""
# EcoCompute: measure LLM inference energy on your GPU

**No Docker, ~20–35 minutes, a free Colab T4 is enough.**

This notebook is an independent re-implementation of the
[EcoCompute Measurement Protocol v1.2](https://quantenergy.tech/spec/ecocompute-protocol-v1.2.html) **decode-only**
measurement for Colab. It tiles or truncates the prompt to `context_length` (2048 tokens
by default, clamped to the model's maximum positions), prefills that prompt **once per arm
outside the power-sampler window**, then measures 10 iterations of 256 greedy decode tokens
from the cached KV prefix. It measures a quantized model and its own FP16 baseline, in
randomized order with a forced cooldown before each arm, and reports `vs_fp16_energy_pct` —
the change in decode energy per token.

| | |
|---|---|
| **What you need** | A Colab runtime with a GPU (Runtime → Change runtime type → T4) |
| **Time** | ~20–35 min for both arms on a ≤3B model |
| **Output** | `ecocompute-out/energy.json` (`ecocompute-energy/1.4`), its L0 sidecar CSVs, and text you can paste into an issue |
| **Validation** | Checked before write against the pinned `schema-1.4-r14` schema and validator (`tools/validate.py`) |
| **Method** | NVML GPU-package power sampling, batch 1, 2048-token prompt prefilled once, 256-token cached decode × 10 iterations, 2 warmup |

**Read this before you trust the number it prints:**

- Power here is **GPU-package telemetry**, not wall AC. It excludes CPU, RAM, PSU losses and cooling.
- Energy is the **trapezoidal integral of sampled power**. In our
  [45-run RTX 4090 rerun](https://doi.org/10.5281/zenodo.22295184), the GPU's hardware
  energy counter read on average **14.9% higher** (range 2.5–31.8%) than integrating the same
  traces. Treat these figures as accurate to roughly that order, not to three digits.
- The reported energy is **decode-only**: the prompt prefill happens once per arm before the
  power sampler starts and is excluded from the integral, along with model load,
  quantization and warm-up. The window is disclosed in `measurement.window_note` and in the
  machine-readable `measurement.window_class: "decode-only"` (Protocol v1.2 §4.4).
- One pass through this notebook is **n=1**. The optional last cell repeats both arms 5×.
- This is **not a certified benchmark result** and not an MLPerf result.
- **This is not the container image.** The notebook records the Colab stack it actually ran
  on and compares it with the published pins (`matches_reference_pins` / `differs_from_reference_pins`);
  it does not claim the container's image, dependency set or binary identity.

> **Why does this exist?** The [EcoCompute dataset](https://doi.org/10.5281/zenodo.24709376)
> shows quantization does *not* always save energy — the sign flips with model size, GPU
> architecture and runtime. This notebook is how you check that on a GPU we do not have.

**Comparability with the published curves.** The published v1.1.0 anchors and the
r12-and-earlier container/quickstart assets are legacy **generation-window** runs (the
prompt was re-prefilled inside every measured iteration), while the `schema-1.4-r14`
container and quickstart assets measure decode-only like this notebook and declare
`measurement.window_class: "decode-only"` and `protocol_version: "ecocompute-protocol/1.2"`.
The r13 container and quickstart assets also measured decode-only, but their decode loop
was off by one and their reports predate both fields (unclassified under Protocol v1.2).
A 2048-token decode-only run is a **separate comparability class** from those legacy
anchors until reference curves are refreshed under this protocol, so treat the overlay
comparison as directional and class-aware (see
[the comparability note](https://quantenergy.tech/contribute/#comparability)).
""")

md(r"""
## Step 1 · Install dependencies

Run once, ~1–2 minutes. Colab's image already ships a CUDA-enabled torch; this cell keeps
it instead of force-reinstalling an older cu121 wheel (that pin has no wheels on current
Python 3.13 images). `transformers` is pinned to the reference version (`4.57.6`): newer
majors changed `DynamicCache.crop()`, which breaks the decode loop in warm-up.

The notebook is an independent Colab implementation, not the container image: the stack it
actually gets is recorded in `software.packages` and compared with the published pins, so a
different torch/bitsandbytes/transformers version shows up as
`matches_reference_pins: false` instead of being hidden. If a different torch is
preinstalled on your runtime it is kept, and the report records whichever stack it got.
""")

code(r"""
# Keep Colab's preinstalled CUDA-enabled torch: the old cu121 pin has no wheels for
# Python 3.13 images. transformers is pinned because 5.x changed DynamicCache.crop().
!pip install torch torchvision --quiet
!pip install transformers==4.57.6 bitsandbytes accelerate pynvml sentencepiece --quiet

import torch

print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print(
        "\nNo CUDA GPU is visible. In Colab choose Runtime -> Change runtime type -> T4 GPU,\n"
        "  restart the runtime, then re-run this cell before continuing to Step 2."
    )

import pynvml

pynvml.nvmlInit()
_h = pynvml.nvmlDeviceGetHandleByIndex(0)
_name = pynvml.nvmlDeviceGetName(_h)
if isinstance(_name, bytes):
    _name = _name.decode()
try:
    _mw = pynvml.nvmlDeviceGetPowerUsage(_h)
    print(f"GPU: {_name} — NVML power telemetry OK ({_mw / 1000:.1f} W idle)")
except Exception as exc:
    print(f"GPU: {_name} — NVML power telemetry NOT available: {exc}")
    print("  This GPU cannot produce measured energy figures. Try a different runtime.")
pynvml.nvmlShutdown()
""")

md(r"""
## Step 2 · Choose model and precision

Edit the variables, then run the cell. It refuses to start if the model will not fit,
rather than letting you wait ten minutes for an out-of-memory error.

`CONTEXT_LENGTH = 2048` is the decode-only protocol's prompt length: the prompt is tiled or
truncated to that many tokens (clamped to the model's maximum positions) and prefilled once
per arm outside the sampler window. Leave it at 2048 for the core protocol class.

`vs_fp16_energy_pct` requires **both** arms, so the FP16 baseline has to fit as well. That is
the real constraint on a 16 GB T4 — a 7B model loads fine in NF4 but its FP16 baseline does not:

| Precision | Quantized arm alone | With the FP16 baseline (needed for `vs_fp16`) |
|---|---|---|
| `NF4` | up to ~7B | **up to ~3B** |
| `INT8` | up to ~7B | **up to ~3B** |
| `FP16` | up to ~3B | n/a (it *is* the baseline) |

To measure a 7B model on a T4 anyway, set `RUN_FP16_BASELINE = False`. You then get an
energy-per-token figure with no `vs_fp16` — still useful, but it is not a comparison, and the
validator will report the missing same-session FP16 baseline (the report stays schema-valid).
""")

code(r'''
# ─────────────────────────────────────────────────────────────
#  EDIT THESE, then run this cell
# ─────────────────────────────────────────────────────────────

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"   # any HuggingFace causal-LM id
PRECISION = "NF4"                                   # NF4 | INT8 | FP16
CONTEXT_LENGTH = 2048                               # prompt tokens prefilled once per arm

RUN_FP16_BASELINE = True    # False = quantized arm only, no vs_fp16
PARAMS_B_OVERRIDE = None    # set a float if the parameter count is not in the model name

# ─────────────────────────────────────────────────────────────

import re

import pynvml

assert PRECISION in ("NF4", "INT8", "FP16"), f"Invalid precision: {PRECISION}"
assert isinstance(CONTEXT_LENGTH, int) and CONTEXT_LENGTH > 0, "CONTEXT_LENGTH must be a positive integer"

if PARAMS_B_OVERRIDE is not None:
    PARAMS_B = float(PARAMS_B_OVERRIDE)
else:
    _m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", MODEL_NAME.rsplit("/", 1)[-1])
    if _m is None:
        raise ValueError(
            f"Cannot read a parameter count out of {MODEL_NAME!r} "
            "(names like 'Phi-3-mini' do not contain one).\n"
            "Set PARAMS_B_OVERRIDE above — e.g. PARAMS_B_OVERRIDE = 3.8 — and re-run.\n"
            "Guessing here would put a wrong model size into the dataset."
        )
    PARAMS_B = float(_m.group(1))

# ── Will it fit? ──
_BYTES_PER_PARAM = {"FP16": 2.0, "INT8": 1.0, "NF4": 0.55}
_RUNTIME_OVERHEAD_GB = 1.5   # CUDA context, activations, 2048-token prompt + decode KV cache at batch 1


def _need_gb(precision):
    return PARAMS_B * _BYTES_PER_PARAM[precision] * 1.05 + _RUNTIME_OVERHEAD_GB


pynvml.nvmlInit()
_mem = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
pynvml.nvmlShutdown()
VRAM_GB = _mem.total / 1e9

_arms = [PRECISION] + (["FP16"] if RUN_FP16_BASELINE and PRECISION != "FP16" else [])
print(f"Config: {MODEL_NAME} ({PARAMS_B}B) + {PRECISION}, context_length={CONTEXT_LENGTH}")
print(f"GPU memory: {VRAM_GB:.1f} GB total")
for _arm in _arms:
    print(f"  {_arm:<5s} needs about {_need_gb(_arm):.1f} GB")

_too_big = [a for a in _arms if _need_gb(a) > VRAM_GB * 0.95]
if _too_big:
    _hint = (
        "Set RUN_FP16_BASELINE = False to measure the quantized arm only (no vs_fp16),\n"
        "or pick a smaller model."
        if _too_big == ["FP16"]
        else "Pick a smaller model, or a runtime with more GPU memory."
    )
    raise MemoryError(
        f"{' and '.join(_too_big)} will not fit in {VRAM_GB:.1f} GB.\n{_hint}"
    )
print("\nFits. Run Step 3 (engine), Step 3b (report builder) and Step 4 (measurement) in order.")
''')

md(r"""
## Step 3 · Measurement engine

An independent Colab adaptation of the decode-only measurement in
[ecocompute-mlcube/entrypoint.py](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/entrypoint.py)
(CC BY 4.0), not a copy of the container image:

- the prompt is tiled or truncated to `context_length`, prefilled **once per arm outside the
  sampler window**, and each of the 10 iterations decodes exactly 256 greedy tokens from the
  cached KV prefix (the cache is rewound to the prompt length between iterations);
- `PowerSampler` paces against absolute **monotonic** deadlines instead of sleeping after
  each read, timestamps on a monotonic clock, and quantizes samples to the exact `%.3f`
  values the sidecar CSV carries;
- it records the sampling rate it *actually* achieved rather than the one it asked for, and
  waits for the GPU to return to idle before each arm.

Run it, no edits.
""")

code(r'''
# ── EcoCompute measurement engine (Colab decode-only adaptation, CC BY 4.0) ──

import gc
import re
import sys
import threading
import time

# ── Architecture detection ──

ARCH_PATTERNS = [
    (r"\b(b100|b200|gb\d{3}|rtx\s*50\d0)\b", "blackwell"),
    (r"\b(h100|h200|h800|gh200)\b", "hopper"),
    (r"\b(l4|l40s?|ada)\b|\brtx\s*(40\d0|(?:2000|4000|5000|6000)\s*ada)\b", "ada"),
    (r"\b(a100|a800|a10g?|a16|a2|a30|a40)\b|\brtx\s*(a\d{4}|30\d0)\b", "ampere"),
    (r"\b(t4|t400|t600|t1000)\b|\b(quadro|titan)\s*rtx\b|\brtx\s*20\d0\b", "turing"),
    (r"\bv100\b|\btitan\s*v\b", "volta"),
]


def detect_arch(gpu_name):
    if not gpu_name:
        return None
    s = re.sub(r"[-_]+", " ", str(gpu_name).lower())
    s = re.sub(r"\b(nvidia|geforce|tesla)\b", " ", s)
    for pattern, arch in ARCH_PATTERNS:
        if re.search(pattern, s):
            return arch
    return None


# ── PowerSampler: NVML power sampling in a background thread ──


class PowerSampler(threading.Thread):
    """Samples GPU power via NVML at a fixed rate; integrates energy (trapezoid).

    Paces against absolute deadlines on a monotonic clock so a read's own
    duration cannot stretch the period, and timestamps are rounded to the
    %.3f the sidecar CSV writes so in-memory and CSV re-derivations agree.
    """

    def __init__(self, handle, hz=100, give_up_after=5):
        super().__init__(daemon=True)
        self._pynvml = sys.modules["pynvml"]
        self.handle = handle
        self.requested_hz = hz
        self.period = 1.0 / hz
        self.t0 = time.monotonic()
        self.samples = []          # (t_seconds, watts)
        self.temps = []            # degrees C, empty on cards that do not report it
        self.dropped = 0
        self.give_up_after = give_up_after
        self.error = None
        self._stop_evt = threading.Event()

    def run(self):
        consecutive = 0
        next_due = time.monotonic()
        while not self._stop_evt.is_set():
            try:
                mw = self._pynvml.nvmlDeviceGetPowerUsage(self.handle)
                t = round(time.monotonic() - self.t0, 3)
                self.samples.append((t, mw / 1000.0))
                try:
                    self.temps.append(float(self._pynvml.nvmlDeviceGetTemperature(
                        self.handle, self._pynvml.NVML_TEMPERATURE_GPU)))
                except Exception:
                    pass
                consecutive = 0
            except Exception as exc:
                self.dropped += 1
                consecutive += 1
                if self.give_up_after and consecutive >= self.give_up_after:
                    if self.samples:
                        self.error = (
                            "NVML power telemetry failed mid-measurement: %d consecutive "
                            "reads failed after %d samples (%d dropped). Integrating the "
                            "truncated stream would underestimate the window, so this run "
                            "is not a measurement. Last NVML error: %s"
                            % (consecutive, len(self.samples), self.dropped, exc)
                        )
                    else:
                        self.error = f"NVML power telemetry unavailable: {exc}"
                    break
            next_due += self.period
            delay = next_due - time.monotonic()
            if delay > 0:
                if self._stop_evt.wait(delay):
                    break
            elif -delay >= self.period:
                next_due = time.monotonic()

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2.0)

    def _span(self):
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) >= 2 else 0.0

    def energy_joules(self):
        j = 0.0
        for (t1, w1), (t2, w2) in zip(self.samples, self.samples[1:]):
            j += (w1 + w2) / 2.0 * (t2 - t1)
        return j

    def avg_watts(self):
        return sum(w for _, w in self.samples) / len(self.samples) if self.samples else 0.0

    def achieved_hz(self):
        """Samples actually taken per second over this arm's sampler timestamps."""
        span = self._span()
        return (len(self.samples) - 1) / span if span > 0 else 0.0

    def nvml_update_hz(self):
        """How often the reading actually changed — an upper bound on the integral's
        time resolution no matter how fast we poll."""
        span = self._span()
        if span <= 0:
            return 0.0
        changes = sum(1 for (_, a), (_, b) in zip(self.samples, self.samples[1:]) if a != b)
        return changes / span


# ── Cooldown: return to idle before measuring, instead of assuming a fixed sleep is enough ──


def read_power_temp(handle):
    pynvml = sys.modules["pynvml"]
    watts = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    try:
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        temp = None
    return watts, temp


def cooldown(handle, idle_watts, idle_temp_c, max_wait_s=240, poll_s=2.0,
             watt_margin=6.0, temp_margin=5.0, verbose=True):
    """Wait until power and temperature come back near the idle reference.

    Returns a record of what happened, including whether it actually converged — a fixed
    sleep does not, and the difference belongs in the report rather than in a footnote.
    """
    t0 = time.monotonic()
    initial_watts, initial_temp = read_power_temp(handle)
    watts, temp = initial_watts, initial_temp
    while time.monotonic() - t0 < max_wait_s:
        watts, temp = read_power_temp(handle)
        power_ok = watts <= idle_watts + watt_margin
        temp_ok = idle_temp_c is None or temp is None or temp <= idle_temp_c + temp_margin
        if power_ok and temp_ok:
            break
        time.sleep(poll_s)
    waited = time.monotonic() - t0
    converged = watts <= idle_watts + watt_margin and (
        idle_temp_c is None or temp is None or temp <= idle_temp_c + temp_margin
    )
    if verbose:
        state = "idle" if converged else "NOT back to idle (timed out)"
        print(f"  cooldown {waited:.0f}s -> {watts:.1f} W, {temp if temp is not None else '?'} C [{state}]")
    return {
        "waited_seconds": round(waited, 1),
        "start_watts": round(initial_watts, 1),
        "start_temp_c": initial_temp,
        "end_watts": round(watts, 1),
        "end_temp_c": temp,
        "converged": bool(converged),
        "target_watts": round(idle_watts + watt_margin, 1),
        "target_temp_c": None if idle_temp_c is None else idle_temp_c + temp_margin,
    }


def measure_idle_reference(handle, seconds=15):
    """Idle power/temperature with the CUDA context already active, before any model loads.

    Importing torch does not create a CUDA context, but loading the model does, and the
    context alone lifts the card's idle floor (T4: ~27 W / 5000 MHz memory clock against
    ~10 W / 405 MHz before the context exists — issue #50). The Step 4 cell creates the
    context and lets it settle first, so the reference is the state every post-arm cooldown
    is compared with.
    """
    watts, temps = [], []
    for _ in range(int(seconds / 0.5)):
        w, t = read_power_temp(handle)
        watts.append(w)
        if t is not None:
            temps.append(t)
        time.sleep(0.5)
    return min(watts), (min(temps) if temps else None)


# ── Quantization config ──


def _quant_config(precision):
    import torch
    from transformers import BitsAndBytesConfig

    if precision == "NF4":
        return BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    if precision == "INT8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


# ── Decode-only loop: prefill once, then decode from the cached KV prefix ──


_FIT_TEXT = "Explain in detail how large language models work."


def _fit_prompt_to_context_length(tok, text, context_length):
    """Tokenize text, then tile/truncate the ids to exactly context_length tokens."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("tokenizer produced no tokens for the measurement prompt")
    reps = (context_length + len(ids) - 1) // len(ids)
    return (ids * reps)[:context_length]


def _crop_past_key_values(cache, length):
    """Truncate a KV cache to its first length positions.

    Any cache type without crop() that is not a legacy tuple is unsupported:
    failing loudly is safer than decoding from an unrewound cache.
    """
    if cache is None:
        return cache
    crop = getattr(cache, "crop", None)
    if callable(crop):
        crop(length)
        return cache
    if isinstance(cache, tuple):
        cropped = []
        for layer in cache:
            if isinstance(layer, (tuple, list)):
                cropped.append(tuple(
                    t[:, :, :length, :] if getattr(t, "ndim", None) == 4 else t
                    for t in layer))
            else:
                cropped.append(layer)
        return tuple(cropped)
    raise TypeError(
        "unsupported KV cache type for cropping: %s" % type(cache).__name__)


def _prefill_for_decode(model, input_ids, attention_mask):
    """Prefill the prompt once and return (kv_cache, first-greedy-token seed)."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    cache = getattr(out, "past_key_values", None)
    if cache is None:
        raise RuntimeError("model did not return a KV cache (use_cache=True)")
    seed = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, seed


def _decode_cached(model, cache, seed_token, prompt_len, tokens, batch_size, torch):
    """Generate exactly tokens greedy tokens per sequence from a cached prompt.

    The prefill's greedy argmax is the first generated token, so only
    tokens - 1 further forward passes are needed. Rewinds the cache to
    prompt_len first so every measured iteration decodes the same tokens
    from the same prefill state. Returns (cache, last_token, tokens_generated).
    """
    cache = _crop_past_key_values(cache, prompt_len)
    next_token = seed_token
    steps = max(int(tokens) - 1, 0)
    for step in range(steps):
        position_ids = torch.full(
            (batch_size, 1), prompt_len + step, dtype=torch.long,
            device=next_token.device)
        attention_mask = torch.ones(
            (batch_size, prompt_len + step + 1), dtype=torch.long,
            device=next_token.device)
        out = model(input_ids=next_token, attention_mask=attention_mask,
                    position_ids=position_ids, past_key_values=cache,
                    use_cache=True)
        cache = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return cache, next_token, max(int(tokens), 0) * int(batch_size)


# ── Software version collection ──


def _pkg_version(name):
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:
        return None


def collect_software():
    versions = {
        name: _pkg_version(name)
        for name in ("torch", "transformers", "bitsandbytes", "accelerate", "nvidia-ml-py", "sentencepiece")
    }
    torch_cuda = None
    try:
        import torch

        torch_cuda = torch.version.cuda
    except Exception:
        pass
    driver = None
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            drv = pynvml.nvmlSystemGetDriverVersion()
            driver = drv.decode() if isinstance(drv, bytes) else str(drv)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    import platform

    return build_software(platform.python_version(), versions, torch_cuda, driver)


# ── Core measurement function ──


def measure_once(model_name, precision, idle_watts, idle_temp_c, context_length=2048,
                 batch_size=1, tokens=256, iterations=10, warmup=2, hz=100):
    """Cool down, load, quantize, prefill once, warm up, then measure decode energy.

    The prompt is prefilled once outside the power-sampler window; each measured
    iteration decodes exactly `tokens` greedy tokens from the cached KV prefix.
    """
    import pynvml
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode()
        pynvml.nvmlDeviceGetPowerUsage(handle)  # fail fast if there is no telemetry
    except Exception as exc:
        pynvml.nvmlShutdown()
        raise RuntimeError(f"NVML power telemetry not available: {exc}") from exc

    model = None
    sampler = None
    try:
        cool = cooldown(handle, idle_watts, idle_temp_c)
        _, temp_at_start = read_power_temp(handle)

        print(f"  loading {model_name} ({precision})...")
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        kwargs = {"torch_dtype": torch.float16, "device_map": "cuda"}
        qc = _quant_config(precision)
        if qc is not None:
            kwargs["quantization_config"] = qc
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()

        requested_context_length = int(context_length)
        effective_context_length = requested_context_length
        max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if isinstance(max_pos, int) and max_pos > 0 and effective_context_length > max_pos:
            print(f"  context_length={requested_context_length} exceeds the model's maximum "
                  f"({max_pos}); clamping to {max_pos}")
            effective_context_length = max_pos

        ids = _fit_prompt_to_context_length(tok, _FIT_TEXT, effective_context_length)
        input_ids = torch.tensor([ids] * batch_size, dtype=torch.long).to("cuda")
        attention_mask = torch.ones_like(input_ids)
        prompt_len = int(input_ids.shape[1])

        print(f"  prefilling {prompt_len}-token prompt once (outside the sampler window)...")
        with torch.no_grad():
            cache, seed_token = _prefill_for_decode(model, input_ids, attention_mask)
            print(f"  warming up ({warmup} cached decode runs)...")
            for _ in range(warmup):
                cache, _, _ = _decode_cached(
                    model, cache, seed_token, prompt_len, tokens, batch_size, torch)
            _crop_past_key_values(cache, prompt_len)
        torch.cuda.synchronize()
        _, temp_after_warmup = read_power_temp(handle)

        print(f"  measuring ({iterations} decode iterations x {tokens} tokens from cached "
              f"prefix, {hz} Hz requested)...")
        sampler = PowerSampler(handle, hz=hz)
        sampler.start()
        t0 = time.monotonic()
        total_new = 0
        with torch.no_grad():
            for i in range(iterations):
                cache, _, new_tokens = _decode_cached(
                    model, cache, seed_token, prompt_len, tokens, batch_size, torch)
                total_new += new_tokens
                if sampler.error:
                    break
                if (i + 1) % 5 == 0:
                    print(f"    iteration {i + 1}/{iterations}")
        torch.cuda.synchronize()
        wall = round(time.monotonic() - t0, 3)
        sampler.stop()

        if sampler.error or len(sampler.samples) < 2:
            raise RuntimeError(sampler.error or "NVML returned too few power samples")
        if total_new != tokens * iterations:
            raise RuntimeError(
                f"decode loop generated {total_new} tokens, expected {tokens * iterations}; "
                "an incomplete loop cannot be reported as a decode-only measurement")
        if wall <= 0:
            raise RuntimeError("measurement window has non-positive wall time")

        temp_end = read_power_temp(handle)[1]
        peak_readings = [v for v in (temp_at_start, temp_after_warmup, temp_end)
                         if v is not None]
        peak_readings.extend(sampler.temps)
        temp_peak = max(peak_readings) if peak_readings else None
        if temp_at_start is not None and temp_end is not None and temp_peak is not None:
            thermal_basis = "measured"
            t_start, t_end, t_peak = float(temp_at_start), float(temp_end), float(temp_peak)
        else:
            thermal_basis = "unavailable"
            t_start = t_end = t_peak = None

        thermal = {
            "mode": "cold",
            "basis": thermal_basis,
            "warmup_runs": warmup,
            "cooldown_s": round(float(cool["waited_seconds"]), 1),
            "cooldown_converged": bool(cool["converged"]),
            "temperature_start_c": t_start,
            "temperature_steady_c": None,
            "temperature_end_c": t_end,
            "temperature_peak_c": t_peak,
            "steady_state_reached": False,
            "note": (
                "cold mode: enforced cooldown to idle before load, fixed warmup from a "
                "cold card, no steady-state plateau verified (steady_state_reached: false); "
                "compare energy only within a thermal mode."
            ),
        }
        return {
            "gpu_name": gpu_name,
            "precision": precision,
            "context_length": effective_context_length,
            "requested_context_length": requested_context_length,
            "prompt_tokens": prompt_len,
            "tokens_generated": total_new,
            "samples": list(sampler.samples),
            "wall_seconds": wall,
            "dropped_samples": sampler.dropped,
            "n_samples": len(sampler.samples),
            "sample_rate_hz_requested": sampler.requested_hz,
            "nvml_update_hz_effective": round(sampler.nvml_update_hz(), 1),
            "cooldown_before_run": cool,
            "thermal": thermal,
        }
    finally:
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


print("Measurement engine ready.")
''')

md(r"""
## Step 3b · Report builder and pinned validator

This cell is an embedded copy of `build/colab_report.py` from the site repository. It
builds the schema-1.4 report (`ecocompute-energy/1.4`), writes the L0 sidecar descriptors,
and downloads + hash-verifies the pinned `schema-1.4-r14` schema and `tools/validate.py`
before the report is validated and written. Run it, no edits.
""")

code((BUILD / "colab_report.py").read_text(encoding="utf-8").replace("\r\n", "\n"))

md(r"""
## Step 4 · Run the measurement

Two arms — your precision and its FP16 baseline — in **randomized order**, each preceded by a
cooldown that waits for the card to come back to idle. The seed used to draw the order and
the sequence it produced are recorded in the report's thermal note. Order and thermal state
are the two things that quietly bias a back-to-back comparison; we published a
[whole post](https://quantenergy.tech/blog/rerunning-a-number-you-do-not-trust.html) about
getting them wrong the first time; a notebook that repeated that mistake would not be worth
publishing.

The idle reference is taken with the CUDA context already active: a one-element tensor is
allocated and the context settles for 30 s before the 15 s reference sample. The context
alone lifts the card's idle floor (on a T4 about 27 W / 5000 MHz memory clock, against
~10 W / 405 MHz before the context exists — issue #50), so a reference sampled before the
context exists would sit below every post-arm state and the second cooldown could never
converge. The same context-active reference is what the A800 replication wrapper used.

Each arm prefills the 2048-token prompt once outside the sampler window and measures 10
iterations × 256 decode tokens from the cached KV prefix. ~20–35 min on a ≤3B model; most of
it is cooldown and the model download.
""")

code(r'''
# ── Run both arms in randomized order ──

import random
import time

import pynvml

pynvml.nvmlInit()
_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
_gpu_name = pynvml.nvmlDeviceGetName(_handle)
if isinstance(_gpu_name, bytes):
    _gpu_name = _gpu_name.decode()
_gpu_arch = detect_arch(_gpu_name)

print(f"GPU: {_gpu_name} (arch: {_gpu_arch or 'unknown'})")
print(f"Model: {MODEL_NAME} ({PARAMS_B}B) + {PRECISION}, context_length={CONTEXT_LENGTH} (decode-only)")
# Take the idle reference with the CUDA context already active: importing torch does not
# create a context, but loading the model does, and the context alone lifts the card's idle
# floor (T4: ~27 W / 5000 MHz memory clock against ~10 W / 405 MHz before the context
# exists — issue #50). Create the context, let it settle, then sample the reference.
import torch

_ctx = torch.zeros(1, device="cuda")
torch.cuda.synchronize()
print("CUDA context created; letting the context-active idle settle (30 s)...")
time.sleep(30)
print("Measuring idle reference (15 s, do not run anything else)...")
IDLE_WATTS, IDLE_TEMP_C = measure_idle_reference(_handle)
pynvml.nvmlShutdown()
print(f"Idle: {IDLE_WATTS:.1f} W, {IDLE_TEMP_C if IDLE_TEMP_C is not None else '?'} C")
print("=" * 62)

ARMS = [PRECISION]
if RUN_FP16_BASELINE and PRECISION != "FP16":
    ARMS.append("FP16")
ARM_ORDER_SEED = random.SystemRandom().randrange(2 ** 32)
random.Random(ARM_ORDER_SEED).shuffle(ARMS)
print(f"Randomized arm order (seed {ARM_ORDER_SEED}): {' then '.join(ARMS)}")

results = {}
for _i, _arm in enumerate(ARMS, 1):
    print(f"\n[{_i}/{len(ARMS)}] {_arm}")
    _t = time.time()
    try:
        results[_arm] = measure_once(
            MODEL_NAME, _arm, IDLE_WATTS, IDLE_TEMP_C, context_length=CONTEXT_LENGTH)
        _r = results[_arm]
        _m = arm_metrics(_r)
        print(
            f"  done in {time.time() - _t:.0f}s — {_m['energy_per_token_mj']:.3f} mJ/token, "
            f"{_m['avg_power_watts']:.1f} W avg, {_m['throughput_tokens_per_s']:.1f} tok/s, "
            f"sampling {_m['sample_rate_achieved_hz']:.1f} Hz achieved"
        )
    except Exception as exc:
        print(f"  {_arm} failed: {exc}")

quant_result = results.get(PRECISION)
fp16_result = results.get("FP16") if PRECISION != "FP16" else None
if quant_result is None:
    raise RuntimeError(f"The {PRECISION} arm did not produce a measurement; nothing to report.")
if PRECISION != "FP16" and fp16_result is None:
    print("\nNo FP16 baseline result -> vs_fp16_energy_pct will be null. The report stays "
          "schema-valid but the validator will flag the missing baseline; it is not "
          "protocol-conformant and not a comparison.")

vs_fp16 = None
if fp16_result is not None:
    _qm = arm_metrics(quant_result)
    _fm = arm_metrics(fp16_result)
    vs_fp16 = round((_qm["energy_per_token_mj"] / _fm["energy_per_token_mj"] - 1.0) * 100.0, 1)

print("\n" + "=" * 62)
print("MEASUREMENT COMPLETE")
print("=" * 62)
''')

md(r"""
## Step 5 · Results, validation and submission

Builds `ecocompute-out/energy.json` (`ecocompute-energy/1.4`) and its L0 sidecars, validates
them against the pinned `schema-1.4-r14` schema and validator, and only then writes
`energy.json`. It also prints text you can paste into an issue on
[ecocompute-mlcube](https://github.com/hongping-zh/ecocompute-mlcube/issues/new).

Submissions are read by hand before anything is added to the published dataset, and some are
not added at all — a run whose cooldown did not converge, whose validator verdict is not
protocol-conformant, or whose achieved sampling rate is far below the request tells us more
as a bug report than as a data point. Posting one does not put it on the site automatically.
""")

code(r'''
# ── Validate, display, write energy.json, print submission text ──

import json
import os
import pathlib
import platform

OUT_DIR = pathlib.Path("ecocompute-out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

trace_entries = [
    write_trace_sidecar(
        OUT_DIR, "primary", "energy-trace-primary.csv", quant_result, precision=PRECISION)
]
if fp16_result is not None:
    trace_entries.append(
        write_trace_sidecar(
            OUT_DIR, "fp16_baseline", "energy-trace-fp16_baseline.csv",
            fp16_result, precision="FP16"))

software = collect_software()
report = build_report(
    primary=quant_result,
    baseline=fp16_result,
    gpu_name=_gpu_name,
    gpu_arch=_gpu_arch,
    host=platform.platform(),
    model_name=MODEL_NAME,
    params_b=PARAMS_B,
    params_b_source="PARAMS_B_OVERRIDE" if PARAMS_B_OVERRIDE is not None else "parsed-from-model-name",
    requested_context_length=CONTEXT_LENGTH,
    arm_order=list(ARMS),
    arm_order_seed=ARM_ORDER_SEED,
    idle_watts=IDLE_WATTS,
    idle_temp_c=IDLE_TEMP_C,
    software=software,
    trace_entries=trace_entries,
)

# ── Validate against the pinned schema-1.4-r14 schema + tools/validate.py ──

validator_mod, pinned_schema = load_pinned_validator(OUT_DIR)
core_verdict, core_violations, _ = validator_mod.validate_report(
    report, pinned_schema, "v1.1-core", report_dir=OUT_DIR)
elig_verdict, elig_violations, elig_notes = validator_mod.validate_report(
    report, pinned_schema, "dataset-eligible", report_dir=OUT_DIR)

print("Validation against pinned schema-1.4-r14 schema + tools/validate.py:")
print(f"  v1.1-core:        {core_verdict}")
for _v in core_violations:
    print("    " + _v.replace("\n", "\n    "))
print(f"  dataset-eligible: {elig_verdict}")
for _v in elig_violations:
    print("    " + _v.replace("\n", "\n    "))
if core_verdict == "schema-invalid":
    raise RuntimeError(
        "report is schema-invalid against the pinned schema-1.4-r14 schema; "
        "energy.json was NOT written:\n" + core_violations[0])
if core_verdict != "protocol-conformant":
    print("  WARNING: schema-valid but not protocol-conformant (see violations above). "
          "The report is written as an honest record; submissions with violations are "
          "reviewed as bug reports, not dataset points.")
if elig_verdict != "dataset-eligible":
    print("  Note: not dataset-eligible yet (see violations/notes above).")

_q = report["results"]
_res = report["results"]


def _row(label, value):
    print(f"  {label:<16s} {value}")


print("\nECOCOMPUTE MEASUREMENT RESULT")
print("-" * 62)
_row("GPU", f"{_gpu_name} ({_gpu_arch or 'unknown'})")
_row("Model", f"{MODEL_NAME} ({PARAMS_B}B)")
_row("Precision", PRECISION)
_row("Context", f"{report['workload']['context_length']} tokens (requested {CONTEXT_LENGTH})")
_row("Window", "decode-only (prompt prefilled once outside sampler)")
_row("Energy/token", f"{_res['energy_per_token_mj']:.3f} mJ/token")
_row("Avg power", f"{_res['avg_power_watts']:.1f} W")
_row("Throughput", f"{_res['throughput_tokens_per_s']:.1f} tok/s")
if _res.get("vs_fp16_energy_pct") is not None:
    _vs = _res["vs_fp16_energy_pct"]
    _row("vs FP16", f"{_vs:+.1f}%  ({'penalty' if _vs > 0 else 'saving' if _vs < 0 else 'neutral'})")
else:
    _row("vs FP16", "n/a (no baseline in this session)")
_row("Arm order", f"{' then '.join(ARMS)} (seed {ARM_ORDER_SEED})")
_row("Sampling", f"{report['measurement']['sample_rate_hz']:.1f} Hz achieved of "
                 f"{report['measurement']['sample_rate_hz_requested']} Hz requested")
_row("Validation", f"{core_verdict} / {elig_verdict}")
print("-" * 62)
print("  GPU package power, not wall AC. Decode-only window. n=1. Not a certified benchmark result.")
if not quant_result["cooldown_before_run"]["converged"]:
    print("  WARNING: the GPU had not returned to idle before the primary arm — treat it as suspect.")
if fp16_result is not None and not fp16_result["cooldown_before_run"]["converged"]:
    print("  WARNING: the GPU had not returned to idle before the FP16 baseline arm.")
if report["measurement"]["sample_rate_hz"] < 10:
    print("  WARNING: achieved sample_rate_hz is below the 10 Hz protocol minimum.")

# energy.json is written only after validation; the L0 sidecars are already in OUT_DIR
# because the validator checks their digests, byte counts and integrals in place.
report_path = OUT_DIR / "energy.json"
with open(report_path, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(report, fh, indent=2)
    fh.write("\n")
print(f"\nSaved: {report_path} (+ {len(trace_entries)} L0 sidecar CSV(s) in {OUT_DIR})")

# ── Overlay link: the point is encoded in the URL, nothing is uploaded ──

vs_fp16 = _res.get("vs_fp16_energy_pct")
if vs_fp16 is not None:
    import base64

    _sw_pkgs = (report["software"].get("packages") or {})
    _payload = {
        "N": PARAMS_B,
        "e": vs_fp16,
        "a": _gpu_arch or "unknown",
        "p": PRECISION,
        "b": "measured",
        "m": MODEL_NAME,
        "g": _gpu_name,
        "s": "Colab notebook, n=1",
        # Stack identity: the site only compares magnitude on the curve's own
        # fit stack; everything else is direction-only.
        "bnb": _sw_pkgs.get("bitsandbytes") or "",
        "torch": _sw_pkgs.get("torch") or "",
    }
    _b64 = base64.urlsafe_b64encode(json.dumps(_payload, separators=(",", ":")).encode()).decode().rstrip("=")
    print(f"Overlay your point on the curve: https://quantenergy.tech/?tab=run&overlay={_b64}")

# ── Submission text ──

vs_line = (f"| vs FP16 | {vs_fp16:+.1f}% |" if vs_fp16 is not None
           else "| vs FP16 | n/a (no baseline) |")
cool_ok = all(r["cooldown_before_run"]["converged"] for r in results.values())
sidecar_lines = "\n".join(
    f"- `{fe['file']}` ({fe['role']}, {fe['samples']} samples, "
    f"sha256 `{fe['sha256'][:16]}…`, integral {fe['integral']['value']:.6f} J)"
    for fe in trace_entries)
pin_line = ("matches the published reference pins"
            if report["software"].get("matches_reference_pins")
            else "DIFFERS from the published reference pins: "
                 + "; ".join(report["software"].get("differs_from_reference_pins") or []))

submission = f"""## EcoCompute measurement (community contribution, Colab notebook)

**GPU**: {_gpu_name} ({_gpu_arch or 'unknown'})
**Model**: {MODEL_NAME} ({PARAMS_B}B)
**Precision**: {PRECISION}
**Context**: {report['workload']['context_length']} tokens (requested {CONTEXT_LENGTH})

### Results
| Metric | Value |
|--------|-------|
| Energy/token | {_res['energy_per_token_mj']:.3f} mJ/token |
| Avg power | {_res['avg_power_watts']:.1f} W |
| Throughput | {_res['throughput_tokens_per_s']:.1f} tok/s |
{vs_line}

### Method
- NVML GPU-package power sampling, trapezoidal integration (`trapezoid-csv-v1`)
- Decode-only window: prompt tiled/truncated to {report['workload']['context_length']} tokens and prefilled once per arm outside the sampler; 10 iterations x 256 greedy decode tokens from the cached KV prefix (prefill/load/quantization/warmup excluded from energy)
- {report['measurement']['sample_rate_hz']:.1f} Hz ACHIEVED (requested {report['measurement']['sample_rate_hz_requested']} Hz; fixed-deadline monotonic sampler)
- Batch 1, 256 tokens/run x 10 iterations = {report['results']['tokens_generated']} tokens, 2 warmup runs
- Arm order this session: {' then '.join(ARMS)} (randomized, seed {ARM_ORDER_SEED}), cooldown to idle before each arm: {'converged' if cool_ok else 'DID NOT converge'}
- Validation (pinned schema-1.4-r14 schema + tools/validate.py): v1.1-core -> {core_verdict}; dataset-eligible -> {elig_verdict}
- n=1 unless the repeat cell was used

### Evidence (L0 sidecars next to energy.json)
{sidecar_lines}

### Software
- Python {report['software']['python']}
- torch {report['software']['packages'].get('torch', '?')} CUDA {report['software'].get('torch_cuda', '?')}
- transformers {report['software']['packages'].get('transformers', '?')}
- bitsandbytes {report['software']['packages'].get('bitsandbytes', '?')}
- NVIDIA driver {report['software'].get('nvidia_driver', '?')}
- Reference pins: {pin_line}

### Caveats
- GPU-package telemetry, **not** wall AC / whole-system power.
- Energy is integrated from sampled power; on RTX 4090 the hardware energy counter read
  ~14.9% higher than the integral of the same traces. No counter cross-check here.
- Decode-only 2048-token runs are a separate comparability class from the published legacy
  generation-window anchors/curves (which re-prefilled each iteration) until those curves
  are refreshed; see https://quantenergy.tech/contribute/#comparability
- Single observation. Not a certified benchmark result, not an MLPerf result.

<details>
<summary>energy.json</summary>

```json
{json.dumps(report, indent=2)}
```
</details>
"""

print("\n" + "=" * 62)
print("Copy the text below into an issue (it is reviewed by hand, not auto-published):")
print("  https://github.com/hongping-zh/ecocompute-mlcube/issues/new")
print("=" * 62)
print(submission)
''')

md(r"""
## Optional · Repeat 5× for a repeatability figure

n=1 has no error bar. This cell repeats **both arms** five times — the order redrawn each
time (from a recorded seed), cooldown before every arm, the same 2048-token decode-only
window — and reports the CV of each arm and the spread of `vs_fp16_energy_pct` across the
five paired comparisons. Repeating only the quantized arm would tell you nothing about the
comparison, which is the number people quote.

**Time**: roughly 5× Step 4, so ~2–3 hours on a ≤3B model. Colab will disconnect a free
runtime that it thinks is idle — leave the tab open. Results are written to
`ecocompute-out/energy-repeats.json` as they come in.
""")

code(r'''
# ── Optional: n=5 paired repeats ──

import json
import os
import random
import statistics

N_REPEATS = 5
REPEAT_SEED = random.SystemRandom().randrange(2 ** 32)
rng = random.Random(REPEAT_SEED)
print(f"Repeat seed: {REPEAT_SEED}")

arms = [PRECISION] + (["FP16"] if RUN_FP16_BASELINE and PRECISION != "FP16" else [])
repeats = []

for rep in range(1, N_REPEATS + 1):
    order = list(arms)
    rng.shuffle(order)
    print(f"\n--- repeat {rep}/{N_REPEATS} — order (seed {REPEAT_SEED}): {' then '.join(order)} ---")
    rec = {"repeat": rep, "arm_order": list(order), "arms": {}}
    for arm in order:
        try:
            r = measure_once(
                MODEL_NAME, arm, IDLE_WATTS, IDLE_TEMP_C, context_length=CONTEXT_LENGTH)
            rec["arms"][arm] = r
            m = arm_metrics(r)
            print(f"  {arm}: {m['energy_per_token_mj']:.3f} mJ/token | "
                  f"{m['avg_power_watts']:.1f} W | {m['throughput_tokens_per_s']:.1f} tok/s")
        except Exception as exc:
            print(f"  {arm} failed: {exc}")
    if PRECISION in rec["arms"] and "FP16" in rec["arms"]:
        q_m = arm_metrics(rec["arms"][PRECISION])["energy_per_token_mj"]
        b_m = arm_metrics(rec["arms"]["FP16"])["energy_per_token_mj"]
        rec["vs_fp16_energy_pct"] = round((q_m - b_m) / b_m * 100.0, 1)
        print(f"  vs FP16 this repeat: {rec['vs_fp16_energy_pct']:+.1f}%")
    repeats.append(rec)
    os.makedirs("ecocompute-out", exist_ok=True)
    with open("ecocompute-out/energy-repeats.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"model": MODEL_NAME, "params_b": PARAMS_B, "precision": PRECISION,
                   "context_length": CONTEXT_LENGTH, "gpu": _gpu_name,
                   "schema_version": SCHEMA_VERSION, "repeat_seed": REPEAT_SEED,
                   "repeats": repeats}, fh, indent=2)
        fh.write("\n")


def _summarize(label, values):
    if len(values) < 2:
        print(f"{label}: only {len(values)} value(s), no statistics")
        return
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    cv = sd / mean * 100 if mean else float("inf")
    print(f"{label}: {mean:.3f} +/- {sd:.3f} (CV {cv:.2f}%)  n={len(values)}  {[round(v, 3) for v in values]}")


print("\n" + "=" * 62)
for arm in arms:
    _summarize(f"{arm} energy/token (mJ)",
               [arm_metrics(r["arms"][arm])["energy_per_token_mj"]
                for r in repeats if arm in r["arms"]])

deltas = [r["vs_fp16_energy_pct"] for r in repeats if "vs_fp16_energy_pct" in r]
if len(deltas) >= 2:
    mean_d, sd_d = statistics.mean(deltas), statistics.stdev(deltas)
    print(f"vs_fp16_energy_pct: {mean_d:+.1f}% +/- {sd_d:.1f} pp over {len(deltas)} paired repeats  {deltas}")
    print(
        "\nThis spread is run-to-run scatter under this protocol. It is not a confidence\n"
        "interval on the effect: five repeats on one GPU in one session cannot separate\n"
        "the effect from anything that drifted over the session."
    )
print("Saved: ecocompute-out/energy-repeats.json")
''')

NB = {
    "cells": CELLS,
    "metadata": {
        "colab": {"provenance": [], "name": "EcoCompute - Measure LLM Inference Energy", "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU",
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}


def render():
    return json.dumps(NB, indent=1, ensure_ascii=False) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = ROOT / "notebooks" / "ecocompute-measure.ipynb"
    text = render()
    if "--check" in argv:
        # H2 (review 2026-12-16; r14 2026-12-17): the generated notebook must
        # stay pinned to the current release's schema/validator and state its
        # decode-only window; a template edit that drops either must fail even
        # if the notebook was regenerated.
        required = (
            "schema-1.4-r14", "load_pinned_validator", "decode-only",
            "pinned schema-1.4-r14", "r12-and-earlier container/quickstart",
        )
        missing = [m for m in required if m not in text]
        if missing:
            print("FAIL: notebook template lost H2 marker(s): %s" % ", ".join(missing))
            return 1
        if "blob/main/notebooks/ecocompute-measure.ipynb" in text:
            print("FAIL: notebook links must not point at the mutable main branch")
            return 1
        if not out.is_file():
            print(f"missing {out}")
            return 1
        existing = out.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != text:
            print(f"stale {out}: run python build/make_colab_notebook.py")
            return 1
        print(f"ok {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
