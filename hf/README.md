# hf/ — Hugging Face mirror sources

GitHub is the single source of truth for the EcoCompute dataset. The Hugging
Face dataset and the static demo Space are mirrors, pushed by
`.github/workflows/hf-sync.yml` on every push to `main` that touches this tree
or any of its sources (once the `HF_TOKEN` repository secret is set).

| Local folder | Hugging Face repo |
|---|---|
| `hf/dataset/` | `hongpingzhang/ecocompute-energy-efficiency` (dataset card + mirrored files) |
| `hf/space/` | `hongpingzhang/ecocompute-energy-demo` (static Space, `sdk: static`) |

## Hand-maintained here

- `hf/dataset/README.md` — the dataset card (YAML viewer configs for the Dataset Viewer).
- `hf/dataset/metadata/` — session metadata mirrored from the paper repo
  (`hongping-zh/ecocompute-dynamic-eval`, `metadata/`), including the
  batch-size experiment figure.
- `hf/space/README.md`, `hf/space/index.html` — the Space config and its
  self-contained chart page (data embedded, no external requests).

## Derived — do not edit by hand

`python3 build/make_hf_dataset.py` refreshes these copies from their sources;
`python3 build/make_hf_dataset.py --check` (run in CI) fails when they drift:

| File under `hf/dataset/` | Source |
|---|---|
| `measured.csv` | `data/measured.csv` |
| `curves.json` | `curves.json` |
| `replications.csv` | `replications/replications.json` (rendered; `window_class` absent/null means `legacy-generation-window`) |
| `assets/rtx5090-crossover-moved.png` | `assets/rtx5090-crossover-moved.png` |

The same check verifies that the card's relative links resolve, that every
quantenergy.tech link in the card and the Space carries its UTM tags
(`utm_source=huggingface`, `utm_medium=dataset_card` / `space`), that
`metadata/` is complete and free of git-lfs pointer stubs, and that the Space
page's embedded `DATA` equals `data/measured.csv` and the page stays
self-contained.

## Files on Hugging Face that are not managed here

The dataset repo keeps a root `LICENSE` (CC BY 4.0), `.gitattributes` and the
root `2026-08-23-gkgoing-rtx3050ti-tinyllama-nf4.energy.json`, which are not
produced from this folder; the sync never touches them. The Space template's
default `style.css` is removed by the sync (`delete_patterns`).

## One-time setup

Create a fine-grained Hugging Face token with write access to the two repos
above and store it as the `HF_TOKEN` repository secret
(Settings -> Secrets and variables -> Actions). Until it is set, the sync
workflow exits 0 without touching Hugging Face.
