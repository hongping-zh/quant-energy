# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
`ecocompute-mlcube`. `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Current pins:

- `schema/energy.schema.json` — release `schema-1.4-r14`, content
  (`026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408`).
  Schema 1.4 adds the `ecocompute-energy/1.4` version tag (1.3 reports stay
  valid), types `sample_rate_hz` as a fractional achieved rate, and gates the
  r12–r14 validator rules; r14 adds the additive
  `measurement.window_class` enum (`decode-only` | `legacy-generation-window`)
  and the optional top-level `protocol_version` string (pattern
  `^ecocompute-protocol/[0-9]+\.[0-9]+$`).
- `tools/validate.py` — release `schema-1.4-r14`, commit `eb59786`
  (`db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f`). It
  keeps the built-in stdlib schema checker (covers `pattern`, `minLength`,
  `allOf` and refuses unknown assertion keywords, so validation works even
  when `jsonschema` is not installed, as in the production image) and the
  basis-relabel boundary, and keeps the r12/r13 checks: a verifiable full-L0
  measure-window sidecar per required arm (§4.7.2), sidecar digest/byte
  checks in `dataset-eligible`, power/throughput consistency (§4.7.9),
  thermal-peak sanity (§4.6.5), `engine.model_format` vs precision label
  (§4.3.2), quality-block arithmetic/provenance (§4.5.5), the strict
  §4.1.2 achieved sample-rate floor (`>= 10 Hz`, no 5% tolerance) and
  stdlib-schema-checker parity. r14 requires `measurement.window_class` on
  every measured report (missing fails closed; prose in `window_note` never
  classifies a report) and requires a measured `decode-only` report to
  declare `protocol_version` `ecocompute-protocol/1.2` or later (§4.4.5:
  missing or older is a protocol violation, a malformed value is
  schema-invalid, legacy v1.1 reports may omit the field).

Historical pins: r13 (`schema-1.4-r13`, commit `98c0ae0`) shipped schema
`094bec1555f559ada7979bc0a47b0752388f74a237876d4156d0f07f632c7d0f` and
validator `e45dc4fb27cac67dfc268571835d6893c25547f326f46818c193befc78955eac`;
it predated `window_class` and `protocol_version` (accepts them as additive
properties) and its container measured decode-only with an off-by-one decode
loop.

Update procedure: take the schema from the release tag and the validator from
the commit being shipped (release tag for a pinned release, `main` for
post-release fixes):

    git -C <ecocompute-mlcube checkout> show schema-1.4-rNN:schema/energy.schema.json \
        > build/vendor/mlcube/schema/energy.schema.json
    git -C <ecocompute-mlcube checkout> show <commit>:tools/validate.py \
        > build/vendor/mlcube/tools/validate.py

then rerun `python3 build/check_measurement_pr.py --base origin/main` and
record the new pins in this file.

The vendored validator prefers `jsonschema` when installed (measured by the
measurement-check workflow; `pip install jsonschema` locally) and falls back
to the built-in stdlib checker when it is not.
