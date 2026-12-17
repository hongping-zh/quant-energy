# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
`ecocompute-mlcube`. `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Current pins:

- `schema/energy.schema.json` — release `schema-1.4-r13` (schema unchanged
  from r12), content
  (`094bec1555f559ada7979bc0a47b0752388f74a237876d4156d0f07f632c7d0f`).
  Schema 1.4 adds the `ecocompute-energy/1.4` version tag (1.3 reports stay
  valid), types `sample_rate_hz` as a fractional achieved rate, and gates the
  r12/r13 validator rules.
- `tools/validate.py` — release `schema-1.4-r13`, commit `98c0ae0`
  (`e45dc4fb27cac67dfc268571835d6893c25547f326f46818c193befc78955eac`). It
  keeps the built-in stdlib schema checker (covers `pattern`, `minLength`,
  `allOf` and refuses unknown assertion keywords, so validation works even
  when `jsonschema` is not installed, as in the production image) and the
  basis-relabel boundary, and keeps the r12 checks: a verifiable full-L0
  measure-window sidecar per required arm (§4.7.2), sidecar digest/byte
  checks in `dataset-eligible`, power/throughput consistency (§4.7.9),
  thermal-peak sanity (§4.6.5), `engine.model_format` vs precision label
  (§4.3.2), and quality-block arithmetic/provenance (§4.5.5). r13 moves
  the validator blob from r12's `df5b2d55…` by enforcing the §4.1.2
  achieved sample-rate floor strictly (`>= 10 Hz`, no 5% tolerance; the 10.0
  floor replaces `10.0 * 0.95`) and adding parity tests for the stdlib schema
  checker. The r11 validator blob (`cf4110ae…`) had the earlier protocol
  checks but could not run without `jsonschema`.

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
