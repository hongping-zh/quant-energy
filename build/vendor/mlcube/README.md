# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
`ecocompute-mlcube`. `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Current pins (release preparation for `schema-1.5-r13`):

- `schema/energy.schema.json` — release `schema-1.5-r13`, unchanged content
  (`08b46e5549bde33cf23feaca05638d52f0053c255d91dc91ebe9a8ec0ac1c94e`).
  Schema 1.5 adds the `ecocompute-energy/1.5` version tag (1.2–1.4 reports
  stay valid), adds the optional `measurement.integration` and
  `results.n_sessions`/`n_cards` fields, and gates the new measured-report
  requirements to 1.5: explicit `engine` (`name`/`version`/`model_format`),
  positive `workload.params_b`, non-empty `measurement.window_note`,
  `software.matches_reference_pins`, `results.dropped_samples` and, when an
  FP16 baseline is claimed, `results.fp16_dropped_samples`.
- `tools/validate.py` — release `schema-1.5-r13`, commit `d6dfcb3`
  (`d7c186228271a4df84cad92585440c19f3d1ebbc38e54e5ef5a208248bdb9bb9`). It
  keeps the built-in stdlib schema checker (now covering draft-07
  `exclusiveMinimum`; covers `pattern`, `minLength`, `allOf` and refuses
  unknown assertion keywords, so validation works even when `jsonschema` is
  not installed, as in the production image) and the r12 rules: a verifiable
  full-L0 measure-window sidecar per required arm (§4.7.2), sidecar
  digest/byte checks in `dataset-eligible`, power/throughput consistency
  (§4.7.9), thermal-peak sanity (§4.6.5), `engine.model_format` vs precision
  label (§4.3.2), and quality-block arithmetic/provenance (§4.5.5). The r13
  validator adds the explicit measured contract (D1–D5/D11): a report is
  measured only when `basis == "measured"` AND
  `measurement_source == "direct-nvml"`, and non-measured reports stop at the
  §4.1.4 provenance violation instead of cascading measured-only failures (R0
  schema-valid, R1 protocol-conformant measured-only); dropped-sample counts
  are checked with no threshold and compared only with same-role
  `stream == "measure_window"` sidecars, never the `whole_run` tracer;
  non-transformers engines must carry their own `name`/`version`/
  `model_format` plus non-empty `software.packages` and are rejected by
  `dataset-eligible`; new measured MUSTs are gated to schema 1.5 so older
  1.2–1.4 reports keep their version's rules; and `dataset-eligible` is not
  a Level C certificate (the `environment` block is future schema; n counts
  are dataset-level). The r11 validator blob (`cf4110ae…`) had the earlier
  protocol checks but could not run without `jsonschema`.

Update procedure: take the schema from the release tag and the validator from
the commit being shipped (release tag for a pinned release, `main` for
post-release fixes):

    git -C <ecocompute-mlcube checkout> show schema-1.5-rNN:schema/energy.schema.json \
        > build/vendor/mlcube/schema/energy.schema.json
    git -C <ecocompute-mlcube checkout> show <commit>:tools/validate.py \
        > build/vendor/mlcube/tools/validate.py

then rerun `python3 build/check_measurement_pr.py --base origin/main` and
record the new pins in this file.

The vendored validator prefers `jsonschema` when installed (measured by the
measurement-check workflow; `pip install jsonschema` locally) and falls back
to the built-in stdlib checker when it is not.
