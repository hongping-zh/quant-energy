# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
`ecocompute-mlcube`. `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Current pins:

- `schema/energy.schema.json` — release `schema-1.3-r11`, unchanged content
  (`8546a9690d3141d621c7a806713600e78a2b3574d18f0e77893ae8f5c94a2471`).
- `tools/validate.py` — post-r11 `main` commit `f5bd3aa` (built on
  `0c215ed`), which includes the built-in stdlib schema checker (covers
  `pattern`, `minLength`, `allOf` and refuses unknown assertion keywords, so
  validation works even when `jsonschema` is not installed, as in the
  production image) and closes the basis-relabel bypass: measured provenance
  is two-way, protocol conformance is reserved for measured reports, and the
  4.2 / 4.7.7 checks stay on regardless of the declared `basis` label
  (`ceb800a7418060d63272db02b849c38866ccbf96546147266f24bea9b41c48da`).
  The r11 validator blob (`cf4110ae…`) had the earlier protocol checks but
  could not run without `jsonschema`.

Update procedure: take the schema from the release tag and the validator from
the commit being shipped (release tag for a pinned release, `main` for
post-release fixes):

    git -C <ecocompute-mlcube checkout> show schema-1.3-rNN:schema/energy.schema.json \
        > build/vendor/mlcube/schema/energy.schema.json
    git -C <ecocompute-mlcube checkout> show <commit>:tools/validate.py \
        > build/vendor/mlcube/tools/validate.py

then rerun `python3 build/check_measurement_pr.py --base origin/main` and
record the new pins in this file.

The vendored validator prefers `jsonschema` when installed (measured by the
measurement-check workflow; `pip install jsonschema` locally) and falls back
to the built-in stdlib checker when it is not.
