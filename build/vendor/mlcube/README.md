# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
`ecocompute-mlcube`. `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Current pins:

- `schema/energy.schema.json` — release `schema-1.3-r11`, unchanged content
  (`8546a9690d3141d621c7a806713600e78a2b3574d18f0e77893ae8f5c94a2471`).
- `tools/validate.py` — post-r11 `main` commit `0c215ed`, which adds the
  built-in stdlib schema checker (covers `pattern`, `minLength`, `allOf` and
  refuses unknown assertion keywords) so validation works even when
  `jsonschema` is not installed, as in the production image
  (`ecd0d62b8918cd5b758659044c492cb14511f1af221cd60446809baa275ed5fe`).
  The r11 validator blob (`cf4110ae…`) had the same protocol checks but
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
