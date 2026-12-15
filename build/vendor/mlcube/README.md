# Vendored EcoCompute report validator

`tools/validate.py` and `schema/energy.schema.json` are copied verbatim from
the `ecocompute-mlcube` release `schema-1.3-r11` (the same files the release's
`SHA256SUMS.all` pins). `build/check_measurement_pr.py` uses them to validate
incoming replication reports, so a PR is graded by the same checker the
project tells its contributors to run.

Update procedure: take the two files from the release tag, not from a working
tree:

    git -C <ecocompute-mlcube checkout> show schema-1.3-rNN:tools/validate.py \
        > build/vendor/mlcube/tools/validate.py
    git -C <ecocompute-mlcube checkout> show schema-1.3-rNN:schema/energy.schema.json \
        > build/vendor/mlcube/schema/energy.schema.json

then rerun `python3 build/check_measurement_pr.py --base origin/main` and
record the new release in this file.

The vendored validator needs `jsonschema` (installed by the measurement-check
workflow; `pip install jsonschema` locally).
