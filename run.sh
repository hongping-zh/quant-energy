#!/usr/bin/env bash
# EcoCompute one-liner wrapper — secure stub
#
# This file is a thin stub that downloads the real run.sh from a pinned,
# immutable GitHub release, verifies its checksum, then executes it.
#
# Security model:
#   - The actual logic lives in release run-v6 (immutable, cannot be changed)
#   - This stub always downloads from that pinned release URL
#   - Checksum verification prevents tampering
#   - The container image defaults to the immutable r12 digest (ECOCOMPUTE_IMAGE
#     overrides it) and native mode to the r12 tag (ECOCOMPUTE_REF overrides it)
#   - Release preparation note: schema-1.5-r13 is prepared, but this stub keeps
#     the published run-v6 wrapper, its checksum, the r12 image digest and the
#     r12 ref until the r13 image is built and the release assets are published.
#     Update RELEASE_URL, CHECKSUM, ECOCOMPUTE_IMAGE and ECOCOMPUTE_REF together.
#   - DNS hijack of quantenergy.tech cannot change what executes
#
# Audit this stub: it's ~20 lines below. The real run.sh is at:
#   https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/run-v6
set -euo pipefail

RELEASE_URL="https://github.com/hongping-zh/ecocompute-mlcube/releases/download/run-v6"
CHECKSUM="f0d9b78ebafe9edd8a528c0c034d0ec42d64fcccb357854ee1ec94221f2e99ab"

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

echo "EcoCompute one-liner: downloading pinned run.sh from release run-v6 ..."
curl -fsSL -o "$TMPDIR/run.sh" "$RELEASE_URL/run.sh" || {
  echo "[error] failed to download run.sh from $RELEASE_URL" >&2
  exit 1
}

echo "Verifying checksum ..."
ACTUAL=$(sha256sum "$TMPDIR/run.sh" | cut -d' ' -f1)
if [ "$ACTUAL" != "$CHECKSUM" ]; then
  echo "[error] checksum mismatch!" >&2
  echo "  expected: $CHECKSUM" >&2
  echo "  actual:   $ACTUAL" >&2
  echo "  This should not happen. The release may have been tampered with." >&2
  exit 1
fi

# Default to the immutable image digest and release tag this site pins.
# A caller-supplied ECOCOMPUTE_IMAGE or ECOCOMPUTE_REF still wins.
export ECOCOMPUTE_IMAGE="${ECOCOMPUTE_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e}"
export ECOCOMPUTE_REF="${ECOCOMPUTE_REF:-schema-1.4-r12}"

echo "Checksum OK. Executing run.sh with your arguments: $*"
echo ""

exec bash "$TMPDIR/run.sh" "$@"
