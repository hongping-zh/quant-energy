#!/usr/bin/env bash
# EcoCompute one-liner wrapper — secure stub
#
# This file is a thin stub that downloads the real run.sh from a tag-pinned
# GitHub release, verifies it against the SHA-256 hard-coded below, then executes it.
#
# Security model:
#   - The actual logic lives in release run-v6 (tag-pinned). The SHA-256 below is
#     the anchor: release assets have been re-uploaded before (recorded in the
#     release notes), and a same-release checksum cannot detect a publisher
#     replacing both files.
#   - This stub always downloads from that fixed release URL
#   - Checksum verification detects transfer damage and unexpected asset changes
#   - The container image defaults to the pinned r12 digest (ECOCOMPUTE_IMAGE
#     overrides it) and native mode to the r12 tag (ECOCOMPUTE_REF overrides it)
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

# Default to the pinned image digest and release tag this site pins.
# A caller-supplied ECOCOMPUTE_IMAGE or ECOCOMPUTE_REF still wins.
export ECOCOMPUTE_IMAGE="${ECOCOMPUTE_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@sha256:b8b1e8571e59343a9b503fa26ccc1bdd58c4c8d0e19210b6cb0e35724de91f3e}"
export ECOCOMPUTE_REF="${ECOCOMPUTE_REF:-schema-1.4-r12}"

echo "Checksum OK. Executing run.sh with your arguments: $*"
echo ""

exec bash "$TMPDIR/run.sh" "$@"
