#!/usr/bin/env bash
# EcoCompute one-liner wrapper — secure stub
#
# This file is a thin stub that downloads the real run.sh from a pinned,
# immutable GitHub release, verifies its checksum, then executes it.
#
# Security model:
#   - The actual logic lives in release run-v5 (immutable, cannot be changed)
#   - This stub always downloads from that pinned release URL
#   - Checksum verification prevents tampering
#   - The container image defaults to the immutable r11 digest (ECOCOMPUTE_IMAGE
#     overrides it); the release asset itself still defaults to the mutable tag
#   - DNS hijack of quantenergy.tech cannot change what executes
#
# Audit this stub: it's ~20 lines below. The real run.sh is at:
#   https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/run-v5
set -euo pipefail

RELEASE_URL="https://github.com/hongping-zh/ecocompute-mlcube/releases/download/run-v5"
CHECKSUM="1742ced23da7bfff8aae80a4f5bc45b6623aa82605eba8b636e699d37fccd7d1"

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

echo "EcoCompute one-liner: downloading pinned run.sh from release run-v5 ..."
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

# Default to the immutable image digest this site pins; the published run-v5
# wrapper predates the r11 pin and otherwise lets quickstart.sh fall back to
# its mutable tag. A caller-supplied ECOCOMPUTE_IMAGE still wins.
export ECOCOMPUTE_IMAGE="${ECOCOMPUTE_IMAGE:-ghcr.io/hongping-zh/ecocompute-mlcube@sha256:8827c6021dd36f66286ae515cc88b088546d4bbc44e59066cf1c360db8b03ded}"

echo "Checksum OK. Executing run.sh with your arguments: $*"
echo ""

exec bash "$TMPDIR/run.sh" "$@"
