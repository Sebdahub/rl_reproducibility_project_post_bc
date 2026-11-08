#!/usr/bin/env bash
# Set up a fresh RenkuLab session for this project.
#
# Usage (from the repository root):
#   bash scripts/setup_renku.sh
#
# Safe to run more than once: steps that are already done are checked and skipped.
#
# Part 1 (this file, done): external DPPO checkout at the pinned commit + our one-line patch.
# Part 2 (TODO):            Python packages, once the exact package list is agreed.
set -euo pipefail

# --- Pinned versions ---------------------------------------------------------
DPPO_URL="https://github.com/irom-princeton/dppo.git"
DPPO_COMMIT="cc7234ad7ff39a8f32de3af903606723a16f0648"   # upstream main as of Feb 2025
DPPO_DIR="external/dppo"
PATCH="patches/dppo_diffusion_forward.patch"
PATCHED_FILE="model/diffusion/diffusion.py"
# Git fingerprints of PATCHED_FILE before and after the patch, used to verify the result.
ORIGINAL_BLOB="e70c46c177316c1cdae55db62c8ad8a9b6ae8544"
PATCHED_BLOB="f2ad1aae29d001c97deb7df5b71915d7b15249eb"

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ -f "$PATCH" && -d scripts ]] || fail "Run this from the repository root."

# --- Step 1: get DPPO --------------------------------------------------------
if [[ ! -d "$DPPO_DIR" ]]; then
  echo "Cloning DPPO into $DPPO_DIR ..."
  mkdir -p "$(dirname "$DPPO_DIR")"
  git clone --quiet "$DPPO_URL" "$DPPO_DIR"
else
  [[ -d "$DPPO_DIR/.git" ]] || fail "$DPPO_DIR exists but is not a git checkout; inspect it manually."
  echo "DPPO already present in $DPPO_DIR"
fi

# --- Step 2: pin the DPPO version --------------------------------------------
current="$(git -C "$DPPO_DIR" rev-parse HEAD)"
if [[ "$current" != "$DPPO_COMMIT" ]]; then
  # Switching versions with local edits could silently mix code; refuse instead.
  [[ -z "$(git -C "$DPPO_DIR" status --porcelain --untracked-files=no)" ]] \
    || fail "$DPPO_DIR is at $current and has local changes; inspect it manually."
  echo "Checking out DPPO commit $DPPO_COMMIT ..."
  git -C "$DPPO_DIR" fetch --quiet origin
  git -C "$DPPO_DIR" -c advice.detachedHead=false checkout --quiet "$DPPO_COMMIT"
fi
echo "DPPO version: $(git -C "$DPPO_DIR" rev-parse --short HEAD)"

# --- Step 3: apply our patch (see README / patches/) -------------------------
blob="$(git -C "$DPPO_DIR" hash-object "$PATCHED_FILE")"
if [[ "$blob" == "$PATCHED_BLOB" ]]; then
  echo "Patch already applied."
elif [[ "$blob" == "$ORIGINAL_BLOB" ]]; then
  echo "Applying $PATCH ..."
  git -C "$DPPO_DIR" apply "$(pwd)/$PATCH"
else
  fail "$DPPO_DIR/$PATCHED_FILE differs from both the original and the patched version; inspect it manually."
fi

# --- Step 4: verify ----------------------------------------------------------
[[ "$(git -C "$DPPO_DIR" hash-object "$PATCHED_FILE")" == "$PATCHED_BLOB" ]] \
  || fail "Patched file does not match the expected version."
changed="$(git -C "$DPPO_DIR" diff --name-only)"
[[ "$changed" == "$PATCHED_FILE" ]] \
  || fail "Expected only $PATCHED_FILE to differ from upstream DPPO, found: ${changed:-nothing}"
echo "OK: DPPO $DPPO_COMMIT with exactly one patched file ($PATCHED_FILE)."

# --- Part 2: Python packages (TODO) ------------------------------------------
echo "NOTE: Python packages are not installed by this script yet."
