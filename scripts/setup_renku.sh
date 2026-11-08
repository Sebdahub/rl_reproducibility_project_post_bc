#!/usr/bin/env bash
# Set up a fresh RenkuLab session for this project.
#
# Usage (from the repository root):
#   bash scripts/setup_renku.sh
#
# Safe to run more than once: steps that are already done are checked and skipped.
#
# Part 1 (done): external DPPO checkout at the pinned commit + our one-line patch.
# Part 2 (done): Robomimic multi-human low-dim datasets (Lift, Square), checksum-verified.
# Part 3 (done): Python packages from requirements-renku.txt into the active virtual environment.
# Not included: OSMesa for headless rendering (only needed if MuJoCo rendering is used; see README).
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

# --- Part 2: Robomimic datasets ----------------------------------------------
# Official robomimic v0.5 source (HF repo amandlek/robomimic, now redirecting to robomimic/robomimic_datasets),
# pinned to one repository revision. The paper pretrains on the multi-human (MH) datasets (App. D.1).
HF_BASE="https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve"
HF_REVISION="74fa018461f479cd9fd15b924a16103012096203"
# task  sha256 of v1.5/<task>/mh/low_dim_v15.hdf5
DATASETS=(
  "lift   d8bc0de2ca48d0b834ab36561182182d101f4e84bfcec365291ec7acf12124dd"
  "square da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d"
)

for entry in "${DATASETS[@]}"; do
  read -r task sha <<< "$entry"
  target="data/$task/mh/low_dim_v15.hdf5"
  if [[ -f "$target" ]]; then
    echo "$target exists, checking checksum ..."
  else
    echo "Downloading $task MH low_dim v1.5 to $target ..."
    mkdir -p "$(dirname "$target")"
    # Download to a temporary name first, so an interrupted download never looks complete.
    curl -fL --retry 3 -o "$target.part" "$HF_BASE/$HF_REVISION/v1.5/$task/mh/low_dim_v15.hdf5"
    mv "$target.part" "$target"
  fi
  echo "$sha  $target" | sha256sum --check --quiet \
    || fail "$target does not match the expected checksum; delete it and rerun, or inspect it manually."
  echo "OK: $target (sha256 verified)"
done

# --- Part 3: Python packages -------------------------------------------------
# Exact versions of the working Lift environment, see requirements-renku.txt.
# Installs into the active virtual environment (on RenkuLab: /home/renku/work/.venv).
REQUIREMENTS="requirements-renku.txt"

python - <<'EOF' || fail "Activate the project's Python 3.9 virtual environment first (e.g. source /home/renku/work/.venv/bin/activate)."
import sys
assert sys.version_info[:2] == (3, 9), f"need Python 3.9, found {sys.version.split()[0]}"
assert sys.prefix != sys.base_prefix, "not inside a virtual environment"
EOF
echo "Python: $(command -v python) ($(python --version 2>&1))"

# egl-probe and evdev have no prebuilt wheels and are compiled during installation (gcc/g++ come with the
# RenkuLab image). egl-probe's build calls the `cmake` program, so the pinned cmake package (which puts `cmake`
# into the environment's bin/ directory) must be installed BEFORE the rest; pip builds all packages before
# installing any of them.
venv_bin="$(python -c 'import os, sys; print(os.path.join(sys.prefix, "bin"))')"
export PATH="$venv_bin:$PATH"
cmake_pin="$(grep -E '^cmake==' "$REQUIREMENTS")" || fail "No cmake pin found in $REQUIREMENTS."
python -m pip install --quiet --disable-pip-version-check --no-deps "$cmake_pin"
echo "Build tool: $(cmake --version | head -n 1)"

echo "Installing packages from $REQUIREMENTS (first run takes several minutes) ..."
# --no-deps: install exactly the listed versions and nothing else. The list is complete, and without it pip would
# add opencv-python (robosuite's declared dependency), which needs system OpenGL libraries that RenkuLab lacks and
# clashes with opencv-python-headless (both provide the `cv2` module).
python -m pip install --quiet --disable-pip-version-check --no-deps -r "$REQUIREMENTS"

# Dependency check. The one expected message is robosuite asking for opencv-python (we use the headless build).
problems="$(python -m pip check --disable-pip-version-check 2>&1 | grep -v '^No broken requirements' \
  | grep -v '^robosuite 1\.5\.1 requires opencv-python, which is not installed\.$' || true)"
[[ -z "$problems" ]] || fail "Installed packages have conflicting requirements:"$'\n'"$problems"

# Import check: the packages DPPO and our scripts need, at the expected versions.
python - <<'EOF' || fail "Package check failed (see above)."
import importlib
expected = {
    "torch": "2.8.0+cpu", "torchvision": "0.23.0+cpu", "numpy": "2.0.2", "mujoco": "3.2.6",
    "robosuite": "1.5.1", "robomimic": "0.5.0", "gym": "0.26.2", "hydra": "1.3.2", "h5py": "3.14.0",
    "cv2": "4.11.0",
}
bad = []
for name, version in expected.items():
    found = importlib.import_module(name).__version__
    print(f"  {name:12s} {found}")
    if found != version:
        bad.append(f"{name} {found} (expected {version})")
if bad:
    raise SystemExit("Unexpected versions: " + ", ".join(bad))
EOF
echo "OK: Python packages installed and verified."
