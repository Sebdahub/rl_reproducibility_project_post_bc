#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=/home/renku/work
VENV="$WORK/.venv39"
PYTHON="$VENV/bin/python"

cd "$ROOT"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

log() {
    printf '\n[%s] %s\n' "$(date -Is)" "$*"
}

log "Checking RenkuLab storage"
[[ -d "$WORK" ]] || fail "Persistent workspace missing: $WORK"
[[ -f scripts/setup_renku.sh ]] || fail "Original setup script missing"

export UV_PYTHON_INSTALL_DIR="$WORK/.uv-python"
export UV_CACHE_DIR="$WORK/.uv-cache"
export PATH="$WORK/.local/bin:$HOME/.local/bin:$PATH"

log "Checking Python environment"

if [[ ! -x "$PYTHON" ]]; then
    if [[ -e "$VENV" ]]; then
        fail "An existing Python environment is incomplete: $VENV. Inspect it; refusing to overwrite."
    fi

    if ! command -v uv >/dev/null 2>&1; then
        log "Installing uv"
        python3 -m pip install --user uv \
            || fail "Could not install uv with the system Python"
        hash -r
    fi

    uv python install 3.9.25
    uv venv --seed --python 3.9.25 "$VENV"
fi

export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:$PATH"
unset PYTHONPATH PYTHONHOME MUJOCO_GL
hash -r

"$PYTHON" - <<'PY'
import sys
assert sys.version_info[:3] == (3, 9, 25), sys.version
assert sys.prefix != sys.base_prefix
print("Python environment:", sys.executable)
PY

log "Restoring pinned DPPO, packages and original datasets"

TORCH=cu128 bash scripts/setup_renku.sh

log "Creating persistent environment activation script"

cat > "$WORK/activate_postbc.sh" <<'ACTIVATE'
#!/usr/bin/env bash
unset PYTHONPATH PYTHONHOME MUJOCO_GL
export VIRTUAL_ENV=/home/renku/work/.venv39
export PATH="$VIRTUAL_ENV/bin:$HOME/.local/bin:$PATH"
hash -r 2>/dev/null || true
ACTIVATE

chmod +x "$WORK/activate_postbc.sh"

log "Verifying original five-demonstration selection"

POOL=data/lift/mh/lift_5_demos.hdf5
MANIFEST=data/lift/mh/lift_5_demos.json

if [[ ! -f "$POOL" ]]; then
    [[ ! -e "$MANIFEST" ]] || fail "Selection manifest exists without dataset"
    python scripts/select_robomimic_demos.py \
        --input data/lift/mh/low_dim_v15.hdf5 \
        --output "$POOL" \
        --num-demos 5 \
        --seed 42
fi

python - <<'PY'
import h5py

expected = [
    "demo_26", "demo_129", "demo_131",
    "demo_195", "demo_229"
]

with h5py.File("data/lift/mh/lift_5_demos.hdf5") as f:
    found = sorted(
        f["data"],
        key=lambda s: int(s.split("_")[-1])
    )
    assert found == expected, (found, expected)
    assert f.attrs.get("selection_seed") == 42

print("Original demonstration selection verified")
PY

log "Restoring reference normalization"

REF=data/dppo/robomimic/lift
mkdir -p "$REF"

if [[ ! -f "$REF/train.npz" || ! -f "$REF/normalization.npz" ]]; then
    [[ ! -e "$REF/train.npz" && ! -e "$REF/normalization.npz" ]] \
        || fail "Partial reference dataset found; refusing to overwrite"

    python scripts/convert_robomimic_to_dppo.py \
        --source "$POOL" \
        --output "$REF/train.npz" \
        --stats "$REF/normalization.npz" \
        --num-demos 5
fi

log "Preparing nested k=1..5 datasets without training"

SEED=43 DEVICE=cpu \
    bash scripts/run_lift_demo_ablation.sh --prepare-only

log "Validating all five datasets"

python - <<'PY'
from pathlib import Path
import numpy as np
import torch

expected = {1:47, 2:126, 3:200, 4:289, 5:414}
root = Path("experiments/lift_demo_ablation_seed43")

with np.load("data/dppo/robomimic/lift/normalization.npz") as ref:
    reference = {name: ref[name].copy() for name in ref.files}

for k, transitions in expected.items():
    path = root / f"k{k}/data"
    assert (path / ".complete").is_file()

    with np.load(path / "train.npz") as data:
        assert data["states"].shape == (transitions,19)
        assert data["actions"].shape == (transitions,7)
        assert len(data["traj_lengths"]) == k

    with np.load(path / "normalization.npz") as stats:
        for name, values in reference.items():
            assert np.array_equal(stats[name], values), (k,name)

    print(f"k={k}: VERIFIED")

assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
PY

log "Validating training launchers"

bash -n scripts/run_lift_demo_ablation.sh
bash -n scripts/run_lift_sigma_bc_ablation.sh
bash -n scripts/run_lift_multiseed_gpu.sh

SEED=43 DEVICE=cuda:0 \
    bash scripts/run_lift_sigma_bc_ablation.sh --preflight

log "SETUP COMPLETE — NO TRAINING STARTED"
