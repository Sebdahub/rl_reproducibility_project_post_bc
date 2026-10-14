# rl_reproducibility_project_post_bc
Reproduction of Posterior Behavioral Cloning (PostBC, Wagenmaker et al.) for the Reinforcement Learning course at UZH, HS 2026.


## Robomimic Lift Environment

The Lift environment was tested on RenkuLab with:

- Python 3.9
- MuJoCo 3.2.6
- Robosuite 1.5.1
- Robomimic 0.5.0
- PyTorch 2.8.0+cpu
- OpenCV Headless 4.11.0.86

### Installation

Install CPU-only PyTorch:

```bash
python -m pip install \
  torch==2.8.0+cpu \
  torchvision==0.23.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
```

Install the robotics dependencies:

```bash
python -m pip install -r requirements.txt
```

Note: Robosuite requires `opencv-python` in its package metadata.
On headless RenkuLab, the regular OpenCV package may need to be
removed and replaced with `opencv-python-headless`.

### Smoke tests

Run from the repository root:

```bash
python scripts/smoke_test_lift.py
python scripts/smoke_test_robomimic_lift.py
```

Both tests should run without requiring a display or GPU.
