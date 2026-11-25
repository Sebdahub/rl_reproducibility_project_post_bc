#!/usr/bin/env python3
"""Run seed-44/45 training under a W&B backup supervisor."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/home/renku/work")
PYTHON = "/home/renku/work/.venv39/bin/python"
BACKUP = ROOT / "scripts/backup_lift_live_wandb.py"
MASTER = ROOT / "scripts/run_lift_multiseed_gpu.sh"
LOGDIR = WORK / "lift_protected_logs"


def stop_group(proc):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def main():
    LOGDIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Load W&B credentials from RenkuLab's secret mount.
    # Never write the API key into logs, Git or a command-line argument.
    secret_path = Path("/secrets/wandb_api_key.txt")

    if secret_path.is_file():
        api_key = secret_path.read_text().strip()
        if not api_key:
            raise RuntimeError("RenkuLab W&B secret is empty")
        env["WANDB_API_KEY"] = api_key
        print("W&B secret loaded from RenkuLab", flush=True)
    else:
        # Renku secrets may appear only in newly launched sessions/jobs.
        # Existing authenticated sessions can use ~/.netrc.
        print(
            "RenkuLab secret not mounted; checking existing W&B credentials",
            flush=True,
        )

    env["VIRTUAL_ENV"] = str(WORK / ".venv39")
    env["PATH"] = f"{env['VIRTUAL_ENV']}/bin:" + env["PATH"]
    env["WANDB_MODE"] = "online"

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT, text=True
    ).strip()
    env["LIFT_SOURCE_COMMIT"] = commit

    print("Verifying W&B authentication before GPU training", flush=True)
    subprocess.run(
        [
            PYTHON, "-c",
            "import wandb; "
            "api=wandb.Api(timeout=30); "
            "api=wandb.Api(); "
            "next(iter(api.runs("
            "'martin-soldani-the-university-of-sydney/"
            "postbc-robomimic-lift', per_page=1)), None); "
            "print('W&B PREFLIGHT PASSED')"
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )

    training = None
    monitor = None

    with (LOGDIR / "training.log").open("a") as trainlog, \
         (LOGDIR / "backups.log").open("a") as backuplog:

        try:
            print("Starting W&B backup monitor", flush=True)
            monitor = subprocess.Popen(
                [PYTHON, "-u", str(BACKUP), "--interval", "20"],
                cwd=ROOT, env=env,
                stdout=backuplog, stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            # Allow startup failures to surface before consuming GPU time.
            time.sleep(5)
            if monitor.poll() is not None:
                raise RuntimeError("Backup monitor failed at startup")

            print("Starting full seed-44/45 training", flush=True)
            training = subprocess.Popen(
                ["bash", str(MASTER)],
                cwd=ROOT, env=env,
                stdout=trainlog, stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            while training.poll() is None:
                if monitor.poll() is not None:
                    raise RuntimeError(
                        "BACKUP MONITOR FAILED — terminating training"
                    )
                time.sleep(10)

            if training.returncode != 0:
                raise RuntimeError(
                    f"Training exited with code {training.returncode}"
                )

            if monitor.poll() is not None:
                raise RuntimeError("Monitor failed before final backup")

            stop_group(monitor)
            monitor = None

            print("Performing final W&B backup and audit", flush=True)
            subprocess.run(
                [PYTHON, "-u", str(BACKUP),
                 "--once", "--require-all"],
                cwd=ROOT, env=env, check=True,
                stdout=backuplog, stderr=subprocess.STDOUT,
            )
            print("SUCCESS: TRAINING AND BACKUPS COMPLETE", flush=True)

        finally:
            stop_group(training)
            stop_group(monitor)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(f"PROTECTED RUN STOPPED: {exc}", file=sys.stderr, flush=True)
        raise
