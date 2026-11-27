#!/usr/bin/env python3
"""Live, fail-closed W&B artifact backup for Lift seeds 44 and 45."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import wandb

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "experiments" / ".wandb_backup_receipts"
ENTITY = "martin-soldani-the-university-of-sydney"
PROJECT = "postbc-robomimic-lift"
CPS = (0, 25, 50, 75, 99)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def candidates():
    for seed in (44, 45):
        bcbase = ROOT / f"experiments/lift_demo_ablation_gpu_seed{seed}"
        sigbase = ROOT / f"experiments/lift_sigma_bc_gpu_seed{seed}_sigma0p1"

        for k in range(1, 6):
            for method in ("bc", "postbc", "sigma_bc"):
                w = (sigbase if method == "sigma_bc" else bcbase) / f"k{k}"
                name = f"lift-s{seed}-k{k}-{method}"

                if method in ("bc", "postbc"):
                    pre = w / "pretraining" / method
                    ckpt = pre / f"{method}_checkpoint.pt"
                    if (pre / ".complete").is_file():
                        yield name + "-pretrain", [
                            ckpt, pre / "training_history.json"
                        ], "model"
                else:
                    pre_root = w / "pretraining"
                    if pre_root.exists():
                        for marker in pre_root.rglob(".complete"):
                            pre = marker.parent
                            pts = sorted(pre.glob("*.pt"))
                            if len(pts) != 1:
                                raise RuntimeError(
                                    f"Expected one sigma checkpoint in {pre}"
                                )
                            yield name + "-pretrain", [
                                pts[0], pre / "training_history.json"
                            ], "model"

                if method == "postbc":
                    ens = w / "pretraining/ensemble"
                    boot = w / "pretraining/bootstrap"
                    for i in range(10):
                        ident = f"{i:03d}"
                        if (ens / f"member_{ident}.complete").is_file():
                            yield name + f"-ensemble-m{ident}", [
                                ens / f"member_{ident}.pt",
                                ens / f"member_{ident}_history.json",
                                boot / f"member_{ident}.npz",
                            ], "model"

                ft = w / "finetuning" / method
                cpdir = ft / "checkpoint"
                for i, cp in enumerate(CPS):
                    current = cpdir / f"state_{cp}.pt"
                    ready = (
                        (cpdir / f"state_{CPS[i+1]}.pt").is_file()
                        if i + 1 < len(CPS)
                        else (ft / ".complete").is_file()
                    )

                    if ready:
                        yield name + f"-dppo-state{cp}", [current], "model"

                    ev = w / f"evaluation/{method}/state_{cp}"
                    if (ev / ".complete").is_file():
                        yield name + f"-eval-state{cp}", [
                            ev / "evaluation_50episodes.csv"
                        ], "evaluation"


def remote_artifact(api, name):
    try:
        return api.artifact(f"{ENTITY}/{PROJECT}/{name}:latest")
    except wandb.errors.CommError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        message = str(exc).lower()
        if status == 404 or "not found" in message or "404" in message:
            return None
        raise


def backup(api, name, files, kind, dry_run=False):
    receipt = RECEIPTS / f"{name}.json"

    if not all(p.is_file() and p.stat().st_size > 0 for p in files):
        raise RuntimeError(f"Completion marker exists but files are missing: {name}")

    if receipt.is_file():
        old = json.loads(receipt.read_text())
        if old["name"] != name:
            raise RuntimeError(f"Invalid receipt for {name}")
        return

    hashes = {
        str(p.relative_to(ROOT)): checksum(p)
        for p in files
    }
    digest = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
    ).hexdigest()

    if dry_run:
        print("READY:", name, flush=True)
        return

    remote = remote_artifact(api, name)
    if remote is not None:
        if remote.metadata.get("sha256") != digest:
            raise RuntimeError(f"Conflicting remote artifact: {name}")
    else:
        print("UPLOADING:", name, flush=True)
        run = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            name=f"backup-{name}",
            job_type="checkpoint-backup",
            mode="online",
            reinit=True,
        )
        try:
            artifact = wandb.Artifact(
                name,
                type=kind,
                metadata={
                    "sha256": digest,
                    "file_sha256": hashes,
                    "git_commit": os.environ.get("LIFT_SOURCE_COMMIT", ""),
                },
            )
            for path in files:
                artifact.add_file(str(path), name=path.name)
            uploaded = run.log_artifact(artifact)
            uploaded.wait()
        finally:
            run.finish()

        remote = remote_artifact(api, name)
        if remote is None or remote.metadata.get("sha256") != digest:
            raise RuntimeError(f"Remote verification failed: {name}")

    # Detect mutation of checkpoint bytes during upload.
    for path in files:
        key = str(path.relative_to(ROOT))
        if checksum(path) != hashes[key]:
            raise RuntimeError(f"File changed during backup: {path}")

    RECEIPTS.mkdir(parents=True, exist_ok=True)
    temp = RECEIPTS / f"{name}.json.tmp"
    temp.write_text(json.dumps({
        "name": name,
        "artifact": f"{ENTITY}/{PROJECT}/{name}:{remote.version}",
        "sha256": digest,
        "files": hashes,
    }, indent=2))
    temp.replace(receipt)
    print("VERIFIED:", name, remote.version, flush=True)


def scan(dry_run=False):
    api = None if dry_run else wandb.Api()
    count = 0
    for name, files, kind in candidates():
        if not dry_run and (RECEIPTS / f"{name}.json").is_file():
            continue
        backup(api, name, files, kind, dry_run)
        count += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--require-all", action="store_true")
    p.add_argument("--interval", type=int, default=20)
    args = p.parse_args()

    os.environ["WANDB_MODE"] = "online"

    while True:
        count = scan(args.dry_run)
        print("Backup scan:", count, "new candidates", flush=True)

        if args.require_all:
            # Per k: 3 pretrain + 10 ensemble + 15 DPPO + 15 eval.
            expected = 2 * 5 * (3 + 10 + 15 + 15)
            receipts = list(RECEIPTS.glob("lift-s*-k*.json"))
            if len(receipts) != expected:
                raise RuntimeError(
                    f"Expected {expected} backup receipts, got {len(receipts)}"
                )
            print("ALL EXPERIMENT ARTIFACTS BACKED UP", flush=True)

        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
