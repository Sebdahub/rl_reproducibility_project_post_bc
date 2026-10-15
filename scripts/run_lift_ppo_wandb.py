#!/usr/bin/env python3
"""Paired BC/PostBC DPPO Lift CPU pilot, W&B tracking and checkpoint evaluations.
Run from repository root: python scripts/run_lift_ppo_wandb.py --method both
Requires the existing scripts/evaluate_dppo_finetuned.py and official external/dppo checkout.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import wandb

ROOT = Path(__file__).resolve().parents[1]
DPPO = ROOT / 'external/dppo'
CHECKPOINTS = ROOT / 'outputs/rl_initialization'
TRAIN_LINE = re.compile(r'\]\s*-?\s*(\d+): step\s+(\d+)\s+\| loss\s+([\-\d.eE]+)\s+\| pg loss\s+([\-\d.eE]+)\s+\| value loss\s+([\-\d.eE]+)')


def parse_success(csv_path):
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'Empty evaluation CSV: {csv_path}')
    columns = rows[0].keys()
    col = next((k for k in columns if k.strip().lower() in ('success', 'is_success')), None)
    if col is None:
        raise RuntimeError(f'No success column in {csv_path}; found {list(columns)}')
    values = [r[col].strip().lower() in ('true', '1', '1.0', 'yes') for r in rows]
    return sum(values) / len(values), len(values)


def run_checked(cmd, *, cwd, env=None, log_file=None):
    print('\n$ ' + ' '.join(map(str, cmd)), flush=True)
    with subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        with (open(log_file, 'w') if log_file else open(os.devnull, 'w')) as log:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                match = TRAIN_LINE.search(line)
                if match:
                    itr, steps, loss, pg, value = match.groups()
                    wandb.log({
                        'train/env_steps': int(steps),
                        'train/loss': float(loss),
                        'train/pg_loss': float(pg),
                        'train/value_loss': float(value),
                        'train/iteration': int(itr),
                    })
        rc = proc.wait()
    if rc:
        raise RuntimeError(f'Command exited with code {rc}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['bc', 'postbc', 'both'], default='both')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--rollout-decisions', type=int, default=75)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--eval-episodes', type=int, default=20)
    p.add_argument('--eval-seed', type=int, default=42)
    p.add_argument('--project', default='postbc-robomimic-lift')
    p.add_argument('--entity', default=None)
    p.add_argument('--group', default='lift-ppo-cpu-pilot')
    args = p.parse_args()
    assert args.iterations >= 1 and args.eval_every >= 1 and args.eval_episodes >= 1
    assert args.rollout_decisions >= 15
    assert (ROOT / 'scripts/evaluate_dppo_finetuned.py').is_file()
    assert (DPPO / 'script/run.py').is_file()
    methods = ['bc', 'postbc'] if args.method == 'both' else [args.method]
    total_steps = args.iterations * args.rollout_decisions * 4
    print(f'Planned training environment steps per method: {total_steps}')
    print('Evaluation interactions are excluded from this count.')

    for method in methods:
        init = CHECKPOINTS / f'{method}_pretrained.pt'
        if not init.is_file():
            raise FileNotFoundError(init)
        out = ROOT / 'outputs/rl_pilot' / f'{method}_seed{args.seed}'
        if out.exists():
            raise FileExistsError(f'{out} already exists. Refusing to overwrite a prior run.')
        out.mkdir(parents=True)
        evaluation_dir = ROOT / 'results/finetuning_pilot/lift' / f'{method}_seed{args.seed}'
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            project=args.project, entity=args.entity, group=args.group,
            name=f'{method}-seed{args.seed}', job_type='ppo-finetune',
            config={**vars(args), 'method': method, 'total_denoising_steps': 100,
                    'fine_tuned_denoising_steps': 10, 'action_chunk': 4,
                    'training_env_steps': total_steps, 'algorithm': 'official-DPPO-PPO'},
        )
        wandb.define_metric('train/env_steps')
        wandb.define_metric('train/*', step_metric='train/env_steps')
        wandb.define_metric('eval/env_steps')
        wandb.define_metric('eval/*', step_metric='eval/env_steps')
        try:
            env = os.environ.copy()
            env['PYTHONPATH'] = str(DPPO) + os.pathsep + env.get('PYTHONPATH', '')
            env['DPPO_LOG_DIR'] = str(ROOT / 'outputs/rl_pilot')
            env['DPPO_DATA_DIR'] = str(ROOT / 'data/dppo')
            env['WANDB_MODE'] = 'disabled'  # Only the parent process logs to W&B.
            overrides = [
                'device=cpu', 'env.n_envs=1', f'seed={args.seed}',
                'denoising_steps=100', 'ft_denoising_steps=10',
                f'base_policy_path={init}',
                f'robomimic_env_cfg_path={ROOT / "configs/lift/env_meta_v15.json"}',
                f'normalization_path={ROOT / "data/dppo/robomimic/lift/normalization.npz"}',
                f'logdir={out}', 'wandb=null',
                f'train.n_train_itr={args.iterations}',
                'train.n_critic_warmup_itr=0',
                f'train.n_steps={args.rollout_decisions}',
                'train.batch_size=150', 'train.update_epochs=2',
                '+train.force_train=true', 'train.val_freq=100000',
                f'train.save_model_freq={args.eval_every}',
                f'train.actor_lr_scheduler.first_cycle_steps={args.iterations}',
                'train.actor_lr_scheduler.warmup_steps=0',
                f'train.critic_lr_scheduler.first_cycle_steps={args.iterations}',
                'train.critic_lr_scheduler.warmup_steps=0',
            ]
            cmd = [sys.executable, 'script/run.py', '--config-path',
                   '../cfg/robomimic/finetune/lift', '--config-name',
                   'ft_ppo_diffusion_mlp', *overrides]
            (out / 'experiment_config.json').write_text(json.dumps({
                'command': cmd, 'method': method, 'seed': args.seed,
                'eval_seed': args.eval_seed, 'eval_episodes': args.eval_episodes,
            }, indent=2))
            run_checked(cmd, cwd=DPPO, env=env, log_file=out / 'train.log')

            # DPPO saves at iterations 0, eval_every, 2*eval_every, ... and last.
            saved = sorted((out / 'checkpoint').glob('state_*.pt'),
                           key=lambda f: int(f.stem.split('_')[-1]))
            if not saved:
                raise RuntimeError('No PPO checkpoints were saved')
            for checkpoint in saved:
                itr = int(checkpoint.stem.split('_')[-1])
                steps = (itr + 1) * args.rollout_decisions * 4
                eval_cmd = [sys.executable, str(ROOT / 'scripts/evaluate_dppo_finetuned.py'),
                            '--method', method, '--checkpoint', str(checkpoint),
                            '--episodes', str(args.eval_episodes), '--seed', str(args.eval_seed)]
                # Existing evaluator saves in a shared smoke directory. Copy its CSV
                # immediately to a unique path before the next evaluation.
                print('\nEvaluating', method, 'at', steps, 'training env steps', flush=True)
                subprocess.run(eval_cmd, cwd=ROOT, env=env, check=True)
                source = (ROOT / 'results/finetuning_smoke/lift' / method /
                          f'evaluation_{args.eval_episodes}episodes.csv')
                target = evaluation_dir / f'evaluation_step_{steps}.csv'
                shutil.copy2(source, target)
                rate, n = parse_success(target)
                wandb.log({'eval/env_steps': steps, 'eval/success_rate': rate,
                           'eval/success_percent': 100 * rate,
                           'eval/episodes': n, 'eval/checkpoint_iteration': itr})
                print(f'{method}: {steps} steps, {rate:.1%} success ({n} episodes)')
        finally:
            run.finish()


if __name__ == '__main__':
    main()
