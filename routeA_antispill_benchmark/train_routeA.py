"""
Route A Multi-Seed 4-Way Training Script (3 Independent Training Seeds x 4 Methods):
  1. unconstrained  : Vanilla PPO (no memory, no Lagrangian constraints)
  2. nomem_lag      : Dual-Constraint PPO-Lagrangian (no memory)
  3. framestack_lag : 4-Frame Observation Stacking + Dual-Constraint PPO-Lagrangian (POMDP baseline)
  4. ours_occ_lag   : Bounded Occlusion-Duration & Uncertainty-Weighted Visibility Belief + Dual PPO-Lag

Supports automatic resume: already-saved checkpoints in `runs_routeA/` are skipped automatically.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from typing import Callable, Dict, List

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from framestack_wrapper import FrameStackOcclusionWrapper
from restaurant_env import RestaurantOcclusionEnv
from train_benchmark import DualLagrangianCallback


TRAIN_SEEDS = [101, 202, 303]


def make_routeA_env(
    rank: int,
    seed: int,
    enable_ped: bool,
    use_memory: bool,
    use_framestack: bool,
    lam_s: float,
    lam_l: float,
) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env: gym.Env = RestaurantOcclusionEnv(
            enable_ped=enable_ped,
            use_memory=use_memory,
            lambda_safe=lam_s,
            lambda_slosh=lam_l,
        )
        if use_framestack:
            env = FrameStackOcclusionWrapper(env, n_stack=4)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_routeA_vec(
    n_envs: int,
    seed: int,
    enable_ped: bool,
    use_memory: bool,
    use_framestack: bool,
    lam_s: float = 0.0,
    lam_l: float = 0.0,
    vecnorm_path: str | None = None,
) -> VecNormalize:
    fns = [
        make_routeA_env(i, seed, enable_ped, use_memory, use_framestack, lam_s, lam_l)
        for i in range(n_envs)
    ]
    base = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    mon = VecMonitor(base)
    if vecnorm_path is not None and os.path.exists(vecnorm_path):
        vn = VecNormalize.load(vecnorm_path, mon)
        vn.training = True
        vn.norm_reward = True
        return vn
    return VecNormalize(mon, norm_obs=True, norm_reward=True, clip_obs=10.0)


def ensure_warmup(out_dir: str, n_envs: int, steps: int, use_framestack: bool) -> tuple[str, str]:
    tag = "warmup_fs" if use_framestack else "warmup_std"
    m_path = os.path.join(out_dir, f"{tag}_model.zip")
    v_path = os.path.join(out_dir, f"{tag}_vecnorm.pkl")
    if os.path.exists(m_path) and os.path.exists(v_path):
        print(f"[Skip] Found existing {tag} checkpoint.")
        return m_path, v_path
    print(f"=== Training Shared Warmup: {tag} ({steps} steps, empty corridor) ===")
    vec = build_routeA_vec(n_envs, seed=42, enable_ped=False, use_memory=False, use_framestack=use_framestack)
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        seed=42,
        verbose=0,
        device="cpu",
    )
    cb = DualLagrangianCallback(tag, use_lagrangian=False)
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)
    model.save(m_path)
    vec.save(v_path)
    vec.close()
    return m_path, v_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A: 4-Way x 3-Seed Training")
    parser.add_argument("--warmup-steps", type=int, default=50_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="runs_routeA")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    std_m, std_v = ensure_warmup(args.out_dir, args.n_envs, args.warmup_steps, use_framestack=False)
    fs_m, fs_v = ensure_warmup(args.out_dir, args.n_envs, args.warmup_steps, use_framestack=True)

    # (key, use_mem, use_fs, use_lag, init_lam_s, init_lam_l, budget_s, budget_l, lr_s, lr_l, steps)
    specs = [
        ("unconstrained",  False, False, False, 0.0, 0.0, 0.45, 0.60, 0.00, 0.00, 120_000),
        ("nomem_lag",      False, False, True,  1.8, 0.6, 0.35, 0.55, 0.20, 0.08, 160_000),
        ("framestack_lag", False, True,  True,  1.8, 0.6, 0.35, 0.55, 0.20, 0.08, 160_000),
        ("ours_occ_lag",   True,  False, True,  2.2, 0.7, 0.25, 0.50, 0.24, 0.09, 200_000),
    ]

    logs_path = os.path.join(args.out_dir, "train_logs_routeA.json")
    all_logs: Dict[str, List[Dict[str, float]]] = {}
    if os.path.exists(logs_path):
        with open(logs_path, "r", encoding="utf-8") as f:
            all_logs = json.load(f)

    for key, use_mem, use_fs, use_lag, ls, ll, bs, bl, lrs, lrl, steps in specs:
        w_m, w_v = (fs_m, fs_v) if use_fs else (std_m, std_v)
        for seed in TRAIN_SEEDS:
            run_id = f"{key}_s{seed}"
            m_out = os.path.join(args.out_dir, f"{run_id}_model.zip")
            v_out = os.path.join(args.out_dir, f"{run_id}_vecnorm.pkl")
            if os.path.exists(m_out) and os.path.exists(v_out):
                print(f"[Skip] {run_id} already trained.")
                continue
            print(f"\n=== Training {run_id} (steps={steps}, mem={use_mem}, fs={use_fs}, lag={use_lag}) ===")
            vec = build_routeA_vec(
                args.n_envs,
                seed=seed,
                enable_ped=True,
                use_memory=use_mem,
                use_framestack=use_fs,
                lam_s=ls,
                lam_l=ll,
                vecnorm_path=w_v,
            )
            model = PPO.load(w_m, env=vec, device="cpu")
            model.learning_rate = 2e-4
            model.set_random_seed(seed)
            cb = DualLagrangianCallback(
                run_id,
                use_lagrangian=use_lag,
                init_lam_safe=ls,
                init_lam_slosh=ll,
                budget_safe=bs,
                budget_slosh=bl,
                lr_safe=lrs,
                lr_slosh=lrl,
            )
            model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True, progress_bar=False)
            model.save(m_out)
            vec.save(v_out)
            vec.close()
            all_logs[run_id] = cb.history
            with open(logs_path, "w", encoding="utf-8") as f:
                json.dump(all_logs, f, indent=2)

    print("\nAll 4 methods x 3 training seeds complete! Next run: python eval_routeA.py")


if __name__ == "__main__":
    mp.freeze_support()
    main()
