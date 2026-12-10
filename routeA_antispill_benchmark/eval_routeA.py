"""
Route A 4-Way x 3-Training-Seed x 50-Eval-Seed Paired Evaluation & Publication Plotter.
Computes:
  - Across-seed Mean +/- Std (3 independent training seeds)
  - Pooled 150-rollout Mean +/- 95% Bootstrap CI + Paired Permutation p-values
    (Ours vs. No-Mem PPO-Lag, and Ours vs. Frame-Stack PPO-Lag)
Outputs:
  - results/routeA_3seed_summary.md
  - results/routeA_3seed_raw.json
  - assets/fig_routeA_4way.png (300 DPI)
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from eval_and_plot import bootstrap_ci, paired_permutation_p
from framestack_wrapper import FrameStackOcclusionWrapper
from restaurant_env import RestaurantOcclusionEnv
from train_routeA import TRAIN_SEEDS


METHODS = [
    ("unconstrained",  "Unconstrained PPO",            False, False, "#D95F02"),
    ("nomem_lag",      "Safe+Slosh PPO-Lag (No Mem)",  False, False, "#7570B3"),
    ("framestack_lag", "Frame-Stack PPO-Lag (4-Frm)",  False, True,  "#377EB8"),
    ("ours_occ_lag",   "Ours (Occ-Mem + Dual PPO-Lag)", True, False, "#1B9E77"),
]


def make_eval_env(use_mem: bool, use_fs: bool):
    env = RestaurantOcclusionEnv(enable_ped=True, use_memory=use_mem)
    if use_fs:
        env = FrameStackOcclusionWrapper(env, n_stack=4)
    return env


def eval_single_run(run_dir: str, run_id: str, use_mem: bool, use_fs: bool, eval_seeds: List[int]) -> List[Dict[str, float]]:
    dummy = DummyVecEnv([lambda: make_eval_env(use_mem, use_fs)])
    norm = VecNormalize.load(os.path.join(run_dir, f"{run_id}_vecnorm.pkl"), dummy)
    norm.training = False
    norm.norm_reward = False
    model = PPO.load(os.path.join(run_dir, f"{run_id}_model.zip"), device="cpu")

    env = make_eval_env(use_mem, use_fs)
    rows: List[Dict[str, float]] = []
    for s in eval_seeds:
        obs, _ = env.reset(seed=s)
        done = False
        info: Dict = {}
        while not done:
            act, _ = model.predict(norm.normalize_obs(obs[None, :])[0], deterministic=True)
            obs, _, t, tr, info = env.step(act)
            done = t or tr
        m = dict(info["episode_metrics"])
        m["eval_seed"] = s
        rows.append(m)
    env.close()
    norm.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A 4-Way x 3-Seed Evaluation")
    parser.add_argument("--run-dir", type=str, default="runs_routeA")
    parser.add_argument("--n-eval", type=int, default=50)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("assets", exist_ok=True)
    eval_seeds = list(range(1000, 1000 + args.n_eval))

    per_seed_data: Dict[str, Dict[int, List[Dict[str, float]]]] = {}
    pooled_data: Dict[str, List[Dict[str, float]]] = {}

    for key, label, use_mem, use_fs, _ in METHODS:
        per_seed_data[key] = {}
        pooled_data[key] = []
        for ts in TRAIN_SEEDS:
            run_id = f"{key}_s{ts}"
            print(f"Evaluating {run_id} on {args.n_eval} paired seeds...")
            rows = eval_single_run(args.run_dir, run_id, use_mem, use_fs, eval_seeds)
            per_seed_data[key][ts] = rows
            pooled_data[key].extend(rows)

    metrics_spec = [
        ("Success Rate (%)", "success", 100.0),
        ("Collision Rate (%)", "collision", 100.0),
        ("Min Ped Clearance (m)", "min_clearance", 1.0),
        ("Peak Liquid Slosh (deg)", "peak_slosh_deg", 1.0),
        ("Spill Violation >18deg (%)", "spill_violation", 100.0),
        ("Waiting Time (s)", "waiting_time", 1.0),
        ("Travel Time (s)", "travel_time", 1.0),
    ]

    lines = [
        f"# Route A Multi-Seed Benchmark (3 Training Seeds x {args.n_eval} Paired Eval Seeds = {3 * args.n_eval} Rollouts/Method)",
        "",
        "## Table A: Mean ± Std Across 3 Independent Training Seeds",
        "",
        "| Metric | Unconstrained PPO | Safe+Slosh (No Mem) | Frame-Stack (4-Frm) | Ours (Occ-Mem) | p (Ours vs No-Mem) | p (Ours vs Frame-Stack) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for title, field, scale in metrics_spec:
        cells = []
        pooled_vals = {}
        for key, _, _, _, _ in METHODS:
            seed_means = [float(np.mean([r[field] * scale for r in per_seed_data[key][ts]])) for ts in TRAIN_SEEDS]
            m = float(np.mean(seed_means))
            sd = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            cells.append(f"{m:.2f} ± {sd:.2f}")
            pooled_vals[key] = [r[field] * scale for r in pooled_data[key]]
        p_nm = paired_permutation_p(pooled_vals["ours_occ_lag"], pooled_vals["nomem_lag"])
        p_fs = paired_permutation_p(pooled_vals["ours_occ_lag"], pooled_vals["framestack_lag"])
        p_nm_s = "< 0.001" if p_nm < 0.001 else f"{p_nm:.3f}"
        p_fs_s = "< 0.001" if p_fs < 0.001 else f"{p_fs:.3f}"
        lines.append(f"| {title} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {p_nm_s} | {p_fs_s} |")

    md_text = "\n".join(lines) + "\n"
    with open("results/routeA_3seed_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    with open("results/routeA_3seed_raw.json", "w", encoding="utf-8") as f:
        json.dump(per_seed_data, f, indent=2)
    print("\n" + md_text)

    # --- 300 DPI 4-Way Publication Figure ---
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), dpi=300)
    keys = [m[0] for m in METHODS]
    colors = [m[4] for m in METHODS]
    short_names = ["Unconstrained\nPPO", "Safe+Slosh\n(No Mem)", "Frame-Stack\n(4-Frame)", "Ours\n(Occ-Mem)"]
    x = np.arange(len(keys))

    # (a) Safety-Efficiency Pareto
    ax = axes[0, 0]
    for key, label, _, _, col in METHODS:
        tt_m, tt_ci = bootstrap_ci([r["travel_time"] for r in pooled_data[key]])
        clr_m, clr_ci = bootstrap_ci([r["min_clearance"] for r in pooled_data[key]])
        ax.errorbar(tt_m, clr_m, xerr=tt_ci, yerr=clr_ci, fmt="o", color=col, markersize=9, capsize=4, lw=2, label=label)
    ax.axhline(0.95, color="#555555", ls="--", lw=1.1, label="Safety Threshold (0.95 m)")
    ax.set_xlabel("Mean Travel Time (s)  (Lower is faster)")
    ax.set_ylabel("Min Pedestrian Clearance (m)  (Higher is safer)")
    ax.set_title("(a) Safety-Efficiency Trade-off (3 Seeds x 50 Eval, 95% CI)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="best")

    # (b) Peak Liquid Slosh
    ax = axes[0, 1]
    sl_m, sl_ci = [], []
    for k in keys:
        m, ci = bootstrap_ci([r["peak_slosh_deg"] for r in pooled_data[k]])
        sl_m.append(m)
        sl_ci.append(ci)
    ax.bar(x, sl_m, yerr=sl_ci, color=colors, capsize=5, width=0.55, alpha=0.92)
    ax.axhline(18.0, color="#B2182B", ls="--", lw=1.2, label="Spill Threshold (18 deg)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Peak Liquid Slosh (deg)")
    ax.set_title("(b) Anti-Spill Stability (Peak Soup Slosh)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # (c) Success vs Collision
    ax = axes[1, 0]
    sr_m = [100.0 * np.mean([r["success"] for r in pooled_data[k]]) for k in keys]
    cr_m = [100.0 * np.mean([r["collision"] for r in pooled_data[k]]) for k in keys]
    w = 0.34
    ax.bar(x - w / 2, sr_m, width=w, color="#1B9E77", label="Success Rate (%)")
    ax.bar(x + w / 2, cr_m, width=w, color="#D95F02", label="Collision Rate (%)")
    for i in range(len(keys)):
        ax.text(x[i] - w / 2, sr_m[i] + 1.5, f"{sr_m[i]:.0f}%", ha="center", fontsize=8.2, fontweight="bold")
        ax.text(x[i] + w / 2, cr_m[i] + 1.5, f"{cr_m[i]:.0f}%", ha="center", fontsize=8.2)
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Rate (%)")
    ax.set_title("(c) Task Success vs. Collision Rate (150 Rollouts)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # (d) Waiting Time Comparison
    ax = axes[1, 1]
    wt_m, wt_ci = [], []
    for k in keys:
        m, ci = bootstrap_ci([r["waiting_time"] for r in pooled_data[k]])
        wt_m.append(m)
        wt_ci.append(ci)
    ax.bar(x, wt_m, yerr=wt_ci, color=colors, capsize=5, width=0.55, alpha=0.92)
    for i in range(len(keys)):
        ax.text(x[i], wt_m[i] + wt_ci[i] + 0.03, f"{wt_m[i]:.2f}s", ha="center", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Mean Waiting Time (s)")
    ax.set_title("(d) Blind-Corner Waiting Time (v < 0.25 m/s)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig("assets/fig_routeA_4way.png", dpi=300)
    plt.close(fig)
    print("Saved 4-way publication figure -> assets/fig_routeA_4way.png")


if __name__ == "__main__":
    main()
