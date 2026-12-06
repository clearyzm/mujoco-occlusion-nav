import argparse
import logging
import os
import sys
import numpy as np
import torch
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, PillowWriter

from rl.networks.envs import make_vec_envs
from rl.evaluation import evaluate
from rl.networks.model import Policy
from crowd_sim.envs.crowd_sim_pred_real_gst import CrowdSimPredRealGST


# Global runtime hooks (exact sequential protocol matching test_occlusion_stress.py)
OCC_MODE = "none"
ALL_EPISODES = []      # list of {"frames": [...], "outcome": str}
CURR_FRAMES = []

_ORIG_GEN_OB = CrowdSimPredRealGST.generate_ob
_ORIG_STEP = CrowdSimPredRealGST.step


def _snapshot_env(env, occluded_indices, outcome_label=""):
    rx, ry = env.robot.get_position()
    if hasattr(env.robot, "get_goal_position"):
        gx, gy = env.robot.get_goal_position()
    else:
        gx, gy = env.robot.gx, env.robot.gy
    r_rad = float(getattr(env.robot, "radius", 0.3))

    humans = []
    min_dist = float("inf")
    for i, h in enumerate(env.humans):
        hx, hy = h.get_position()
        h_rad = float(getattr(h, "radius", 0.3))
        vx = float(getattr(h, "vx", 0.0))
        vy = float(getattr(h, "vy", 0.0))
        d = float(np.hypot(hx - rx, hy - ry)) - r_rad - h_rad
        if d < min_dist:
            min_dist = d
        humans.append({
            "x": float(hx),
            "y": float(hy),
            "vx": vx,
            "vy": vy,
            "r": h_rad,
            "occluded": i in occluded_indices,
        })

    return {
        "t": float(env.global_time),
        "rx": float(rx),
        "ry": float(ry),
        "gx": float(gx),
        "gy": float(gy),
        "r_rad": r_rad,
        "humans": humans,
        "min_dist": float(min_dist),
        "outcome": outcome_label,
    }


def _patched_generate_ob(self, reset, sort=False):
    global CURR_FRAMES
    ob = _ORIG_GEN_OB(self, reset=reset, sort=sort)
    occluded_indices = set()

    if OCC_MODE == "intermittent_1.5s":
        rx, ry = self.robot.get_position()
        step_idx = int(round(self.global_time / max(1e-6, self.time_step)))
        vis = ob["visible_masks"].copy()
        edges = ob["spatial_edges"].copy()

        for i, h in enumerate(self.humans):
            if i >= len(vis) or not vis[i]:
                continue
            hx, hy = h.get_position()
            dist = float(np.hypot(hx - rx, hy - ry))
            # Exact same 1.5s (6 steps) temporary occlusion every 3.5s (14 steps) for 1.2m <= dist <= 5.0m
            if 1.2 <= dist <= 5.0 and ((step_idx + i * 3) % 14) < 6:
                vis[i] = False
                edges[i, :] = 15.0
                occluded_indices.add(i)

        ob["visible_masks"] = vis
        ob["spatial_edges"] = edges
        ob["detected_human_num"] = max(1, int(np.sum(vis)))

    self._last_occluded_indices = occluded_indices

    if reset:
        CURR_FRAMES = [_snapshot_env(self, occluded_indices)]

    return ob


def _patched_step(self, *args, **kwargs):
    global CURR_FRAMES, ALL_EPISODES
    ob, reward, done, info = _ORIG_STEP(self, *args, **kwargs)

    info_obj = info.get("info", "") if isinstance(info, dict) else ""
    info_name = type(info_obj).__name__ if info_obj != "" else ""
    occluded = getattr(self, "_last_occluded_indices", set())
    CURR_FRAMES.append(_snapshot_env(self, occluded, outcome_label=info_name))

    if done:
        ALL_EPISODES.append({
            "frames": list(CURR_FRAMES),
            "outcome": info_name or str(info_obj),
        })
        CURR_FRAMES = []

    return ob, reward, done, info


CrowdSimPredRealGST.generate_ob = _patched_generate_ob
CrowdSimPredRealGST.step = _patched_step


def record_sequential(mode, num_episodes):
    global OCC_MODE, ALL_EPISODES, CURR_FRAMES
    OCC_MODE = mode
    ALL_EPISODES = []
    CURR_FRAMES = []

    model_dir = "trained_models/Ours_GST"
    test_model = "05207.pt"

    sys.argv = ["render_occlusion_gif_v3.py"]
    algo_args = import_module("trained_models.Ours_GST.arguments").get_args()
    config = import_module("trained_models.Ours_GST.configs.config").Config()
    algo_args.num_processes = 1
    config.args = algo_args

    torch.manual_seed(algo_args.seed)
    torch.cuda.manual_seed_all(algo_args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    envs = make_vec_envs(
        algo_args.env_name,
        algo_args.seed,
        1,
        algo_args.gamma,
        None,
        device,
        allow_early_resets=True,
        config=config,
        ax=None,
        test_case=-1,
        pretext_wrapper=config.env.use_wrapper,
    )

    actor_critic = Policy(
        envs.observation_space.spaces,
        envs.action_space,
        base_kwargs=algo_args,
        base=config.robot.policy,
        config=config,
    )
    load_path = os.path.join(model_dir, "checkpoints", test_model)
    actor_critic.load_state_dict(torch.load(load_path, map_location=device))
    actor_critic.base.nenv = 1
    actor_critic.to(device)
    actor_critic.eval()

    logger = logging.getLogger(f"vis_{mode}")
    logger.setLevel(logging.WARNING)

    print(f"[Sequential Rollout] mode={mode}, episodes={num_episodes} ...", flush=True)
    evaluate(actor_critic, envs, 1, device, num_episodes, logger, config, algo_args, model_dir, visualize=False)
    envs.close()

    return list(ALL_EPISODES[:num_episodes])


def _score_candidate(ep_base, ep_occ):
    """Score a (ReachGoal, Collision) pair for PPT visual impact."""
    frames_occ = ep_occ["frames"]
    col_t = frames_occ[-1]["t"]
    time_score = 10.0 - abs(col_t - 10.5)

    last_f = frames_occ[-1]
    rx, ry = last_f["rx"], last_f["ry"]
    dists = [np.hypot(h["x"] - rx, h["y"] - ry) for h in last_f["humans"]]
    culprit_idx = int(np.argmin(dists)) if dists else -1

    recent_window = frames_occ[max(0, len(frames_occ) - 9):]
    culprit_occluded_steps = 0
    if culprit_idx >= 0:
        for f in recent_window:
            if culprit_idx < len(f["humans"]) and f["humans"][culprit_idx]["occluded"]:
                culprit_occluded_steps += 1

    return time_score + culprit_occluded_steps * 4.0


def _compute_bounds(frames_a, frames_b):
    xs, ys = [], []
    for frames in (frames_a, frames_b):
        for f in frames:
            xs.extend([f["rx"], f["gx"]])
            ys.extend([f["ry"], f["gy"]])
            for h in f["humans"]:
                xs.append(h["x"])
                ys.append(h["y"])
    lo_x, hi_x = min(xs) - 1.2, max(xs) + 1.2
    lo_y, hi_y = min(ys) - 1.2, max(ys) + 1.2
    cx, cy = 0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)
    half = max(0.5 * (hi_x - lo_x), 0.5 * (hi_y - lo_y), 6.2)
    return (cx - half, cx + half), (cy - half, cy + half)


def _was_recently_occluded(frames, clamped, human_idx, lookback_steps=6):
    """Return True if human_idx was occluded within the past lookback_steps (1.5s)."""
    start = max(0, clamped - lookback_steps)
    for k in range(start, clamped):
        hs = frames[k]["humans"]
        if human_idx < len(hs) and hs[human_idx]["occluded"]:
            return True
    return False


def _draw_panel(ax, frames, idx, title, subtitle, accent_color, outcome, xlim, ylim, show_reappear=False):
    ax.clear()
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.85, zorder=0)
    ax.tick_params(colors="#64748B", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.1)

    clamped = min(idx, len(frames) - 1)
    f = frames[clamped]
    is_finished = idx >= len(frames) - 1

    # Goal marker
    ax.scatter(
        [f["gx"]], [f["gy"]],
        marker="*", s=260, color="#10B981", edgecolors="#065F46",
        linewidths=1.0, zorder=5,
    )

    # Robot historical trajectory
    traj_x = [frames[k]["rx"] for k in range(clamped + 1)]
    traj_y = [frames[k]["ry"] for k in range(clamped + 1)]
    ax.plot(traj_x, traj_y, color=accent_color, linewidth=2.3, alpha=0.8, zorder=3)

    # Robot 5.0m mid-range occlusion zone indicator
    sensor_ring = Circle(
        (f["rx"], f["ry"]), 5.0,
        fill=False, edgecolor="#94A3B8", linestyle=":", linewidth=1.0, alpha=0.65, zorder=2
    )
    ax.add_patch(sensor_ring)

    # Pedestrians
    occluded_count = 0
    reappeared_count = 0
    for i, h in enumerate(f["humans"]):
        if h["occluded"]:
            occluded_count += 1
            circ = Circle(
                (h["x"], h["y"]), h["r"],
                facecolor="#FEE2E2", edgecolor="#EF4444",
                linestyle="--", linewidth=1.6, alpha=0.82, zorder=4
            )
            ax.add_patch(circ)
            ax.text(
                h["x"], h["y"], "?",
                ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="#DC2626", zorder=6
            )
            ax.plot(
                [f["rx"], h["x"]], [f["ry"], h["y"]],
                color="#EF4444", linestyle=":", linewidth=0.85, alpha=0.35, zorder=2
            )
        else:
            just_reappeared = show_reappear and _was_recently_occluded(frames, clamped, i, lookback_steps=6)
            if just_reappeared:
                reappeared_count += 1
                halo = Circle(
                    (h["x"], h["y"]), h["r"] + 0.24,
                    facecolor="#FFEDD5", edgecolor="#EA580C",
                    linestyle="--", linewidth=1.5, alpha=0.85, zorder=3
                )
                ax.add_patch(halo)
                ax.text(
                    h["x"] + h["r"] + 0.18, h["y"] + h["r"] + 0.12, "!",
                    ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color="#C2410C", zorder=7
                )
            circ = Circle(
                (h["x"], h["y"]), h["r"],
                facecolor="#F59E0B", edgecolor="#B45309",
                linewidth=1.1, alpha=0.92, zorder=4
            )
            ax.add_patch(circ)

        speed = np.hypot(h["vx"], h["vy"])
        if speed > 0.08:
            ax.arrow(
                h["x"], h["y"], h["vx"] * 0.45, h["vy"] * 0.45,
                head_width=0.14, head_length=0.14, fc="#475569", ec="#475569",
                alpha=0.55 if h["occluded"] else 0.85, linewidth=0.9, zorder=5
            )

    # Robot body
    robot_collided = is_finished and ("Collision" in outcome)
    robot_fc = "#EF4444" if robot_collided else accent_color
    robot_ec = "#991B1B" if robot_collided else "#1E3A8A"
    robot_circ = Circle(
        (f["rx"], f["ry"]), f["r_rad"],
        facecolor=robot_fc, edgecolor=robot_ec, linewidth=1.6, zorder=7
    )
    ax.add_patch(robot_circ)

    # Collision shockwave ring
    if robot_collided:
        shock = Circle(
            (f["rx"], f["ry"]), f["r_rad"] + 0.65,
            facecolor="none", edgecolor="#EF4444", linewidth=2.8, linestyle="-", alpha=0.95, zorder=8
        )
        ax.add_patch(shock)

    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold", color="#0F172A", pad=10)

    dist_txt = f"{max(0.0, f['min_dist']):.2f} m"
    extra_txt = f" | Occ: {occluded_count} | Reapp: {reappeared_count}" if show_reappear else ""
    ax.text(
        0.025, 0.97,
        f"t = {f['t']:.2f}s  |  min dist = {dist_txt}{extra_txt}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
        fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        zorder=9,
    )

    if is_finished:
        if "ReachGoal" in outcome:
            badge_text = "REACHED GOAL (SUCCESS)"
            bg, fg, ec = "#DCFCE7", "#15803D", "#22C55E"
        elif "Collision" in outcome:
            badge_text = "COLLISION DETECTED"
            bg, fg, ec = "#FEE2E2", "#B91C1C", "#EF4444"
        else:
            badge_text = outcome.upper()
            bg, fg, ec = "#FEF3C7", "#B45309", "#F59E0B"

        ax.text(
            0.5, 0.06, badge_text,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color=fg,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=bg, edgecolor=ec, linewidth=1.6, alpha=0.96),
            zorder=10,
        )


def render_comparison(frames_base, out_base, frames_occ, out_occ, ep_idx, out_gif, out_png, fps=6):
    xlim, ylim = _compute_bounds(frames_base, frames_occ)
    max_len = max(len(frames_base), len(frames_occ))
    hold_frames = int(fps * 2.5)
    total_frames = max_len + hold_frames

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 6.3), dpi=105)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        f"GenSafeNav (CoRL 2025, Ours_GST)  |  Identical Scene (Episode #{ep_idx}): Full Visibility vs. 1.5s Occlusion",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.975
    )
    fig.text(
        0.5, 0.016,
        "Blue: Robot  |  Green Star: Goal  |  Amber: Visible  |  Red Dashed (?): Occluded (1.5s)  |  Orange Halo (!): Just Reappeared (<1.5s, calibration lagging)",
        ha="center", va="bottom", fontsize=8.4, color="#475569"
    )
    plt.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.10, wspace=0.14)

    def update(frame_idx):
        _draw_panel(
            ax_l, frames_base, frame_idx,
            title="Baseline: Full Visibility (Original Paper)",
            subtitle="Continuous observation -> smooth safe navigation",
            accent_color="#2563EB",
            outcome=out_base,
            xlim=xlim, ylim=ylim,
            show_reappear=False,
        )
        _draw_panel(
            ax_r, frames_occ, frame_idx,
            title="Stress Test: 1.5s Intermittent Occlusion",
            subtitle="Same weight (05207.pt) -> lagging prediction after reappearance",
            accent_color="#2563EB",
            outcome=out_occ,
            xlim=xlim, ylim=ylim,
            show_reappear=True,
        )

    key_idx = max(len(frames_occ) - 1, 0)
    update(key_idx)
    fig.savefig(out_png, dpi=150, facecolor="#FFFFFF")
    print(f"[Saved Keyframe] {out_png}", flush=True)

    print(f"[Rendering GIF] {total_frames} frames @ {fps} fps -> {out_gif} ...", flush=True)
    anim = FuncAnimation(fig, update, frames=total_frames, interval=int(1000 / fps), repeat=True)
    anim.save(out_gif, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"[Done] GIF saved to: {out_gif}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Auto-find best ReachGoal-vs-Collision episode with Just-Reappeared halo.")
    parser.add_argument("--scan", type=int, default=20, help="Number of sequential episodes to scan (default: 20)")
    parser.add_argument("--top", type=int, default=2, help="How many top collision-vs-success GIFs to render (default: 2)")
    parser.add_argument("--fps", type=int, default=6, help="GIF frame rate (default: 6 = 1.5x real-time)")
    args = parser.parse_args()

    eps_base = record_sequential("none", args.scan)
    eps_occ = record_sequential("intermittent_1.5s", args.scan)

    candidates = []
    for i in range(min(len(eps_base), len(eps_occ))):
        ob, oo = eps_base[i]["outcome"], eps_occ[i]["outcome"]
        if "ReachGoal" in ob and "Collision" in oo:
            score = _score_candidate(eps_base[i], eps_occ[i])
            col_t = eps_occ[i]["frames"][-1]["t"]
            candidates.append((score, i, col_t))

    if not candidates:
        print("[Warn] No (ReachGoal vs Collision) pair found in scan window. Try --scan 50.", flush=True)
        return

    candidates.sort(key=lambda x: x[0], reverse=True)
    print("\n=== Matched (Left=Success, Right=Collision) Episodes Ranked for PPT ===", flush=True)
    for rank, (sc, idx, ct) in enumerate(candidates, 1):
        print(f"  #{rank}: Episode {idx} | Collision at t={ct:.2f}s | Visual Impact Score={sc:.1f}", flush=True)

    for rank, (sc, idx, ct) in enumerate(candidates[:args.top], 1):
        out_gif = f"ppt_v3_rank{rank}_ep{idx}_collision_compare.gif"
        out_png = f"ppt_v3_rank{rank}_ep{idx}_collision_keyframe.png"
        render_comparison(
            eps_base[idx]["frames"], eps_base[idx]["outcome"],
            eps_occ[idx]["frames"], eps_occ[idx]["outcome"],
            idx, out_gif, out_png, fps=args.fps
        )


if __name__ == "__main__":
    main()