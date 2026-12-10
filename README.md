# Occlusion-Duration-Aware Constrained RL for Anti-Spill Wheeled Food-Delivery Navigation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25041458.svg)](https://doi.org/10.5281/zenodo.25041458)
[![IEEE RA-L](https://img.shields.io/badge/IEEE%20RA--L-Under%20Review%20(26--8010)-00629B.svg)](https://doi.org/10.5281/zenodo.25041458)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](routeA_antispill_benchmark/occlusion_aware_delivery_nav_preprint.pdf)
[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo%204.1-blue.svg)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Framework-Gymnasium%20%2B%20SB3-green.svg)](https://stable-baselines3.readthedocs.io/)

Official MuJoCo 4.1 benchmark, training/evaluation scripts, 600-rollout raw data, and interactive occlusion-navigation showcase for:

> **Occlusion-Duration-Aware Constrained Reinforcement Learning for Anti-Spill Wheeled Food-Delivery Navigation**  
> [Zimo Yang](https://orcid.org/0009-0005-3201-7557), Dec. 2026 — Under Review at *IEEE Robotics and Automation Letters (RA-L)* (Manuscript ID: `26-8010`) · [Zenodo Preprint (DOI)](https://doi.org/10.5281/zenodo.25041458) · [Paper PDF](routeA_antispill_benchmark/occlusion_aware_delivery_nav_preprint.pdf) · [Project Website](https://clearyzm.github.io/personal-website/) · [Benchmark Folder](routeA_antispill_benchmark/)

---

## 1. Anti-Spill Blind-Corner Benchmark (MuJoCo 4.1, Route A)

### Key Results (3 Training Seeds × 50 Paired Eval Seeds = 150 Rollouts/Method)

| Method | Success (%) ↑ | Ped Collision (%) ↓ | Min Clearance (m) ↑ | Peak Slosh (°) ↓ | Spill >18° (%) ↓ | Travel Time (s) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained PPO | 92.67 ± 1.15 | 7.33 ± 1.15 | 0.73 ± 0.04 | 41.37 ± 1.42 | 100.00 ± 0.00 | **4.68 ± 0.11** |
| Safe+Slosh PPO-Lag (No Mem) | 89.33 ± 11.55 | 4.00 ± 0.00 | **0.96 ± 0.06** | 19.57 ± 0.71 | 50.67 ± 16.17 | 4.81 ± 0.23 |
| Frame-Stack PPO-Lag (4-Frm) | **93.33 ± 4.62** | 6.67 ± 4.62 | 0.88 ± 0.03 | 21.64 ± 4.50 | 60.67 ± 31.26 | 4.92 ± 0.19 |
| **Ours (Bounded Occ-Mem + Dual PPO-Lag)** | 91.33 ± 5.03 | **2.67 ± 2.31** | **0.96 ± 0.03** | **18.73 ± 2.79** | **45.33 ± 30.02** | **4.83 ± 0.04** |

<img src="./routeA_antispill_benchmark/fig_routeA_4way.png" alt="Multi-Seed 4-Way Benchmark" width="100%" />

### Quick Reproduction

```bash
cd routeA_antispill_benchmark
pip install -r requirements.txt
python restaurant_env.py        # Physics & occlusion sanity check
python train_routeA.py          # Train 4 methods x 3 seeds (101, 202, 303)
python eval_routeA.py           # Paired evaluation on Eval Seeds 1000-1049
```

Raw per-episode evaluation logs (600 rollouts) and summary tables are archived in `routeA_antispill_benchmark/routeA_3seed_raw.json` and `routeA_antispill_benchmark/routeA_3seed_summary.md`.

### Citation

```bibtex
@article{yang2026occlusion,
  title={Occlusion-Duration-Aware Constrained Reinforcement Learning for Anti-Spill Wheeled Food-Delivery Navigation},
  author={Yang, Zimo},
  year={2026},
  doi={10.5281/zenodo.25041458},
  url={https://doi.org/10.5281/zenodo.25041458},
  note={Preprint on Zenodo (DOI: 10.5281/zenodo.25041458); under review at IEEE Robotics and Automation Letters (RA-L), Manuscript ID: 26-8010. Code: https://github.com/clearyzm/mujoco-occlusion-nav}
}
```

---

## 2. CoRL 2025 Baseline Reproduction & Temporary Occlusion Stress Test (`GenSafeNav`)

To empirically validate whether temporary pedestrian occlusion degrades state-of-the-art safe crowd navigation, I locally reproduced the official CoRL 2025 baseline [**GenSafeNav**](https://github.com/tasl-lab/GenSafeNav) (Yao et al., PMLR 305:4206–4225) on an RTX 4060 GPU across all 4 official pretrained models (1,000 full-visibility episodes), and then ran a non-destructive 300-episode temporary occlusion stress test on the best-performing `Ours_GST` (`05207.pt`) model.

<img src="./gensafenav_ep6_occlusion_compare.gif" alt="GenSafeNav Episode 6 Occlusion Comparison" width="100%" />

*Episode #6 side-by-side comparison using the identical scene and pretrained weight (`05207.pt`). Left (full visibility): smooth safe navigation to the goal. Right (1.5 s intermittent occlusion at 1.2–5.0 m): trajectory prediction and DtACI risk calibration lag upon pedestrian reappearance (orange dashed `!`), causing a collision at `t = 5.75 s`.*

### Stress-Test Summary (`Ours_GST`, 100 Episodes per Regime)

| Regime | Success Rate (SR) | Collision Rate (CR) | Timeout | Future Trajectory Intrusion | Min Dist (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `none` (Original Full Visibility) | **98.00%** | **2.00%** | 0.00% | 2.92% | 0.4277 |
| `partition` (4m Static Partition) | 97.00% | 3.00% | 0.00% | 2.89% | 0.4407 |
| `intermittent_1.5s` (1.5s / 3.5s, 1.2–5.0m) | **84.00%** | **16.00% (8×)** | 0.00% | **8.42% (2.9×)** | 0.3836 |

### Files & Reproduction (inside the `GenSafeNav` environment)

- `test_occlusion_stress.py`: Non-destructive runtime monkey-patch for `CrowdSimPredRealGST.generate_ob` injecting static partition and 1.5 s intermittent occlusion while keeping official collision scoring unchanged.
- `render_occlusion_gif_v3.py`: Sequential rollout recorder and side-by-side GIF renderer highlighting occluded (`?`) and just-reappeared (`!`) pedestrians.
- `gensafenav_ep6_occlusion_compare.gif`: Rendered Episode #6 failure-mode comparison.

```bash
# Place test_occlusion_stress.py and render_occlusion_gif_v3.py in the GenSafeNav root directory:
python3 test_occlusion_stress.py
python3 render_occlusion_gif_v3.py --scan 20 --top 2 --fps 6
```

---

## 3. Interactive 3D Occlusion Showcase (`v26` / Stage `v10` Archive)

- **Live Online 3D Studio**: [Launch MuJoCo Occlusion Studio v26 ↗](https://clearyzm.github.io/personal-website/occlusion-demo-v26/index.html)
- **Active-Observation Comparison**: [Closed-Loop Evidence Page ↗](https://clearyzm.github.io/personal-website/occlusion-demo-v26/evidence/closed-loop.html)
- **Offline Single-File Download**: [Release v26 (`MuJoCo_v26_Offline.html`) ↗](https://github.com/clearyzm/mujoco-occlusion-nav/releases/tag/v26)

> **Scope Note**: `v26` is a visual presentation upgrade (rebuilt 3D delivery robot, restaurant interior, articulated pedestrian silhouettes, camera/top-down controls, and M/N video player) built on the exact same frozen D/E, M/N, and v24 experimental logs (verified via SHA-256). No new algorithm improvement claims are introduced.

<details>
<summary><b>Click to expand Stage v10 / Interactive Showcase Documentation & Verification Commands</b></summary>

### Overview & Key Updates (`v10`)
- **Offline Interactive Replay**: `Occlusion_Studio_v10.html` replays frozen closed-loop MuJoCo experiments directly in desktop Chrome/Edge without requiring a local MuJoCo installation. It supports multi-agent occlusion exploration, post-occlusion reversal inspection, local detour playback (`850/continue`), top-down/robot camera switching, ground-truth toggles, and live depth-camera inspection.
- **Terminal-Approach Fix**: Added low-speed terminal candidates (`0.03`, `0.06`, `0.10 m/s`) and stopping-trajectory rollouts for local detour `L` while keeping the risk threshold (`0.12`) and goal-stopping criteria (`< 0.12 m` distance, `< 0.04 m/s` planar speed for `0.45 s`) unchanged. Across 6 verified runs (`850/851`), `850/continue` improved from a `40.05 s` timeout to reaching the goal in `31.35 s` (see `RESULTS_v10.md`).
- **Frozen Archive**: Preserves 12 frozen D/E episodes and 54 historical showcase logs (72 total records; cross-version records are not mixed for ranking).

### Installation & Audit Commands (Python 3.12)

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-showcase.txt
python -m playwright install chromium
python -c "import mujoco; print(mujoco.__version__)"
```

Verify existing frozen results without re-running physics:

```bash
python -m unittest discover -p 'test_*.py'
python analyze_refinement.py
python audit_refinement.py
python verify_refinement_recordings.py
python build_crowd_showcase.py
python verify_refinement_ui.py
python verify_playback.py
python plot_results.py
python plot_terminal_fix.py
```

Run a new local detour episode:

```bash
python run_motion_pilot.py --behaviors continue --seed 852
```

### Repository Layout (Stage `v10`)
- `local_motion.py`, `static_route.py`, `motion_physics.py`: Velocity/steering sampling, reference routing, and wheeled motion feedback.
- `conservative_policy.py`, `refined_policy.py`: E/D tracking and occlusion risk handling.
- `crowd_sensor.py`, `depth_evidence.py`: Controlled color detection and depth free-space evidence.
- `results/test`, `results/motion`, `results/motion_before_terminal_fix`: Frozen trajectories, metrics, RGB-D evidence, and source hashes.
- `showcase/`: Offline HTML viewer source, Three.js dependencies, and video export manifest.

### Scope & Limitations (Stage `v10` Showcase)
Controlled cyan detection (not general pedestrian detection), no appearance re-ID, ideal localization/calibration, scripted pedestrians, and heuristic risk scores (not calibrated collision probabilities). Constrained RL training and multi-seed evaluation are implemented separately in Section 1 (`routeA_antispill_benchmark/`).

</details>
