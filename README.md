# Occlusion-Duration-Aware Constrained RL for Anti-Spill Wheeled Food-Delivery Navigation

[[https://img.shields.io/badge/Preprint-PDF-b31b1b.svg]](routeA_antispill_benchmark/occlusion_aware_delivery_nav_preprint.pdf)
[[https://img.shields.io/badge/Simulator-MuJoCo%204.1-blue.svg]](https://mujoco.org/)
[[https://img.shields.io/badge/Framework-Gymnasium%20%2B%20SB3-green.svg]](https://stable-baselines3.readthedocs.io/)

Official MuJoCo 4.1 benchmark, training/evaluation scripts, and 600-rollout raw data for:

> **Occlusion-Duration-Aware Constrained Reinforcement Learning for Anti-Spill Wheeled Food-Delivery Navigation**  
> Zimo Yang, Dec. 2026 — [Paper PDF](routeA_antispill_benchmark/occlusion_aware_delivery_nav_preprint.pdf) · [Project Website](https://clearyzm.github.io/personal-website/) · [Benchmark Folder](routeA_antispill_benchmark/)

## Key Results (3 Training Seeds × 50 Paired Eval Seeds = 150 Rollouts/Method)

| Method | Success (%) ↑ | Ped Collision (%) ↓ | Min Clearance (m) ↑ | Peak Slosh (°) ↓ | Spill >18° (%) ↓ | Travel Time (s) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unconstrained PPO | 92.67 ± 1.15 | 7.33 ± 1.15 | 0.73 ± 0.04 | 41.37 ± 1.42 | 100.00 ± 0.00 | **4.68 ± 0.11** |
| Safe+Slosh PPO-Lag (No Mem) | 89.33 ± 11.55 | 4.00 ± 0.00 | **0.96 ± 0.06** | 19.57 ± 0.71 | 50.67 ± 16.17 | 4.81 ± 0.23 |
| Frame-Stack PPO-Lag (4-Frm) | **93.33 ± 4.62** | 6.67 ± 4.62 | 0.88 ± 0.03 | 21.64 ± 4.50 | 60.67 ± 31.26 | 4.92 ± 0.19 |
| **Ours (Bounded Occ-Mem + Dual PPO-Lag)** | 91.33 ± 5.03 | **2.67 ± 2.31** | **0.96 ± 0.03** | **18.73 ± 2.79** | **45.33 ± 30.02** | **4.83 ± 0.04** |

[routeA_antispill_benchmark/fig_routeA_4way.png]

## Quick Reproduction

```bash
cd routeA_antispill_benchmark
pip install -r requirements.txt
python restaurant_env.py        # Physics & occlusion sanity check
python train_routeA.py          # Train 4 methods x 3 seeds (101, 202, 303)
python eval_routeA.py           # Paired evaluation on Eval Seeds 1000-1049
```

Raw per-episode evaluation logs are archived in `routeA_antispill_benchmark/routeA_3seed_raw.json`.

## Citation

```bibtex
@article{yang2026occlusion,
  title={Occlusion-Duration-Aware Constrained Reinforcement Learning for Anti-Spill Wheeled Food-Delivery Navigation},
  author={Yang, Zimo},
  year={2026},
  note={Preprint. Code: [https://github.com/clearyzm/mujoco-occlusion-nav](https://github.com/clearyzm/mujoco-occlusion-nav)}
}
```

---
# MuJoCo 遮挡导航展示 v10
## Interactive 3D Showcase (`v26`)

- **Live Online 3D Studio**: [Launch MuJoCo Occlusion Studio v26 ↗](https://clearyzm.github.io/personal-website/occlusion-demo-v26/index.html)
- **Active-Observation Comparison**: [Closed-Loop Evidence Page ↗](https://clearyzm.github.io/personal-website/occlusion-demo-v26/evidence/closed-loop.html)
- **Offline Single-File Download**: [Release v26 (`MuJoCo_v26_Offline.html`) ↗](https://github.com/clearyzm/mujoco-occlusion-nav/releases/tag/v26)

> **Scope Note**: `v26` is a visual presentation upgrade (rebuilt 3D delivery robot, restaurant interior, articulated pedestrian silhouettes, camera/top-down controls, and M/N video player) built on the exact same frozen D/E, M/N, and v24 experimental logs (verified via SHA-256). No new algorithm improvement claims are introduced.
## 先看展示

下载独立文件 `Occlusion_Studio_v10.html`，用桌面版 Chrome 或 Edge 打开。网页离线运行，无需安装 MuJoCo。它回放已经实际运行的闭环实验，不是在浏览器中重新运行物理仿真。打开大文件时稍等片刻。

1. 默认进入多人场景的自主探索。点击“预测减速”，观察蓝色最近观测、琥珀色预测范围与当前动作之间的关系。
2. 选择“遮挡后折返”，点击折返事件。评估视角显示实际折返；机器人侧仍可能只有旧观测。两者不混用。
3. 切换局部绕行场景，选择继续运动 / 850，播放至结尾：机器人绕过隔断，低速接近目标并停稳。绿色虚线为已知地图参考路线。
4. 可暂停、步进、拖动时间、切换全景与机器人机位，开关真值、选定跟踪焦点；深度按钮显示实际相机深度图。D/E 比较使用同一回放时钟；局部绕行 L 独立展示。

`Occlusion_Studio_v10_Demo.mp4` 是实际日志制作的两段视频：多人遮挡 1 倍速，绕行停车 2 倍速；章节末尾有停帧。主画面为日志重建，右侧为真实 MuJoCo 相机输入。视频不会代替独立实验结果。

## 本轮改动

只在 L 的终点接近段增加 0.03、0.06、0.10 等低速候选，并使预测轨迹包含减速停车。风险阈值仍为 0.12；成功条件仍为距目标小于 0.12 米、平面速度低于 0.04 米/秒持续 0.45 秒。未放宽到达判据，未写死成功轨迹。

850/continue 是先验证的已知失败：由原来的 40.05 秒超时，变为 31.35 秒到达。固定代码后扩展至其他行为和种子851，总共6例到达。每例仍有一次近失；这是小样本开发验证，不能称安全保证。详见 RESULTS_v10.md。

已有 D/E 测试12回合保留且未重跑。E的身份切换较少，但平均等待和结束时间更长。54条历史展示日志也保留。页面共有72条记录，不能把不同场景和版本混作一个公平排名。

## 安装与运行

建议 Python 3.12，先解压项目，打开终端进入 `navigation_stage10` 文件夹。依赖安装会联网下载。

```bash
python -m venv .venv
```

Windows PowerShell：`.venv\Scripts\Activate.ps1`；若系统不允许激活，可直接用 `.venv\Scripts\python.exe` 替换后面的 `python`。macOS/Linux：`source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-showcase.txt
python -m playwright install chromium
python -c "import mujoco; print(mujoco.__version__)"
```

Linux 无显示服务器时设置 `export MUJOCO_GL=egl`；本次使用CPU软件渲染。Windows通常不用设置此变量。若Linux缺系统图形库，按实际报错安装对应 EGL/GL 库。视频导出还需要系统 `ffmpeg` 与中文字体（可通过 `OCCLUSION_FONT` 指向字体文件）。这些是重新生成视频所需，直接看交付HTML/MP4不需要。

### 查看已有结果，不重跑实验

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
python export_refinement_demo.py
```

`audit_refinement.py` 只从已保存的公共观测重算动作，不执行新的物理实验。`verify_refinement_recordings.py` 从原始RGB-D重新生成检测和自由空间证据。构建脚本会生成 `showcase/Occlusion_Studio_v10.html`，不需要外部网页资源。首次页面验证会启动无头 Chromium。

### 运行一个新案例

```bash
python run_motion_pilot.py --behaviors continue --seed 852
```

它生成真实闭环日志，约需数分钟，取决于CPU和渲染能力。已存在的同名回合会拒绝覆盖。随后执行 `python build_crowd_showcase.py` 可更新页面。此时固定72条记录的交付UI测试不再适用于扩展后的记录数。

如果要原样复现850/851，请先复制整个项目作为新的工作副本，并在副本中将 `results/motion` 改名保存，再运行：

```bash
python run_motion_pilot.py --behaviors continue --seed 850
python run_motion_pilot.py --behaviors stop reverse --seed 850
python run_motion_pilot.py --seed 851
```

原始交付结果不要覆盖。`run_refinement_batch.py` 是D/E批量入口，本轮无需再次运行。跨操作系统/渲染后端可能有数值差异，不保证逐位相同。

## 文件结构与证据

- `local_motion.py`：速度与转向采样、终点低速候选、停车预测。
- `static_route.py`、`motion_physics.py`：已知地图参考路线、轮式运动反馈。
- `conservative_policy.py`、`refined_policy.py`：E/D跟踪与风险处理。
- `crowd_sensor.py`、`depth_evidence.py`：真实图像的受控颜色检测、深度自由空间证据。
- `results/test`：冻结的D/E测试、完整精度轨迹、指标、源代码哈希；830有原始RGB-D，831只保存轨迹与图像回放。
- `results/motion`：修复后6例、完整轨迹、RGB-D、XML、终点修复代码哈希。
- `results/motion_before_terminal_fix`：3例终点超时及修复前源码；`motion_routing_initial`、`motion_initial`：更早失败。
- `results/*checks.json`、`results/test/prediction_checks.json`：实际审计和UI检查。
- `showcase`：独立HTML的源代码、第三方Three.js及许可、视频导出清单。

为控制项目大小，ZIP不重复包含生成的HTML、视频、预览，以及早期失败的RGB-D数组和重复相机图像集；失败的完整轨迹、指标和修复前源码保留。此前完整工作检查点仍可单独保留作历史备份。当前测试与修复后试验的原始RGB-D保留。

## 能说明什么

系统已展示“观察—遮挡记忆—预测风险—减速/恢复”以及带转向的局部绕行和停车。策略读取观测、历史、内部估计和声明的已知静态地图；完整人物真值用于独立评分与回放。界面中“同帧不计遮挡轨迹”是诊断性动作重算，不能当作另一个完整闭环实验。

限制：受控青色检测不是通用行人检测；无外观重识别；理想定位和标定；脚本人物；风险分数不是碰撞概率；局部绕行中七名配角静止。尚未实现约束强化学习、真实硬件和未知餐厅泛化。本轮重点是可复查的演示与终点故障修复。
---

## CoRL 2025 Baseline Reproduction & Temporary Occlusion Stress Test (`GenSafeNav`)

To empirically validate whether temporary pedestrian occlusion degrades state-of-the-art safe crowd navigation, I locally reproduced the official CoRL 2025 baseline [**GenSafeNav**](https://github.com/tasl-lab/GenSafeNav) (Yao et al., PMLR 305:4206–4225) on an RTX 4060 GPU across all 4 official pretrained models (1,000 full-visibility episodes), and then ran a non-destructive 300-episode temporary occlusion stress test on the best-performing `Ours_GST` (`05207.pt`) model.

<img src="./gensafenav_ep6_occlusion_compare.gif" alt="GenSafeNav Episode 6 Occlusion Comparison" width="100%" />

*Episode #6 side-by-side comparison using the identical scene and pretrained weight (`05207.pt`). Left (full visibility): smooth safe navigation to the goal. Right (1.5s intermittent occlusion at 1.2–5.0 m): trajectory prediction and DtACI risk calibration lag upon pedestrian reappearance (orange dashed `!`), causing a collision at `t = 5.75s`.*

### Stress-Test Summary (`Ours_GST`, 100 Episodes per Regime)

| Regime | Success Rate (SR) | Collision Rate (CR) | Timeout | Future Trajectory Intrusion | Min Dist (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `none` (Original Full Visibility) | **98.00%** | **2.00%** | 0.00% | 2.92% | 0.4277 |
| `partition` (4m Static Partition) | 97.00% | 3.00% | 0.00% | 2.89% | 0.4407 |
| `intermittent_1.5s` (1.5s / 3.5s, 1.2–5.0m) | **84.00%** | **16.00% (8×)** | 0.00% | **8.42% (2.9×)** | 0.3836 |

### Files Included in This Repository
- `test_occlusion_stress.py`: Non-destructive runtime monkey-patch for `CrowdSimPredRealGST.generate_ob` injecting static partition and 1.5s intermittent occlusion while keeping official collision scoring unchanged.
- `render_occlusion_gif_v3.py`: Sequential rollout recorder and side-by-side PPT/web GIF renderer highlighting occluded (`?`) and just-reappeared (`!`) pedestrians.
- `gensafenav_ep6_occlusion_compare.gif`: Rendered Episode #6 failure-mode comparison used in my research showcase and presentation slides.

### Quick Reproduction (inside the `GenSafeNav` environment)
```bash
# Place test_occlusion_stress.py and render_occlusion_gif_v3.py in the GenSafeNav root directory:
python3 test_occlusion_stress.py
python3 render_occlusion_gif_v3.py --scan 20 --top 2 --fps 6
