import logging
import os
import sys
import numpy as np
import torch
from importlib import import_module

from rl.networks.envs import make_vec_envs
from rl.evaluation import evaluate
from rl.networks.model import Policy
from crowd_sim.envs.crowd_sim_pred_real_gst import CrowdSimPredRealGST

OCC_MODE = "partition"
_ORIG_GEN_OB = CrowdSimPredRealGST.generate_ob


def _seg_crosses_partition(rx, ry, hx, hy, px1=-2.0, px2=2.0, py=0.0):
    """Return True if line of sight (robot -> human) crosses partition y=py, x in [px1, px2]."""
    if (ry - py) * (hy - py) >= 0:
        return False
    t = (py - ry) / (hy - ry)
    ix = rx + t * (hx - rx)
    return px1 <= ix <= px2


def _patched_generate_ob(self, reset, sort=False):
    ob = _ORIG_GEN_OB(self, reset=reset, sort=sort)
    if OCC_MODE == "none":
        return ob

    rx, ry = self.robot.get_position()
    step_idx = int(round(self.global_time / max(1e-6, self.time_step)))
    vis = ob['visible_masks'].copy()
    edges = ob['spatial_edges'].copy()

    for i, h in enumerate(self.humans):
        if i >= len(vis) or not vis[i]:
            continue
        hx, hy = h.get_position()
        dist = float(np.hypot(hx - rx, hy - ry))
        occluded = False
        if OCC_MODE == "partition":
            occluded = _seg_crosses_partition(rx, ry, hx, hy)
        elif OCC_MODE == "intermittent_1.5s":
            # Staggered 1.5s (6 steps) temporary occlusion every 3.5s (14 steps) for mid-range humans
            if 1.2 <= dist <= 5.0 and ((step_idx + i * 3) % 14) < 6:
                occluded = True
        if occluded:
            vis[i] = False
            edges[i, :] = 15.0

    ob['visible_masks'] = vis
    ob['spatial_edges'] = edges
    ob['detected_human_num'] = max(1, int(np.sum(vis)))
    return ob


CrowdSimPredRealGST.generate_ob = _patched_generate_ob


def run_mode(mode, test_size=100):
    global OCC_MODE
    OCC_MODE = mode
    model_dir = 'trained_models/Ours_GST'
    test_model = '05207.pt'

    sys.argv = ['test_occlusion_stress.py']
    algo_args = import_module('trained_models.Ours_GST.arguments').get_args()
    config = import_module('trained_models.Ours_GST.configs.config').Config()
    algo_args.num_processes = 1
    config.args = algo_args

    torch.manual_seed(algo_args.seed)
    torch.cuda.manual_seed_all(algo_args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env_name = algo_args.env_name
    envs = make_vec_envs(
        env_name, algo_args.seed, 1, algo_args.gamma, None, device,
        allow_early_resets=True, config=config, ax=None,
        test_case=-1, pretext_wrapper=config.env.use_wrapper
    )

    actor_critic = Policy(
        envs.observation_space.spaces, envs.action_space,
        base_kwargs=algo_args, base=config.robot.policy, config=config
    )
    load_path = os.path.join(model_dir, 'checkpoints', test_model)
    actor_critic.load_state_dict(torch.load(load_path, map_location=device))
    actor_critic.base.nenv = 1
    actor_critic.to(device)
    actor_critic.eval()

    logger = logging.getLogger(f'occ_{mode}')
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter(f'[{mode}] %(message)s'))
        logger.addHandler(sh)

    print(f"\n================ OCCLUSION STRESS: {mode} ({test_size} episodes) ================", flush=True)
    evaluate(actor_critic, envs, 1, device, test_size, logger, config, algo_args, model_dir, visualize=False)
    envs.close()


if __name__ == '__main__':
    for m in ['partition', 'intermittent_1.5s']:
        run_mode(m, test_size=100)