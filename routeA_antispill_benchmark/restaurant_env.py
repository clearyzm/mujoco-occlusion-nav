"""
Restaurant Blind-Corner Occlusion-Aware Safe Delivery Benchmark Environment (MuJoCo 4.x).
Planar 3-DOF non-holonomic wheeled base + real spinning differential wheels + 3D rigid-body
contacts + 3D raycast LiDAR + temporary blind-corner pedestrian occlusion + 2D liquid-slosh model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


WHEEL_RADIUS = 0.095
WHEEL_BASE = 0.44
ROBOT_RADIUS = 0.25
PED_RADIUS = 0.22
NUM_LIDAR_RAYS = 12
LIDAR_MAX_RANGE = 7.0

# 2D Liquid-Slosh damped pendulum oscillator (soup bowl on top tray)
SLOSH_WN = 11.5
SLOSH_ZETA = 0.24
SLOSH_L_EFF = 0.075

# Safety & Anti-Spill thresholds (for Dual-Constraint PPO-Lagrangian)
SAFE_CLEARANCE_M = 0.95
SLOSH_LIMIT_DEG = 16.0


def build_restaurant_mjcf() -> str:
    return """<mujoco model="wheeled_occlusion_benchmark">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.01" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.78 0.78 0.76" ambient="0.38 0.38 0.37" specular="0.22 0.22 0.22"/>
    <rgba haze="0.12 0.16 0.22 1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.83 0.86 0.91" width="512" height="512"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.94 0.92 0.88" rgb2="0.89 0.86 0.81"
             width="512" height="512" mark="edge" markrgb="0.82 0.79 0.74"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="16 16" texuniform="true" reflectance="0.05"/>
    <material name="wall_mat" rgba="0.34 0.38 0.45 1"/>
    <material name="wood_mat" rgba="0.60 0.44 0.30 1"/>
    <material name="wood_dark_mat" rgba="0.36 0.26 0.18 1"/>
    <material name="glass_mat" rgba="0.68 0.84 0.92 0.36"/>
    <material name="table_top_mat" rgba="0.95 0.91 0.85 1"/>
    <material name="chair_mat" rgba="0.26 0.37 0.48 1"/>
    <material name="robot_body_mat" rgba="0.95 0.96 0.98 1"/>
    <material name="robot_dark_mat" rgba="0.15 0.18 0.24 1"/>
    <material name="robot_led_mat" rgba="0.12 0.78 0.96 1"/>
    <material name="tray_mat" rgba="0.98 0.97 0.94 1"/>
    <material name="bowl_mat" rgba="0.12 0.58 0.46 1"/>
    <material name="wheel_mat" rgba="0.10 0.11 0.13 1"/>
    <material name="spoke_mat" rgba="0.97 0.74 0.16 1"/>
    <material name="goal_mat" rgba="0.12 0.76 0.44 0.72"/>
    <material name="ped0_mat" rgba="0.92 0.38 0.16 1"/>
  </asset>

  <worldbody>
    <light pos="2.8 1.0 6.8" dir="0 0 -1" directional="true" diffuse="0.90 0.88 0.85"/>
    <geom name="floor" type="plane" size="10 10 0.1" material="floor_mat" contype="0" conaffinity="0"/>

    <!-- Outer restaurant walls -->
    <geom name="wall_south" type="box" pos="3.2 -2.2 0.65" size="3.8 0.10 0.65" material="wall_mat"/>
    <geom name="wall_north" type="box" pos="3.2 4.0 0.65" size="3.8 0.10 0.65" material="wall_mat"/>
    <geom name="wall_west"  type="box" pos="-0.5 0.9 0.65" size="0.10 3.20 0.65" material="wall_mat"/>
    <geom name="wall_east"  type="box" pos="6.9 0.9 0.65" size="0.10 3.20 0.65" material="wall_mat"/>

    <!-- L-shaped blind-corner screen with an upstream open sightline gap (creates realistic temporary occlusion!)
         Robot glances pedestrian through the gap near start, loses sight behind the corner screen, then exits blind corner. -->
    <geom name="partition_south_west" type="box" pos="0.25 0.62 0.68" size="0.80 0.08 0.68" material="wood_mat"/>
    <!-- Gap x in [1.05, 1.85] has low glass only (visual sightline passes over it at z=0.55) -->
    <geom name="partition_gap_curb"   type="box" pos="1.45 0.62 0.16" size="0.40 0.06 0.16" material="wood_dark_mat"/>
    <geom name="partition_gap_glass"  type="box" pos="1.45 0.62 0.95" size="0.40 0.02 0.60" material="glass_mat" contype="0" conaffinity="0"/>
    <!-- Opaque blind-corner wooden screen (blocks sightline & LiDAR right before the corner) -->
    <geom name="partition_south_face" type="box" pos="2.40 0.62 0.68" size="0.56 0.08 0.68" material="wood_mat"/>
    <geom name="partition_east_face"  type="box" pos="2.88 2.28 0.68" size="0.08 1.72 0.68" material="wood_mat"/>
    <geom name="partition_glass_s"    type="box" pos="2.40 0.62 1.52" size="0.56 0.03 0.18" material="glass_mat" contype="0" conaffinity="0"/>
    <geom name="partition_glass_e"    type="box" pos="2.88 2.28 1.52" size="0.03 1.72 0.18" material="glass_mat" contype="0" conaffinity="0"/>

    <!-- Decorative booth behind partition -->
    <geom name="deco_table_top" type="box" pos="1.15 2.35 0.72" size="0.60 0.42 0.03" material="table_top_mat" contype="0" conaffinity="0"/>
    <geom name="deco_table_leg" type="cylinder" pos="1.15 2.35 0.35" size="0.06 0.35" material="wood_dark_mat" contype="0" conaffinity="0"/>

    <!-- Lower-right dining table -->
    <geom name="mid_table_top"  type="box" pos="5.75 -1.35 0.72" size="0.58 0.40 0.03" material="table_top_mat"/>
    <geom name="mid_table_leg1" type="cylinder" pos="5.30 -1.05 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="mid_table_leg2" type="cylinder" pos="6.20 -1.05 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="mid_table_leg3" type="cylinder" pos="5.30 -1.65 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="mid_table_leg4" type="cylinder" pos="6.20 -1.65 0.35" size="0.04 0.35" material="wood_dark_mat"/>

    <!-- TARGET DINING TABLE (Delivery drop-off pad is right beside this table) -->
    <geom name="target_table_top"  type="box" pos="5.85 2.45 0.72" size="0.55 0.60 0.035" material="table_top_mat"/>
    <geom name="target_table_leg1" type="cylinder" pos="5.40 1.98 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="target_table_leg2" type="cylinder" pos="6.30 1.98 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="target_table_leg3" type="cylinder" pos="5.40 2.92 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="target_table_leg4" type="cylinder" pos="6.30 2.92 0.35" size="0.04 0.35" material="wood_dark_mat"/>
    <geom name="target_chair_n" type="box" pos="5.85 3.26 0.24" size="0.22 0.18 0.24" material="chair_mat"/>
    <geom name="target_chair_s" type="box" pos="5.85 1.64 0.24" size="0.22 0.18 0.24" material="chair_mat"/>
    <geom name="target_plate_1" type="cylinder" pos="5.68 2.45 0.75" size="0.11 0.012" material="tray_mat" contype="0" conaffinity="0"/>
    <geom name="target_plate_2" type="cylinder" pos="6.02 2.45 0.75" size="0.11 0.012" material="tray_mat" contype="0" conaffinity="0"/>

    <site name="goal_site" type="cylinder" pos="4.65 2.45 0.01" size="0.48 0.01" material="goal_mat"/>

    <!-- Wheeled Food-Delivery Robot: Planar 3-DOF base + spinning differential wheels -->
    <body name="robot_base" pos="0 0 0.095">
      <joint name="base_x"   type="slide" axis="1 0 0" damping="2.0"/>
      <joint name="base_y"   type="slide" axis="0 1 0" damping="2.0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="0.8"/>
      <inertial pos="0 0 0.18" mass="12.0" diaginertia="0.28 0.28 0.32"/>

      <geom name="chassis_skirt" type="cylinder" pos="0 0 0.055" size="0.21 0.065" material="robot_dark_mat"/>
      <geom name="chassis_spine" type="box" pos="-0.07 0 0.38" size="0.065 0.15 0.28" material="robot_body_mat"/>
      <geom name="front_led" type="box" pos="0.195 0 0.10" size="0.02 0.12 0.02" material="robot_led_mat" contype="0" conaffinity="0"/>
      <geom name="sensor_head" type="box" pos="0.07 0 0.78" size="0.055 0.10 0.038" material="robot_dark_mat" contype="0" conaffinity="0"/>
      <geom name="sensor_lens" type="box" pos="0.125 0 0.78" size="0.01 0.07 0.02" material="robot_led_mat" contype="0" conaffinity="0"/>

      <geom name="tray_mid" type="box" pos="0.02 0 0.355" size="0.17 0.16 0.015" material="tray_mat" contype="0" conaffinity="0"/>
      <geom name="tray_top" type="box" pos="0.02 0 0.625" size="0.19 0.17 0.016" material="tray_mat" contype="0" conaffinity="0"/>
      <geom name="soup_bowl" type="cylinder" pos="0.03 0 0.67" size="0.078 0.032" material="bowl_mat" contype="0" conaffinity="0"/>

      <geom name="caster_front" type="sphere" pos="0.16 0 -0.060" size="0.035" material="wheel_mat" contype="0" conaffinity="0"/>
      <geom name="caster_rear"  type="sphere" pos="-0.16 0 -0.060" size="0.035" material="wheel_mat" contype="0" conaffinity="0"/>

      <body name="left_wheel" pos="0 0.22 0">
        <joint name="left_wheel_joint" type="hinge" axis="0 1 0" damping="0.05"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.005 0.008 0.005"/>
        <geom name="left_wheel_geom" type="cylinder" euler="90 0 0" size="0.095 0.024"
              contype="0" conaffinity="0" material="wheel_mat"/>
        <geom name="left_wheel_spoke" type="box" pos="0 0.026 0" size="0.080 0.004 0.016"
              contype="0" conaffinity="0" material="spoke_mat"/>
      </body>

      <body name="right_wheel" pos="0 -0.22 0">
        <joint name="right_wheel_joint" type="hinge" axis="0 1 0" damping="0.05"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.005 0.008 0.005"/>
        <geom name="right_wheel_geom" type="cylinder" euler="90 0 0" size="0.095 0.024"
              contype="0" conaffinity="0" material="wheel_mat"/>
        <geom name="right_wheel_spoke" type="box" pos="0 -0.026 0" size="0.080 0.004 0.016"
              contype="0" conaffinity="0" material="spoke_mat"/>
      </body>
    </body>

    <!-- Blind-Corner Pedestrian -->
    <body name="ped_0" mocap="true" pos="3.55 2.40 0.85">
      <geom name="ped_0_geom" type="capsule" size="0.22 0.62" material="ped0_mat"/>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_vx"      joint="base_x"            kv="120.0" ctrlrange="-1.5 1.5"/>
    <velocity name="act_vy"      joint="base_y"            kv="120.0" ctrlrange="-1.5 1.5"/>
    <velocity name="act_yaw"     joint="base_yaw"          kv="40.0"  ctrlrange="-3.0 3.0"/>
    <velocity name="left_motor"  joint="left_wheel_joint"  kv="10.0"  ctrlrange="-20 20"/>
    <velocity name="right_motor" joint="right_wheel_joint" kv="10.0"  ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"""


class RestaurantOcclusionEnv(gym.Env):
    """
    Fixed 30-dim observation space across all 3 methods (equal network capacity):
      - 7 dims: robot goal/waypoint kinematics (t_dx, t_dy, geo_dist, cos_h, sin_h, v, w)
      - 12 dims: 3D raycast LiDAR distances
      - 5 dims: instantaneous visible pedestrian state (rx, ry, rvx, rvy, visible)
      - 6 dims: explicit occlusion-duration & scene-visibility belief (zero-masked when use_memory=False):
                (pred_rx, pred_ry, last_rvx, last_rvy, occ_duration_norm, scene_visibility)
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        enable_ped: bool = True,
        use_memory: bool = True,
        lambda_safe: float = 0.0,
        lambda_slosh: float = 0.0,
        max_steps: int = 360,
        control_dt: float = 0.05,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.enable_ped = enable_ped
        self.use_memory = use_memory
        self.lambda_safe = float(lambda_safe)
        self.lambda_slosh = float(lambda_slosh)
        self.max_steps = max_steps
        self.control_dt = control_dt
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_string(build_restaurant_mjcf())
        self.data = mujoco.MjData(self.model)
        self.sim_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))

        self.robot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        ped_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ped_0")
        self.ped_mocap_id = int(self.model.body_mocapid[ped_bid])
        self.ped_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ped_0_geom")
        self.wall_geom_ids = set(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in [
                "wall_south", "wall_north", "wall_west", "wall_east",
                "partition_south_west", "partition_gap_curb", "partition_south_face", "partition_east_face",
                "mid_table_top", "mid_table_leg1", "mid_table_leg2", "mid_table_leg3", "mid_table_leg4",
                "target_table_top", "target_table_leg1", "target_table_leg2", "target_table_leg3", "target_table_leg4",
                "target_chair_n", "target_chair_s",
            ]
        )

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(7 + NUM_LIDAR_RAYS + 5 + 6,), dtype=np.float32)
        self.lidar_angles = np.linspace(-math.radians(100), math.radians(100), NUM_LIDAR_RAYS)

        self.corner_wp = np.array([4.05, -0.35], dtype=np.float64)
        self.goal_pos = np.array([4.65, 2.45], dtype=np.float64)

        self.step_count = 0
        self.prev_geo_dist = 0.0
        self.v_cmd_smooth = 0.0
        self.w_cmd_smooth = 0.0
        self.prev_v_cmd = 0.0
        self.slosh_theta = np.zeros(2, dtype=np.float64)
        self.slosh_dtheta = np.zeros(2, dtype=np.float64)

        # Pedestrian kinematics
        self.ped_start = np.array([3.50, 2.45], dtype=np.float64)
        self.ped_end = np.array([3.50, -0.95], dtype=np.float64)
        self.ped_speed = 0.70
        self.ped_phase = 0.0
        self.ped_pos = np.array([20.0, 20.0], dtype=np.float64)
        self.ped_vel = np.zeros(2, dtype=np.float64)

        # Explicit occlusion-duration & belief state
        self.has_seen_ped = False
        self.last_seen_pos = np.array([3.50, 1.50], dtype=np.float64)
        self.last_seen_vel = np.zeros(2, dtype=np.float64)
        self.occ_duration = 0.0

        # Episode metrics
        self.ep_min_clearance = 10.0
        self.ep_waiting_time = 0.0
        self.ep_slosh_hist: List[float] = []
        self.ep_cost_safe_sum = 0.0
        self.ep_cost_slosh_sum = 0.0
        self.ep_occ_steps = 0
        self.ep_traj: List[Tuple[float, float, float, float]] = []

        self._renderer: Optional[mujoco.Renderer] = None
        self._cam: Optional[mujoco.MjvCamera] = None

    def set_lambdas(self, lambda_safe: float, lambda_slosh: float) -> None:
        self.lambda_safe = float(lambda_safe)
        self.lambda_slosh = float(lambda_slosh)

    def _corridor_geodesic_and_target(self, robot_pos: np.ndarray) -> Tuple[float, np.ndarray]:
        d_goal = float(np.linalg.norm(self.goal_pos - robot_pos))
        if robot_pos[0] < 3.45 and robot_pos[1] < 0.45:
            d_wp = float(np.linalg.norm(self.corner_wp - robot_pos))
            d_wp_g = float(np.linalg.norm(self.goal_pos - self.corner_wp))
            return d_wp + d_wp_g, self.corner_wp
        return d_goal, self.goal_pos

    def _update_ped(self, t: float) -> None:
        if not self.enable_ped:
            self.ped_pos = np.array([20.0, 20.0], dtype=np.float64)
            self.ped_vel = np.zeros(2, dtype=np.float64)
            self.data.mocap_pos[self.ped_mocap_id] = np.array([20.0, 20.0, 0.85])
            return
        seg = self.ped_end - self.ped_start
        length = max(float(np.linalg.norm(seg)), 1e-4)
        u_dir = seg / length
        cycle = (self.ped_speed * (t + self.ped_phase)) % (2.0 * length)
        if cycle <= length:
            self.ped_pos = self.ped_start + u_dir * cycle
            self.ped_vel = u_dir * self.ped_speed
        else:
            self.ped_pos = self.ped_end - u_dir * (cycle - length)
            self.ped_vel = -u_dir * self.ped_speed
        self.data.mocap_pos[self.ped_mocap_id] = np.array([self.ped_pos[0], self.ped_pos[1], 0.85])
        self.data.mocap_quat[self.ped_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])

    def _step_slosh(self, a_long: float, a_lat: float, dt: float) -> float:
        a_vec = np.array([a_long, a_lat], dtype=np.float64)
        dd = -2.0 * SLOSH_ZETA * SLOSH_WN * self.slosh_dtheta - (SLOSH_WN ** 2) * self.slosh_theta - a_vec / SLOSH_L_EFF
        self.slosh_dtheta += dd * dt
        self.slosh_theta = np.clip(self.slosh_theta + self.slosh_dtheta * dt, -0.75, 0.75)
        return float(math.degrees(float(np.linalg.norm(self.slosh_theta))))

    def _get_robot_pose(self) -> Tuple[np.ndarray, float, float, float]:
        pos = np.array([float(self.data.qpos[0]), float(self.data.qpos[1])], dtype=np.float64)
        yaw = float(self.data.qpos[2])
        vx_w, vy_w = float(self.data.qvel[0]), float(self.data.qvel[1])
        v_fwd = vx_w * math.cos(yaw) + vy_w * math.sin(yaw)
        omega = float(self.data.qvel[2])
        return pos, yaw, v_fwd, omega

    def _cast_lidar(self, robot_pos: np.ndarray, robot_yaw: float) -> Tuple[np.ndarray, float, float]:
        origin = np.array([robot_pos[0], robot_pos[1], 0.55], dtype=np.float64)
        dists = np.full(NUM_LIDAR_RAYS, LIDAR_MAX_RANGE, dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        for i, rel_ang in enumerate(self.lidar_angles):
            ang = robot_yaw + rel_ang
            direction = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            d = mujoco.mj_ray(self.model, self.data, origin, direction, None, 1, self.robot_body_id, geomid)
            if 0.0 < d < LIDAR_MAX_RANGE:
                dists[i] = d
        # Scene visibility index = normalized mean forward-hemisphere open range
        scene_vis = float(np.mean(dists[3:9]) / LIDAR_MAX_RANGE)
        return (dists / LIDAR_MAX_RANGE).astype(np.float32), float(np.min(dists)), scene_vis

    def _is_ped_visible(self, robot_pos: np.ndarray) -> bool:
        if not self.enable_ped:
            return False
        origin = np.array([robot_pos[0], robot_pos[1], 0.55], dtype=np.float64)
        target = np.array([self.ped_pos[0], self.ped_pos[1], 0.55], dtype=np.float64)
        diff = target - origin
        dist = float(np.linalg.norm(diff))
        if dist < 1e-4 or dist > LIDAR_MAX_RANGE:
            return False
        geomid = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(self.model, self.data, origin, diff / dist, None, 1, self.robot_body_id, geomid)
        return hit > 0 and (int(geomid[0]) == self.ped_geom_id or hit >= dist - PED_RADIUS - 0.05)

    def _build_obs(self, robot_pos: np.ndarray, robot_yaw: float, v: float, w: float, dt: float) -> Tuple[np.ndarray, float, bool]:
        lidar_norm, min_lidar, scene_vis = self._cast_lidar(robot_pos, robot_yaw)
        cos_y, sin_y = math.cos(-robot_yaw), math.sin(-robot_yaw)
        geo_dist, target = self._corridor_geodesic_and_target(robot_pos)
        t_diff = target - robot_pos
        t_dx = t_diff[0] * cos_y - t_diff[1] * sin_y
        t_dy = t_diff[0] * sin_y + t_diff[1] * cos_y
        h_err = math.atan2(t_dy, t_dx)

        robot_feat = np.array(
            [
                np.clip(t_dx / 5.0, -1.5, 1.5),
                np.clip(t_dy / 5.0, -1.5, 1.5),
                np.clip(geo_dist / 8.0, 0.0, 1.5),
                math.cos(h_err),
                math.sin(h_err),
                np.clip(v / 1.1, -1.0, 1.5),
                np.clip(w / 2.0, -1.5, 1.5),
            ],
            dtype=np.float32,
        )

        visible = self._is_ped_visible(robot_pos)
        if visible:
            self.has_seen_ped = True
            self.last_seen_pos = self.ped_pos.copy()
            self.last_seen_vel = self.ped_vel.copy()
            self.occ_duration = 0.0
            rp = self.ped_pos - robot_pos
            rx = rp[0] * cos_y - rp[1] * sin_y
            ry = rp[0] * sin_y + rp[1] * cos_y
            rvx = self.ped_vel[0] * cos_y - self.ped_vel[1] * sin_y
            rvy = self.ped_vel[0] * sin_y + self.ped_vel[1] * cos_y
            ped_feat = np.array(
                [np.clip(rx / 5.0, -1.5, 1.5), np.clip(ry / 5.0, -1.5, 1.5), np.clip(rvx / 1.5, -1.5, 1.5), np.clip(rvy / 1.5, -1.5, 1.5), 1.0],
                dtype=np.float32,
            )
        else:
            if self.enable_ped and self.has_seen_ped:
                self.occ_duration = min(self.occ_duration + dt, 5.0)
                self.ep_occ_steps += 1
            ped_feat = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        if self.use_memory and self.enable_ped and self.has_seen_ped:
            # Bounded-reflective belief propagation + uncertainty decay during temporary occlusion
            pred_pos = self.last_seen_pos + self.last_seen_vel * min(self.occ_duration, 2.5)
            y_lo, y_hi = -0.95, 2.35
            if pred_pos[1] < y_lo:
                pred_pos[1] = y_lo + (y_lo - pred_pos[1])
            elif pred_pos[1] > y_hi:
                pred_pos[1] = y_hi - (pred_pos[1] - y_hi)
            pred_pos[1] = float(np.clip(pred_pos[1], y_lo, y_hi))
            prp = pred_pos - robot_pos
            prx = prp[0] * cos_y - prp[1] * sin_y
            pry = prp[0] * sin_y + prp[1] * cos_y
            lrvx = self.last_seen_vel[0] * cos_y - self.last_seen_vel[1] * sin_y
            lrvy = self.last_seen_vel[0] * sin_y + self.last_seen_vel[1] * cos_y
            vis_conf = float(math.exp(-self.occ_duration / 2.0)) * scene_vis
            mem_feat = np.array(
                [
                    np.clip(prx / 5.0, -1.5, 1.5),
                    np.clip(pry / 5.0, -1.5, 1.5),
                    np.clip(lrvx / 1.5, -1.5, 1.5),
                    np.clip(lrvy / 1.5, -1.5, 1.5),
                    np.clip(self.occ_duration / 4.0, 0.0, 1.0),
                    vis_conf,
                ],
                dtype=np.float32,
            )
        else:
            mem_feat = np.zeros(6, dtype=np.float32)

        return np.concatenate([robot_feat, lidar_norm, ped_feat, mem_feat]), min_lidar, visible

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        sx = float(self.np_random.uniform(1.00, 1.45))
        sy = float(self.np_random.uniform(-0.75, -0.35))
        syaw = float(self.np_random.uniform(-0.08, 0.08))
        self.data.qpos[0] = sx
        self.data.qpos[1] = sy
        self.data.qpos[2] = syaw
        self.data.qpos[3] = 0.0
        self.data.qpos[4] = 0.0
        self.data.qvel[:] = 0.0

        self.ped_start = np.array([3.48 + self.np_random.uniform(-0.10, 0.18), 2.35 + self.np_random.uniform(-0.20, 0.30)])
        self.ped_end = np.array([3.48 + self.np_random.uniform(-0.10, 0.18), -0.95 + self.np_random.uniform(-0.15, 0.15)])
        self.ped_speed = float(self.np_random.uniform(0.55, 0.85))
        # Randomized phase: some episodes pedestrian emerges right at the corner, others already cleared!
        self.ped_phase = float(self.np_random.uniform(0.0, 3.2))
        self._update_ped(t=0.0)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.v_cmd_smooth = 0.0
        self.w_cmd_smooth = 0.0
        self.prev_v_cmd = 0.0
        self.slosh_theta[:] = 0.0
        self.slosh_dtheta[:] = 0.0
        self.has_seen_ped = False
        self.last_seen_pos = self.ped_pos.copy()
        self.last_seen_vel = self.ped_vel.copy()
        self.occ_duration = 0.0

        self.ep_min_clearance = 10.0
        self.ep_waiting_time = 0.0
        self.ep_slosh_hist = []
        self.ep_cost_safe_sum = 0.0
        self.ep_cost_slosh_sum = 0.0
        self.ep_occ_steps = 0
        self.ep_traj = [(sx, sy, 0.0, 0.0)]

        robot_pos, robot_yaw, v, w = self._get_robot_pose()
        self.prev_geo_dist, _ = self._corridor_geodesic_and_target(robot_pos)
        obs, _, _ = self._build_obs(robot_pos, robot_yaw, v, w, dt=0.0)
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        v_raw = 0.55 + 0.55 * act[0]  # [0.00, 1.10] m/s
        w_raw = 1.80 * act[1]

        self.v_cmd_smooth = 0.45 * self.v_cmd_smooth + 0.55 * v_raw
        self.w_cmd_smooth = 0.45 * self.w_cmd_smooth + 0.55 * w_raw

        wl = np.clip((self.v_cmd_smooth - 0.5 * self.w_cmd_smooth * WHEEL_BASE) / WHEEL_RADIUS, -20.0, 20.0)
        wr = np.clip((self.v_cmd_smooth + 0.5 * self.w_cmd_smooth * WHEEL_BASE) / WHEEL_RADIUS, -20.0, 20.0)

        lin_acc = (self.v_cmd_smooth - self.prev_v_cmd) / self.control_dt
        lat_acc = self.v_cmd_smooth * self.w_cmd_smooth

        t0 = self.step_count * self.control_dt
        slosh_deg = 0.0
        for sub in range(self.sim_substeps):
            yaw_sub = float(self.data.qpos[2])
            self.data.ctrl[0] = self.v_cmd_smooth * math.cos(yaw_sub)
            self.data.ctrl[1] = self.v_cmd_smooth * math.sin(yaw_sub)
            self.data.ctrl[2] = self.w_cmd_smooth
            self.data.ctrl[3] = wl
            self.data.ctrl[4] = wr
            self._update_ped(t0 + (sub + 1) * self.model.opt.timestep)
            mujoco.mj_step(self.model, self.data)
            slosh_deg = self._step_slosh(lin_acc, lat_acc, self.model.opt.timestep)

        self.step_count += 1
        robot_pos, robot_yaw, v, w = self._get_robot_pose()
        obs, min_lidar, visible = self._build_obs(robot_pos, robot_yaw, v, w, dt=self.control_dt)
        self.ep_slosh_hist.append(slosh_deg)
        self.ep_traj.append((float(robot_pos[0]), float(robot_pos[1]), float(v), float(slosh_deg)))

        dist_to_goal = float(np.linalg.norm(self.goal_pos - robot_pos))
        geo_dist, target = self._corridor_geodesic_and_target(robot_pos)
        if v < 0.25 and dist_to_goal > 0.65:
            self.ep_waiting_time += self.control_dt

        ped_dist = float(np.linalg.norm(self.ped_pos - robot_pos)) if self.enable_ped else 10.0
        self.ep_min_clearance = min(self.ep_min_clearance, ped_dist)

        ped_coll = self.enable_ped and (ped_dist < ROBOT_RADIUS + PED_RADIUS + 0.02)
        wall_coll = self._has_wall_collision()
        collided = ped_coll or wall_coll
        reached = dist_to_goal < 0.65

        # --- Task reward (identical across all 3 methods) ---
        progress = self.prev_geo_dist - geo_dist
        t_diff = target - robot_pos
        yaw_align = math.cos(math.atan2(t_diff[1], t_diff[0]) - robot_yaw)
        r_task = 16.0 * progress - 0.08 - 0.04 * (1.0 - yaw_align)
        if min_lidar < 0.42:
            r_task -= 0.35 * (0.42 - min_lidar)
        if reached:
            r_task += 120.0
        if collided:
            r_task -= 45.0

        # --- Dual CMDP Costs (evaluated identically for all 3 methods, penalized via lambda_safe & lambda_slosh) ---
        cost_safe = 0.0
        if self.enable_ped:
            if ped_coll:
                cost_safe = 2.0
            elif ped_dist < SAFE_CLEARANCE_M:
                cost_safe = float((SAFE_CLEARANCE_M - ped_dist) / (SAFE_CLEARANCE_M - (ROBOT_RADIUS + PED_RADIUS)))
        if wall_coll:
            cost_safe = max(cost_safe, 2.0)

        cost_slosh = float(max(0.0, (slosh_deg - SLOSH_LIMIT_DEG) / 14.0))

        self.ep_cost_safe_sum += cost_safe
        self.ep_cost_slosh_sum += cost_slosh

        reward = r_task - self.lambda_safe * cost_safe - self.lambda_slosh * cost_slosh

        self.prev_geo_dist = geo_dist
        self.prev_v_cmd = self.v_cmd_smooth

        terminated = bool(reached or collided)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        info: Dict[str, Any] = {
            "speed": float(v),
            "min_ped_clearance": float(ped_dist),
            "slosh_deg": float(slosh_deg),
            "ped_visible": bool(visible),
            "occ_duration": float(self.occ_duration),
            "cost_safe": float(cost_safe),
            "cost_slosh": float(cost_slosh),
            "is_success": bool(reached),
            "is_collision": bool(collided),
        }
        if terminated or truncated:
            peak_slosh = float(np.max(self.ep_slosh_hist)) if self.ep_slosh_hist else 0.0
            info["episode_metrics"] = {
                "success": float(reached),
                "collision": float(collided),
                "min_clearance": float(self.ep_min_clearance),
                "travel_time": float(self.step_count * self.control_dt),
                "waiting_time": float(self.ep_waiting_time),
                "peak_slosh_deg": peak_slosh,
                "spill_violation": float(peak_slosh > 18.0),
                "cost_safe_sum": float(self.ep_cost_safe_sum),
                "cost_slosh_sum": float(self.ep_cost_slosh_sum),
                "occ_steps": float(self.ep_occ_steps),
            }
        return obs, float(reward), terminated, truncated, info

    def _has_wall_collision(self) -> bool:
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.wall_geom_ids and g2 not in self.wall_geom_ids) or (
                g2 in self.wall_geom_ids and g1 not in self.wall_geom_ids
            ):
                b1 = int(self.model.geom_bodyid[g1])
                b2 = int(self.model.geom_bodyid[g2])
                if b1 == self.robot_body_id or b2 == self.robot_body_id:
                    return True
        return False

    def render(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._cam.lookat[:] = [3.25, 0.85, 0.35]
            self._cam.distance = 7.6
            self._cam.azimuth = -126.0
            self._cam.elevation = -44.0
        self._renderer.update_scene(self.data, camera=self._cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    env = RestaurantOcclusionEnv(enable_ped=False, use_memory=True)
    obs, _ = env.reset(seed=42)
    peak_v = 0.0
    for step in range(360):
        h_err = math.atan2(float(obs[4]), float(obs[3]))
        act_w = float(np.clip(h_err * 1.4, -1.0, 1.0))
        act_v = float(np.clip(1.0 - 0.8 * abs(h_err), 0.1, 1.0))
        obs, _, t, tr, info = env.step(np.array([act_v, act_w], dtype=np.float32))
        peak_v = max(peak_v, info["speed"])
        if t or tr:
            break
    print(
        f"[Env Check 1/2 Empty Corridor] Reached={info['is_success']} | Collided={info['is_collision']} | "
        f"Time={(step + 1) * 0.05:.2f}s | PeakSpeed={peak_v:.2f} m/s | obs_dim={obs.shape[0]}"
    )
    env.close()

    env2 = RestaurantOcclusionEnv(enable_ped=True, use_memory=True)
    obs, _ = env2.reset(seed=1003)
    vis_count, occ_count = 0, 0
    for step in range(120):
        h_err = math.atan2(float(obs[4]), float(obs[3]))
        obs, _, t, tr, info = env2.step(np.array([0.4, float(np.clip(h_err, -1, 1))], dtype=np.float32))
        if info["ped_visible"]:
            vis_count += 1
        elif info["occ_duration"] > 0.0:
            occ_count += 1
        if t or tr:
            break
    print(
        f"[Env Check 2/2 Temporary Occlusion] visible_steps={vis_count} | occluded_after_glance_steps={occ_count} | "
        f"max_occ_dur={info['occ_duration']:.2f}s"
    )
    env2.close()
