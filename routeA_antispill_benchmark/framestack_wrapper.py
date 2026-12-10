"""
4-Frame Observation Stacking Wrapper for POMDP Baseline (`framestack_lag`).
Forwards `set_lambdas` cleanly to the underlying `RestaurantOcclusionEnv`.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class FrameStackOcclusionWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, n_stack: int = 4) -> None:
        super().__init__(env)
        self.n_stack = n_stack
        self._frames: Deque[np.ndarray] = deque(maxlen=n_stack)
        low = np.tile(env.observation_space.low, n_stack)
        high = np.tile(env.observation_space.high, n_stack)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def set_lambdas(self, lambda_safe: float, lambda_slosh: float) -> None:
        self.env.set_lambdas(lambda_safe, lambda_slosh)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._frames.clear()
        for _ in range(self.n_stack):
            self._frames.append(obs.copy())
        return np.concatenate(list(self._frames), axis=0), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._frames.append(obs.copy())
        return np.concatenate(list(self._frames), axis=0), reward, terminated, truncated, info
