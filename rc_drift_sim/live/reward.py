"""The training reward of the hold task (``rl.env.DriftBatchEnv._reward``), computed from what the car
measures instead of the simulator's true state: sideslip and speed from the OTOS body velocity, the
rotation from the gyro. Same terms, same weights, so the live learner keeps optimizing what the
policy was trained for."""
from __future__ import annotations

import math

import numpy as np

from ..rl.config import RewardWeights
from ..rl.env import MOVING


def measured_reward(sensors: dict, cmd: np.ndarray, prev_cmd: np.ndarray, action: np.ndarray, target_beta: float,
                    target_speed: float, w: RewardWeights, spin_beta_deg: float) -> tuple[float, bool, dict]:
    """Reward of the step whose command was ``cmd`` (filtered), judged on the reading that followed it.
    ``action``: the policy's clipped action before the safety filter; ``target_beta`` in rad.
    Returns (reward without the spin penalty, spun, terms)."""
    vx, vy, r = float(sensors["vel_x"]), float(sensors["vel_y"]), float(sensors["gyro_z"])
    v = math.hypot(vx, vy)
    beta = math.atan2(vy, vx)
    babs = abs(beta)
    gate = min(max((v - MOVING) / 0.5, 0.0), 1.0)
    spun = v > MOVING and babs > math.radians(spin_beta_deg)
    rate = float(np.sum((np.asarray(cmd) - np.asarray(prev_cmd)) ** 2))
    into = 1.0 if beta * r < 0.0 else 0.0
    r_beta = math.exp(-((babs - target_beta) / math.radians(w.beta_sigma_deg)) ** 2) * gate * into
    r_speed = math.exp(-((v - target_speed) / w.speed_sigma) ** 2)
    filt = float(np.sum((np.asarray(cmd) - np.asarray(action)) ** 2))
    reward = w.beta * r_beta + w.speed * r_speed - w.action_rate * rate - w.intervention * filt
    return reward, spun, dict(r_beta=r_beta, r_speed=r_speed, beta_deg=math.degrees(beta), speed=v, intervention=filt)


__all__ = ["measured_reward"]
