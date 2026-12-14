"""Settings of live (on-car) reinforcement learning."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class LiveConfig:
    # ---- episodes on the car (hold task: from standing still to a held drift)
    episode_s: float = 10.0            # episode length; then the car stops and the next one starts
    stop_speed: float = 0.15           # m/s: "standing still" before an episode starts
    settle_s: float = 0.6              # ... for this long
    stop_timeout_s: float = 6.0        # the car must come to rest within this after an episode
    auto_continue: bool = True         # start the next episode by itself while the trigger stays held
    geofence_m: float = 5.0            # end the episode this far from where it started (0 = off): your floor's free radius
    max_spins_in_row: int = 3          # then pause: release and re-press the trigger to go on
    target_beta_deg: float | None = None   # per-episode targets: None = random in the trained range
    target_speed: float | None = None
    v_max: float | None = 2.2          # safety-filter speed limit on the car (the OTOS reads up to 2.5 m/s)
    # ---- exploration and learning
    learn: bool = True                 # False: drive the policy and log, no updates
    explore: float = 0.5               # exploration std as a share of the trained policy's std (0 = deterministic)
    batch_steps: int = 1500            # control steps per update (30 s of driving)
    lr: float = 3e-5
    epochs: int = 4
    minibatch: int = 250
    clip: float = 0.1
    target_kl: float = 0.015           # stop an update's epochs early beyond this
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    anchor: float = 0.5                # weight of |mean action - start policy's mean action|^2 (stay near the sim policy)
    critic_warmup: int = 2             # updates that train only the critic (a new, sensor-only critic)
    critic_epochs: int = 25            # epochs of those critic-only updates
    # ---- guard against getting worse
    rollback_episodes: int = 3         # episodes of a policy version before it is judged (and before the next update)
    rollback_margin: float = 0.15      # revert if its mean return is this share below the best one's
    seed: int = 0

    def replace(self, **changes) -> "LiveConfig":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


__all__ = ["LiveConfig"]
