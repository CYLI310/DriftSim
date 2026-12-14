"""Settings of the ACC traction-control add-on (``driftsim-acc``)."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TCConfig:
    """The classical slip controller (the ``pi`` modes, and the part that executes the RL policy's choice)."""
    base_slip: float = 0.10        # target rear slip ratio on a straight (slicks peak at roughly 0.08-0.14)
    min_slip: float = 0.03         # never ask for less than this
    lat_g_max: float = 1.9         # lateral g at which the target slip reaches min_slip (friction circle)
    kp: float = 1.5                # limit change per unit change of slip error
    ki: float = 10.0               # limit change per second per unit slip error
    recover_rate: float = 1.5      # the limit rises at most this much per second (smooth re-application)
    cut_floor: float = 0.0         # the lowest throttle the controller may leave
    track_margin: float = 0.05     # an idle limit sits this far above the driver's throttle (ready to cut at once)
    v_active: float = 4.0          # m/s: below this the driver's throttle passes through
    v_slip_min: float = 5.0        # m/s: slip-ratio denominator floor (no division blow-up at low speed)
    preview_s: float = 0.6         # pi-preview: look this far ahead on the grip map
    preview_gain: float = 1.0      # target slip x (grip ahead / grip here) ** gain when grip drops ahead


@dataclass
class RLConfig:
    """The residual policy: it moves the slip target and the controller's aggressiveness inside fixed bounds."""
    decision_hz: float = 50.0
    slip_authority: float = 0.04   # the policy moves the target slip by at most +-this
    gain_authority: float = 0.7    # ... and the PI gains by a factor exp(+-this)
    preview_s: tuple[float, ...] = (0.4, 0.8, 1.2)   # grip-map preview points (seconds ahead at current speed)
    explore_std: float = 0.35      # exploration std of the (pre-clip) action; fixed, so the behaviour policy is known
    hidden: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    epochs: int = 6
    minibatch: int = 256
    clip: float = 0.2
    target_kl: float = 0.03
    gamma: float = 0.98
    lam: float = 0.9
    batch_steps: int = 1500        # decision steps per update (30 s of throttle-on driving at 50 Hz)
    anchor: float = 0.05           # pull of the mean action toward 0 (= the plain PI controller)
    rollback_episodes: int = 25    # episodes (corner exits) a policy version drives before it is judged
    rollback_margin: float = 0.15  # revert when its mean return is this share below the best version's
    # ---- episodes: one throttle application (usually a corner exit)
    gate_throttle: float = 0.35    # the driver's throttle that starts an episode
    gate_speed: float = 8.0        # m/s
    episode_max_s: float = 6.0
    episode_end_s: float = 0.25    # the episode ends after the gate has been closed this long
    # ---- reward (per decision step)
    w_accel: float = 1.0           # forward acceleration in g (drive out of the corner)
    w_beta: float = 40.0           # x (|sideslip| - beta_ok)^2 in rad^2
    beta_ok_deg: float = 4.0
    w_overslip: float = 2.0        # x max(0, slip - overslip)
    overslip: float = 0.25
    w_rate: float = 0.02           # x (action change)^2
    spin_beta_deg: float = 25.0    # a spin ends the episode
    spin_penalty: float = 5.0
    seed: int = 0


@dataclass
class AccSettings:
    """Per-machine settings saved by ``driftsim-acc pedals`` / ``calibrate`` (``~/.driftsim/acc.json``)."""
    pedal_device: int | None = None     # pygame joystick index of the throttle pedal
    pedal_name: str = ""
    pedal_axis: int = 0
    pedal_released: float = 1.0         # raw axis value with the pedal released
    pedal_pressed: float = -1.0         # ... and pressed fully
    toggle_button: int | None = None    # a button on the same device that cycles the TC mode
    vjoy_device: int = 1
    vjoy_axis: str = "Z"                # the vJoy axis ACC's throttle is bound to
    radii: dict = field(default_factory=dict)   # car model -> [FL, FR, RL, RR] rolling radius (m)

    @staticmethod
    def path() -> Path:
        return Path.home() / ".driftsim" / "acc.json"

    @classmethod
    def load(cls, path: Path | None = None) -> "AccSettings":
        p = path or cls.path()
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text())
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def save(self, path: Path | None = None) -> Path:
        p = path or self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dataclasses.asdict(self), indent=2))
        return p


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


def from_dict(cls, data: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in names}
    return cls(**kw)


__all__ = ["TCConfig", "RLConfig", "AccSettings", "to_dict", "from_dict"]
