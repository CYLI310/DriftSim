"""Live reinforcement learning on the car: the trained policy drives at 50 Hz and keeps learning.

``actor``   the real-time loop (episodes, exploration, the safety filter, the on-car reward)
``learner`` PPO fine-tuning in a separate process, with a sensor-only critic and automatic rollback
``dashboard`` the live view at http://127.0.0.1:8770
``cli``     ``driftsim-live``

Works with any ``deploy.car_loop.CarInterface``: the real car (``deploy.rc_car.RCCar``), the car
emulator, or DriftSim directly. See docs/REAL_CAR.md.
"""
from .config import LiveConfig

__all__ = ["LiveConfig"]
