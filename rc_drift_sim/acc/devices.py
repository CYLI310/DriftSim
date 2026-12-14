"""The throttle path: your real pedal in (pygame), the controlled throttle out (a vJoy virtual axis).

ACC reads the throttle from the vJoy axis instead of your pedal; steering, brake and clutch stay bound to
your own wheel and pedals, so force feedback and their latency are untouched. The add-on can therefore
only ever change one thing: how much throttle reaches the game, and never more than your foot asks for.

pygame is told to keep reading the pedal while ACC has the focus (SDL's background-events hint); vJoy
(https://github.com/BrunnerInnovation/vJoy or jshafer817's build) must be installed with device 1
enabled, and ``pyvjoy`` installed in this Python (``pip install pyvjoy``).
"""
from __future__ import annotations

import os


class PedalInput:
    """One axis of a game controller as a 0..1 throttle, plus edge-detected presses of one button."""

    def __init__(self, device: int, axis: int, released: float, pressed: float, toggle_button: int | None = None):
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        pygame.init()
        pygame.joystick.init()
        if device >= pygame.joystick.get_count():
            raise RuntimeError(f"no game controller {device} (found {pygame.joystick.get_count()}): run `driftsim-acc pedals`")
        self.pg = pygame
        self.js = pygame.joystick.Joystick(device)
        self.js.init()
        self.axis, self.released, self.pressed = axis, released, pressed
        self.button = toggle_button
        self._was_down = False
        self.name = self.js.get_name()

    def read(self) -> tuple[float, bool]:
        """(throttle 0..1, the toggle button was just pressed)."""
        self.pg.event.pump()
        raw = self.js.get_axis(self.axis)
        span = self.pressed - self.released
        thr = 0.0 if abs(span) < 1e-6 else (raw - self.released) / span
        edge = False
        if self.button is not None and self.button < self.js.get_numbuttons():
            down = bool(self.js.get_button(self.button))
            edge, self._was_down = down and not self._was_down, down
        return min(max(thr, 0.0), 1.0), edge


def list_controllers() -> list[dict]:
    """Every game controller pygame sees, with its current axis values."""
    os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    pygame.init()
    pygame.joystick.init()
    pygame.event.pump()
    out = []
    for k in range(pygame.joystick.get_count()):
        js = pygame.joystick.Joystick(k)
        js.init()
        out.append(dict(index=k, name=js.get_name(), axes=[round(js.get_axis(a), 3) for a in range(js.get_numaxes())],
                        buttons=js.get_numbuttons()))
    return out


class VJoyOutput:
    """The throttle sent to ACC through a vJoy axis (0..1 -> 1..0x8000)."""

    AXES = {"X": 0x30, "Y": 0x31, "Z": 0x32, "RX": 0x33, "RY": 0x34, "RZ": 0x35, "SL0": 0x36, "SL1": 0x37}

    def __init__(self, device: int = 1, axis: str = "Z"):
        try:
            import pyvjoy
        except ImportError as e:
            raise RuntimeError("pyvjoy is missing: install vJoy, then `pip install pyvjoy`") from e
        self.dev = pyvjoy.VJoyDevice(device)
        self.usage = self.AXES[axis.upper()]
        self.value = 0.0
        self.set(0.0)

    def set(self, value: float) -> None:
        self.value = min(max(float(value), 0.0), 1.0)
        self.dev.set_axis(self.usage, 1 + int(round(self.value * 0x7FFF)))

    def close(self) -> None:
        self.set(0.0)


class FakeOutput:
    """Remembers the last throttle (tests and the stand-in)."""

    def __init__(self):
        self.value = 0.0
        self.history: list[float] = []

    def set(self, value: float) -> None:
        self.value = min(max(float(value), 0.0), 1.0)
        self.history.append(self.value)

    def close(self) -> None:
        self.set(0.0)


__all__ = ["PedalInput", "VJoyOutput", "FakeOutput", "list_controllers"]
