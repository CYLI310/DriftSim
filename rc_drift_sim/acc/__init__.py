"""Traction control for Assetto Corsa Competizione: classical slip control, a grip map that previews the
track, and a residual RL policy that keeps learning while you drive (offline sessions only).

``shm``      ACC's shared-memory telemetry (read-only) and its decoder
``devices``  your throttle pedal in (pygame), the controlled throttle out (vJoy)
``tc``       slip estimate, PI slip controller, grip map
``agent``    observation, policy runtime, episodes and reward
``learner``  online PPO in its own process, with rollback to the best version
``runner``   the real-time loop and its guards
``standin``  a GT3-like car and circuit that speak ACC's structs, for testing without the game
``cli``      ``driftsim-acc``; see docs/ACC.md
"""
