"""Natural pose and posture: keeps Furhat looking alive between deliberate cues.

A robot that holds a perfectly still gaze while waiting looks like a photo, not
a listener. People constantly make tiny eye/head movements, blink when they
shift gaze, tilt their head while listening, and look away while they think
("gaze aversion" signals: I am formulating an answer, I have not ignored you).

This module adds those behaviours on top of whatever the live loop decides:

    state       what the robot does                         why
    ---------   -----------------------------------------   ------------------------------
    idle        slow micro-saccades around the target        alive, not frozen
    listening   small, slow saccades + slight head tilt      attentive listener posture
    speaking    slightly larger saccades                    speakers move their gaze more
    thinking    gaze aversion: up and to the side            "I'm thinking", masks latency
    held        nothing                                     choreographed cue in progress

`held` is important for the study: during an invitation (group glance -> pair
glance -> individual gaze) the cue timing IS the experimental manipulation, so
the live loop wraps it in `with posture.hold():` and micro-motion stops.

Everything here is optional (config/live.json -> "posture"), never raises, and
only ever offsets the gaze by a few centimetres around the point the decision
step chose, so it cannot change WHO the robot is attending to.
"""

from __future__ import annotations

import contextlib
import logging
import math
import random
import threading

log = logging.getLogger("nuru.posture")

# Persisting neck tilt while listening, and its release. Small angles only.
LISTEN_TILT = {
    "name": "NuruListenTilt",
    "class": "furhatos.gestures.Gesture",
    "frames": [{"time": [0.6], "persist": True, "params": {"NECK_ROLL": 4.0, "BROW_UP_LEFT": 0.15, "BROW_UP_RIGHT": 0.15}}],
}
LISTEN_TILT_RELEASE = {
    "name": "NuruListenTiltRelease",
    "class": "furhatos.gestures.Gesture",
    "frames": [{"time": [0.5], "persist": True, "params": {"NECK_ROLL": 0.0, "BROW_UP_LEFT": 0.0, "BROW_UP_RIGHT": 0.0}}],
}
# A slight brow knit while thinking (no reset frame, so it never clears a smile).
THINKING_FACE = {
    "name": "NuruThinking",
    "class": "furhatos.gestures.Gesture",
    "frames": [
        {"time": [0.3, 1.4], "persist": False, "params": {"BROW_DOWN_LEFT": 0.25, "BROW_DOWN_RIGHT": 0.25, "EYE_SQUINT_LEFT": 0.15, "EYE_SQUINT_RIGHT": 0.15}},
        {"time": [1.8], "persist": False, "params": {"BROW_DOWN_LEFT": 0.0, "BROW_DOWN_RIGHT": 0.0, "EYE_SQUINT_LEFT": 0.0, "EYE_SQUINT_RIGHT": 0.0}},
    ],
}

DEFAULTS = {
    "enabled": True,
    # (amplitude in metres at the target, min interval s, max interval s)
    "idle": [0.03, 1.5, 3.5],
    "listening": [0.015, 1.8, 4.0],
    "speaking": [0.04, 1.0, 2.5],
    "listen_tilt": True,
    "blink_on_shift_m": 0.25,          # blink when gaze jumps further than this
    "think_aversion_m": [0.25, 0.18],  # sideways, upwards offset while thinking
}


def micro_offset(point, amplitude: float, rng: random.Random):
    """A point within `amplitude` metres of `point` (x and y only; depth unchanged).
    Pure, so it is unit tested: the robot never drifts away from its target."""
    a = rng.uniform(0, 2 * math.pi)
    r = amplitude * math.sqrt(rng.random())
    x, y, z = point
    return (x + r * math.cos(a), y + 0.6 * r * math.sin(a), z)   # less vertical than horizontal, like real eyes


def aversion_point(point, side: int, cfg: dict):
    dx, dy = cfg.get("think_aversion_m", DEFAULTS["think_aversion_m"])
    x, y, z = point
    return (x + side * dx, y + dy, z)


class Posture:
    def __init__(self, robot, cfg: dict | None = None, seed: int | None = None):
        self.robot = robot
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.enabled = bool(self.cfg.get("enabled", True))
        self.rng = random.Random(seed)
        self.target = (0.0, 0.0, 1.5)
        self.state = "idle"
        self._held = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle -----------------------------------------------------------
    def start(self):
        if not self.enabled or self._thread:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="nuru-posture")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(2)
        self._thread = None

    # -- what the live loop tells us ----------------------------------------
    def focus(self, point):
        """The decision step chose a new gaze target. Blink on large shifts."""
        point = tuple(point)
        with self._lock:
            jump = math.dist(point, self.target)
            self.target = point
        if self.enabled and jump > float(self.cfg.get("blink_on_shift_m", 0.25)):
            self._safe(self.robot.gesture, "Blink")
        self._wake.set()

    def set_state(self, state: str):
        if state == self.state:
            return
        prev, self.state = self.state, state
        if not self.enabled:
            return
        if self.cfg.get("listen_tilt"):
            if state == "listening":
                self._safe(self.robot.gesture, LISTEN_TILT)
            elif prev == "listening":
                self._safe(self.robot.gesture, LISTEN_TILT_RELEASE)
        self._wake.set()

    @contextlib.contextmanager
    def hold(self):
        """No micro-motion while a choreographed cue sequence runs."""
        with self._lock:
            self._held += 1
        try:
            yield
        finally:
            with self._lock:
                self._held -= 1

    @contextlib.contextmanager
    def thinking(self):
        """Gaze aversion while the robot formulates a reply, then back to the person.
        Looking back BEFORE speaking is the turn-taking signal."""
        if not self.enabled:
            yield
            return
        prev_state = self.state
        self.set_state("thinking")
        side = self.rng.choice((-1, 1))
        with self._lock:
            target = self.target
        self._safe(self.robot.attend_location, aversion_point(target, side, self.cfg), micro=True)
        self._safe(self.robot.gesture, THINKING_FACE)
        try:
            yield
        finally:
            self._safe(self.robot.attend_location, target, micro=True)
            self.set_state(prev_state if prev_state != "thinking" else "idle")

    # -- background micro-motion --------------------------------------------
    def _loop(self):
        while not self._stop.is_set():
            spec = self.cfg.get(self.state)
            if not isinstance(spec, (list, tuple)) or len(spec) != 3:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            amp, lo, hi = spec
            self._wake.wait(self.rng.uniform(lo, hi))
            self._wake.clear()
            if self._stop.is_set():
                return
            with self._lock:
                if self._held or self.state not in ("idle", "listening", "speaking"):
                    continue
                point = micro_offset(self.target, float(amp), self.rng)
            self._safe(self.robot.attend_location, point, micro=True)

    @staticmethod
    def _safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:           # posture must never break the interaction
            log.debug("posture call failed: %s", e)
            return False
