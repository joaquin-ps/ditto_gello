"""Following a moving setpoint with the servos kept in current control: a capped spring per
joint on top of gravity compensation, and the takeovers of a policy session.

This is how mini_manipulation_env (mme) makes the GELLO follow a policy under its rig's
``follow_mode: spring``, in the three pieces it runs there, so that what is tuned here on a
recording carries over as it is:

- ``SpringGains``: the rig's ``spring`` block (``from_params``) and the law itself,

      pull = clip(kp * (setpoint - q), +-max_torque)
      tau  = level * (pull - kd * damp)

  A joint already moving faster than ``max_speed`` towards the setpoint gets no pull.
- ``Spring``: what the backend's loop does every tick (500 Hz): the speeds the law needs, and
  the torque towards the ``(setpoint, level)`` it was last given.
- ``Follower``: what the GELLO service does every one of its ticks (250 Hz) with the arm's
  ``leader_cmd`` and ``leader_stiffness``: the rate-limited setpoint, the fade, the takeovers.

mme's own ``spring.py`` (2026-12) has ``SpringGains`` and ``FastSpeed`` only, with ``damp`` the
servos' own speed (smooth, but some 20 ms old: ``kd`` has to stay small, and at 0.01 the wrist
still shook at 7 Hz on the real arm). The two ``damp_`` settings are new here and off by
default, which is that law unchanged. ``damp_computed_speed`` damps on a speed worked out from
the change in angle (``SmoothSpeed``): a few ms late instead of 20, at the price of the
encoder's steps showing in it. ``damp_against_setpoint`` damps the joint's speed relative to
the setpoint's, so the damping does not hold back a joint that keeps up with a moving setpoint.

For mme to take this over: its ``spring.py`` imports ``SpringGains``, ``FastSpeed`` and
``Spring`` from here, and its backend loop calls ``Spring.step`` where it now steps
``FastSpeed`` and calls ``SpringGains.torque``. Its service stays as it is (``Follower`` is
that code, kept here to run it without mme).

Nothing here touches hardware: ``gravity_comp`` runs it inside its loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N = 7
FULL, COMPLIANT = "full", "compliant"  # the two takeovers; "" is none
CAUGHT_UP = np.radians(0.5)  # the approach ends this close to the target
# A setpoint that moves more than this between two loop ticks was started again somewhere else
# (a hand back), not moved: its speed is taken as zero. The service moves it 0.7 deg a tick at
# most (3 rad/s at 250 Hz).
SETPOINT_JUMP = np.radians(1.0)

# mme's defaults for a rig that leaves a key out of its ``spring`` block.
KP_NM_PER_RAD = 2.0
KD_NM_S_PER_RAD = 0.01
MAX_TORQUE_NM = 0.25
MAX_SPEED_RAD_S = 2.0
FADE_S = 0.3
DAMP_CUTOFF_HZ = 30.0
PER_JOINT = {"kp_Nm_per_rad": KP_NM_PER_RAD, "kd_Nm_s_per_rad": KD_NM_S_PER_RAD, "max_torque_Nm": MAX_TORQUE_NM}
PARAMS = (*PER_JOINT, "max_speed_rad_s", "fade_s", "damp_computed_speed", "damp_against_setpoint",
          "damp_cutoff_hz")


def _per_joint(raw: dict[str, Any], key: str, n: int) -> np.ndarray:
    value = np.asarray(raw.get(key, PER_JOINT[key]), dtype=float)
    if value.ndim == 0:
        value = np.full(n, float(value))
    if value.shape != (n,):
        raise ValueError(f"spring.{key}: one value or {n}, got {value.shape[0]}")
    if not (np.isfinite(value).all() and (value >= 0).all()):
        raise ValueError(f"spring.{key} must be >= 0")
    return value


def _switch(raw: dict[str, Any], key: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"spring.{key} must be true or false, got {value!r}")
    return value


@dataclass
class SpringGains:
    """The rig's ``spring`` block, one value per joint (in the GELLO's own joints)."""

    kp: np.ndarray = field(default_factory=lambda: np.full(N, KP_NM_PER_RAD))  # N m/rad
    kd: np.ndarray = field(default_factory=lambda: np.full(N, KD_NM_S_PER_RAD))  # N m s/rad
    max_torque: np.ndarray = field(default_factory=lambda: np.full(N, MAX_TORQUE_NM))  # N m
    max_speed: float = MAX_SPEED_RAD_S  # rad/s
    fade_s: float = FADE_S  # the spring comes on, and goes at a full takeover, over this long
    damp_computed_speed: bool = False  # damp on SmoothSpeed, not the servos' speed
    damp_against_setpoint: bool = False  # damp the speed relative to the setpoint's
    damp_cutoff_hz: float = DAMP_CUTOFF_HZ  # the low-pass of those computed speeds

    @classmethod
    def from_params(cls, raw: dict[str, Any] | None, n: int = N) -> SpringGains:
        """From a ``spring`` block (the keys of ``PARAMS``; a gain is one value or one per
        joint). A key left out takes mme's default. ValueError says what is wrong."""
        raw = dict(raw or {})
        unknown = sorted(set(raw) - set(PARAMS))
        if unknown:
            raise ValueError(f"spring: unknown keys {unknown}; use {sorted(PARAMS)}")
        max_speed = float(raw.get("max_speed_rad_s", MAX_SPEED_RAD_S))
        fade_s = float(raw.get("fade_s", FADE_S))
        cutoff = float(raw.get("damp_cutoff_hz", DAMP_CUTOFF_HZ))
        if not (max_speed > 0 and fade_s > 0 and cutoff > 0):
            raise ValueError("spring: max_speed_rad_s, fade_s and damp_cutoff_hz must be > 0")
        return cls(kp=_per_joint(raw, "kp_Nm_per_rad", n), kd=_per_joint(raw, "kd_Nm_s_per_rad", n),
                   max_torque=_per_joint(raw, "max_torque_Nm", n), max_speed=max_speed, fade_s=fade_s,
                   damp_computed_speed=_switch(raw, "damp_computed_speed"),
                   damp_against_setpoint=_switch(raw, "damp_against_setpoint"), damp_cutoff_hz=cutoff)

    def params(self) -> dict[str, Any]:
        """These gains as a ``spring`` block: what ``from_params`` reads."""
        return {"kp_Nm_per_rad": [float(v) for v in self.kp], "kd_Nm_s_per_rad": [float(v) for v in self.kd],
                "max_torque_Nm": [float(v) for v in self.max_torque], "max_speed_rad_s": float(self.max_speed),
                "fade_s": float(self.fade_s), "damp_computed_speed": bool(self.damp_computed_speed),
                "damp_against_setpoint": bool(self.damp_against_setpoint),
                "damp_cutoff_hz": float(self.damp_cutoff_hz)}

    def torque(self, setpoint, q, qd, level: float = 1.0, speed=None, damp=None) -> np.ndarray:
        """The spring's joint torques (N m) towards ``setpoint``, at ``level`` (0 to 1).
        ``speed``: the joint speeds the ``max_speed`` check uses, ``qd`` when not given.
        ``damp``: the speeds the damping acts on, ``qd`` when not given."""
        q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
        speed = qd if speed is None else np.asarray(speed, dtype=float)
        qd = qd if damp is None else np.asarray(damp, dtype=float)
        pull = np.clip(self.kp * (np.asarray(setpoint, dtype=float) - q), -self.max_torque, self.max_torque)
        fast = (pull * speed > 0) & (np.abs(speed) > self.max_speed)
        pull = np.where(fast, 0.0, pull)
        return float(np.clip(level, 0.0, 1.0)) * (pull - self.kd * qd)

    def yaml(self) -> str:
        """These gains as the rig file's ``spring`` block."""
        def text(v) -> str:
            if isinstance(v, bool):
                return "true" if v else "false"
            return "[" + ", ".join(f"{x:g}" for x in v) + "]" if isinstance(v, list) else f"{v:g}"

        return "spring:\n" + "\n".join(f"  {k}: {text(v)}" for k, v in self.params().items())


class FastSpeed:
    """Joint speeds from the last ``window`` angle samples (rad/s), about half the window late:
    coarse (one encoder count over it is 0.4 rad/s), for the ``max_speed`` check."""

    def __init__(self, window: int = 2) -> None:
        self.window = int(window)
        self._past: list[tuple[float, np.ndarray]] = []

    def step(self, t: float, q) -> np.ndarray:
        q = np.array(q, dtype=float)
        self._past = [*self._past[-self.window:], (float(t), q)]
        t0, q0 = self._past[0]
        return np.zeros_like(q) if t <= t0 else (q - q0) / (t - t0)


class SmoothSpeed:
    """Speeds (rad/s) from the change in angle between ticks, through a first-order low-pass."""

    def __init__(self) -> None:
        self._x: np.ndarray | None = None
        self._v: np.ndarray | None = None

    def step(self, dt: float, x, cutoff_hz: float) -> np.ndarray:
        x = np.array(x, dtype=float)
        if self._x is None or dt <= 0.0:
            self._x, self._v = x, np.zeros_like(x) if self._v is None else self._v
            return self._v
        blend = dt / (dt + 1.0 / (2.0 * np.pi * cutoff_hz))
        self._v = self._v + blend * ((x - self._x) / dt - self._v)
        self._x = x
        return self._v


class Spring:
    """The spring in the loop that writes the servos: step it every tick, with the setpoint
    and level last given (``Follower.step`` here, the GELLO service in mme), or with none while
    nothing pulls, which keeps its speeds current."""

    def __init__(self, gains: SpringGains) -> None:
        self.gains = gains
        self._fast, self._joint, self._ahead = FastSpeed(), SmoothSpeed(), SmoothSpeed()
        self._t: float | None = None
        self._setpoint: np.ndarray | None = None

    def step(self, t: float, q, qd, setpoint=None, level: float = 0.0) -> np.ndarray:
        """The spring's joint torques (N m) at time ``t`` (s), with the servos' angles ``q``
        and speeds ``qd``."""
        g = self.gains
        q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
        dt, self._t = (0.0 if self._t is None else t - self._t), t
        speed = self._fast.step(t, q)
        damp = self._joint.step(dt, q, g.damp_cutoff_hz)
        if not g.damp_computed_speed:
            damp = qd
        last, self._setpoint = self._setpoint, None if setpoint is None else np.array(setpoint, dtype=float)
        if setpoint is None:
            return np.zeros_like(q)
        if last is None or np.abs(self._setpoint - last).max() > SETPOINT_JUMP:
            self._ahead = SmoothSpeed()  # a new start: no speed in the jump to it
        ahead = self._ahead.step(dt, self._setpoint, g.damp_cutoff_hz)
        if g.damp_against_setpoint:
            damp = damp - ahead
        return g.torque(self._setpoint, q, qd, level, speed, damp)


@dataclass
class FollowSettings:
    """What surrounds the spring in mme, with its defaults there."""

    approach_speed: float = 0.5  # rad/s: the setpoint's speed until it has caught up with the target
    follow_speed: float = 3.0  # rad/s: and after
    # A compliant takeover scales the spring to this, on a straight slope over clutch_ramp_s
    # (mme's rig runs 1.0, which keeps it firm; its simulated rig 0.5).
    clutch_gain_scale: float = 0.5
    clutch_ramp_s: float = 1.0
    service_hz: float = 250.0  # the GELLO service's rate there: how often ``Follower`` steps


class Follower:
    """The spring's setpoint and strength from one service tick to the next.

    While it follows, the setpoint starts where the arm is and moves to the target at
    ``approach_speed`` until it has caught up, then no faster than ``follow_speed``; the spring
    comes on over ``fade_s``. A **full** takeover is the operator taking the arm: the target is
    dropped and the spring goes over ``fade_s``, towards its last setpoint, leaving gravity
    compensation; handing back starts again from where the arm then is. A **compliant** takeover
    keeps following with the spring scaled to ``clutch_gain_scale``, for pushing against it."""

    def __init__(self, gains: SpringGains, settings: FollowSettings | None = None) -> None:
        self.gains, self.settings = gains, settings or FollowSettings()
        self.start()

    def start(self) -> None:
        self.takeover = ""
        self.level = 0.0  # the spring's fade, 0 to 1
        self.stiffness = 1.0  # its scale: below 1 in a compliant takeover
        self.strength = 0.0  # the level last given to the spring
        self.setpoint: np.ndarray | None = None
        self.approaching = False
        self._following = False

    @property
    def tracking(self) -> bool:
        """The spring is fully on and on the target: how far off the arm is says how well it follows."""
        return (self._following and not self.approaching and not self.takeover
                and self.level >= 1.0 and self.stiffness >= 1.0)

    def step(self, dt: float, target, q) -> tuple[np.ndarray | None, float]:
        """One service tick of ``dt`` s: the setpoint and level for ``Spring.step`` (no
        setpoint: nothing pulls). ``target``: the policy's joint target; ``q``: the arm's."""
        g, s = self.gains, self.settings
        q = np.asarray(q, dtype=float)
        fade = dt / g.fade_s
        if self.takeover == FULL:  # mme: no leader_cmd arrives
            self.level = 0.0 if self.setpoint is None else max(0.0, self.level - fade)
            self._following = False
            self.strength = self.level
            return (self.setpoint if self.level > 0.0 else None), self.level
        target = np.asarray(target, dtype=float)
        if not self._following or self.setpoint is None:
            self.setpoint, self.approaching = q.copy(), True
        cap = (s.approach_speed if self.approaching else s.follow_speed) * dt
        self.setpoint = self.setpoint + np.clip(target - self.setpoint, -cap, cap)
        if np.abs(target - self.setpoint).max() < CAUGHT_UP:
            self.approaching = False
        self._following = True
        self.level = min(1.0, self.level + fade)
        # mme's arm service: leader_stiffness, linear between firm and clutch_gain_scale
        soft = s.clutch_gain_scale if self.takeover == COMPLIANT else 1.0
        slope = dt / s.clutch_ramp_s * (1.0 - s.clutch_gain_scale)
        if slope > 0.0:
            self.stiffness += float(np.clip(soft - self.stiffness, -slope, slope))
        else:  # a scale of 1: firm (it can only be soft here if the scale was raised meanwhile)
            self.stiffness = soft
        self.strength = self.level * self.stiffness
        return self.setpoint, self.strength
