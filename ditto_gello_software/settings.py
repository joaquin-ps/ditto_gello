"""What gravity_comp starts with, read from ``gravity_comp.yaml`` beside this file (or another
file with the same keys). See that file for what each value is and where it came from."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ditto_gello_software import NUM_JOINTS
from ditto_gello_software.follow_spring import PARAMS, FollowSettings, SpringGains

DEFAULT = Path(__file__).with_name("gravity_comp.yaml")
CONTROLLERS = ("follow_spring", "springs", "servo")
# Every key the file has, by block (None: not in a block).
KEYS = {
    None: ("gravity", "limits", "playback", "follow_current_mA", "spring", "clutch_gain_scale",
           "clutch_ramp_s", "rest_pose_deg"),
    "gravity": ("gain", "joint_gain", "mass_g", "mass_mm"),
    "limits": ("xm_mA", "xc_mA", "max_speed_rad_s"),
    "playback": ("controller", "waypoint_hz", "service_hz"),
    "spring": PARAMS,
}


@dataclass
class Settings:
    gravity_gain: float
    joint_gain: np.ndarray
    mass_g: float
    mass_mm: float
    limit_xm_mA: float
    limit_xc_mA: float
    max_speed: float  # rad/s
    controller: str  # one of CONTROLLERS
    waypoint_hz: float
    servo_cap_mA: np.ndarray | None  # None: the two limits above
    spring: SpringGains
    follow: FollowSettings
    rest_pose_deg: np.ndarray | None  # None: torque off where the arm is


def load(path: str | Path | None = None) -> Settings:
    """The settings in ``path`` (``gravity_comp.yaml`` here when not given). ValueError names
    what is wrong with the file: a missing or unknown key, a list that is not seven numbers."""
    path = Path(path) if path else DEFAULT
    data = yaml.safe_load(path.read_text())

    def block(name):
        got = data if name is None else data[name]
        if not isinstance(got, dict):
            raise ValueError(f"{path}: {name or 'the file'} must be a block of keys")
        missing, unknown = set(KEYS[name]) - set(got), set(got) - set(KEYS[name])
        if missing or unknown:
            where = f"{name}: " if name else ""
            raise ValueError(f"{path}: {where}" + "; ".join(
                f"{word} {sorted(keys)}" for word, keys in (("missing", missing), ("unknown", unknown)) if keys))
        return got

    def seven(value, name, positive=False) -> np.ndarray:
        try:
            out = np.array(value, dtype=float)
        except (TypeError, ValueError):
            out = np.zeros(0)
        if out.shape != (NUM_JOINTS,) or not np.isfinite(out).all() or (positive and (out <= 0).any()):
            raise ValueError(f"{path}: {name} must be {NUM_JOINTS} numbers"
                             + (" above 0" if positive else "") + f" (J1 to J7), got {value}")
        return out

    block(None)
    g, lim, play, spring = (block(k) for k in ("gravity", "limits", "playback", "spring"))
    if play["controller"] not in CONTROLLERS:
        raise ValueError(f"{path}: playback: controller must be one of {CONTROLLERS}, got {play['controller']}")
    cap, rest = data["follow_current_mA"], data["rest_pose_deg"]
    try:  # the block as mini_manipulation_env reads it
        gains = SpringGains.from_params(spring, NUM_JOINTS)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    return Settings(
        gravity_gain=float(g["gain"]), joint_gain=seven(g["joint_gain"], "gravity: joint_gain"),
        mass_g=float(g["mass_g"]), mass_mm=float(g["mass_mm"]),
        limit_xm_mA=float(lim["xm_mA"]), limit_xc_mA=float(lim["xc_mA"]), max_speed=float(lim["max_speed_rad_s"]),
        controller=play["controller"], waypoint_hz=float(play["waypoint_hz"]),
        servo_cap_mA=None if cap is None else seven(cap, "follow_current_mA", positive=True),
        spring=gains,
        follow=FollowSettings(clutch_gain_scale=float(data["clutch_gain_scale"]),
                              clutch_ramp_s=float(data["clutch_ramp_s"]),
                              service_hz=float(play["service_hz"])),
        rest_pose_deg=None if rest is None else seven(rest, "rest_pose_deg"),
    )
