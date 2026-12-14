"""Playback report: how closely each playback in a ``gravity_comp`` log followed its recording,
side by side, for comparing controllers and gains on the same recording.

    python -m ditto_gello_software.playback_report            # the newest run, also while it runs
    python -m ditto_gello_software.playback_report logs/gravity_comp_20261211_140000.npz [...]

``gravity_comp`` writes each playback's part of the log as it ends (``_playback_<n>.npz``) and
the whole log when it stops; the report reads the parts where there are any.

Per playback and joint, over the part played with the controller fully on and nobody taking over:

- **typical**, **largest** (degrees): the error's root mean square and its maximum, as the page shows;
- **lag** (ms): how far behind the recording the joint ran: the delay that lines the two up
  best. Blank for a joint the recording moves less than 2 degrees;
- **still** (degrees): the mean error while the recording stands still: sag, or friction;
- **buzz** (rad/s): the joint's own speed while the recording stands still: a joint that
  hums or swings there shows here before it shows in the error;
- **mA**: the typical current, for what the tracking costs.

Per full takeover and hand back: the joint that moved most in the half second after, how far
and how fast. Hands off the arm, after a takeover that is what letting go of it does (a moving
arm also coasts on), and after a hand back it is the arm going back to the recording; with a
hand on it, it is mostly the hand. Per compliant takeover: how far off the recording the arm
got while the spring was soft.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ditto_gello_software.sag_test import LOG_DIR

REPLAY_MODE = 2.0  # gravity_comp.MODES.index("playing back")
TAKEOVERS = ("", "full", "compliant")
STILL_RAD_S = 0.02  # the recording stands still below this speed
MOVES_RAD = np.radians(2.0)  # a lag is worked out for a joint the recording moves at least this far
MAX_LAG_S = 0.3
AFTER_S = 0.5  # how long after a takeover or a hand back the arm is watched


def _runs(mask: np.ndarray) -> list[slice]:
    """The stretches of consecutive True in ``mask``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def _lag_s(t: np.ndarray, ref: np.ndarray, q: np.ndarray) -> float:
    """The delay (s) of ``q`` behind ``ref`` that leaves the smallest difference between them."""
    dt = float(np.median(np.diff(t)))
    most = min(int(MAX_LAG_S / dt), len(t) // 2)
    off = [np.sqrt(np.mean((q[k:] - ref[:len(ref) - k]) ** 2)) for k in range(most + 1)]
    return int(np.argmin(off)) * dt


def playback(d, rows: slice) -> dict:
    """One playback's numbers. ``rows``: its rows in the log."""
    t, q, ref = d["t"][rows], d["raw_gello"][rows], d["q_ref"][rows]
    qd, mA = d["qd"][rows], d["current_mA"][rows]
    take, level = d["takeover"][rows], d["follow_level"][rows]
    servo = bool(d["position_mode"][rows].any())
    follow = bool(level.max() > 0.0)
    on = np.isfinite(d["replay_time"][rows]) & (take == 0) & np.isfinite(ref).all(axis=1)
    if follow:
        on &= level >= 1.0
    out = {"controller": "servo position control" if servo else "follow spring" if follow else "springs",
           "seconds": float(np.nanmax(d["replay_time"][rows])) if np.isfinite(d["replay_time"][rows]).any() else 0.0,
           "events": []}
    n = q.shape[1]
    nan = np.full(n, np.nan)
    out.update(typical=nan, largest=nan, lag_ms=nan, still=nan, buzz=nan, mA=nan)
    if on.sum() < 20:
        return out
    err = ref - q
    out["typical"] = np.degrees(np.sqrt(np.mean(err[on] ** 2, axis=0)))
    out["largest"] = np.degrees(np.abs(err[on]).max(axis=0))
    out["mA"] = np.sqrt(np.mean(mA[on] ** 2, axis=0))
    # The recording's speed, smoothed over 0.1 s (waypoints make it a staircase in the log).
    dt = float(np.median(np.diff(t)))
    width = max(1, round(0.1 / dt))
    speed = np.gradient(ref, t, axis=0)
    kernel = np.ones(width) / width
    speed = np.column_stack([np.convolve(speed[:, j], kernel, mode="same") for j in range(n)])
    longest = max(_runs(on), key=lambda r: r.stop - r.start)
    lag, still, buzz = nan.copy(), nan.copy(), nan.copy()
    for j in range(n):
        if np.ptp(ref[longest, j]) >= MOVES_RAD:
            lag[j] = 1000.0 * _lag_s(t[longest], ref[longest, j], q[longest, j])
        rest = on & (np.abs(speed[:, j]) < STILL_RAD_S)
        if rest.sum() >= 20:
            still[j] = np.degrees(np.mean(np.abs(err[rest, j])))
            buzz[j] = np.sqrt(np.mean(qd[rest, j] ** 2))
    out.update(lag_ms=lag, still=still, buzz=buzz)
    for k in np.flatnonzero(np.diff(take) != 0) + 1:  # each takeover and hand back
        after = slice(k, k + max(2, round(AFTER_S / dt)))
        name = f"take over ({TAKEOVERS[int(take[k])]})" if take[k] else "hand back"
        if TAKEOVERS[int(take[k])] == "compliant":  # the recording plays on: how far off it the arm got
            soft = slice(k, k + int(np.argmax(np.append(take[k:] != take[k], True))))
            off = np.degrees(np.abs(err[soft]).max(axis=0))
            j = int(np.argmax(off))
            out["events"].append(f"{name} at {t[k] - t[0]:.1f} s: J{j + 1} got {off[j]:.1f}° off the recording")
            continue
        moved = np.degrees(np.abs(q[after] - q[k - 1]).max(axis=0))
        j = int(np.argmax(moved))
        out["events"].append(f"{name} at {t[k] - t[0]:.1f} s: J{j + 1} moved {moved[j]:.1f}°, "
                             f"up to {np.abs(qd[after, j]).max():.2f} rad/s")
    return out


def _parts(path: Path) -> list[Path]:
    """A run's ``_playback_<n>.npz`` files, in the order played."""
    found = path.parent.glob(f"{path.stem}_playback_*.npz")
    return sorted(found, key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def report(path: Path) -> str:
    """``path``: a run's log (``logs/gravity_comp_<time>.npz``), which need not exist yet."""
    parts = _parts(path)
    if parts:  # one playback each, as the lines of the playbacks file
        logs = [np.load(p) for p in parts]
        runs = [(d, slice(0, len(d["t"]))) for d in logs]
    elif path.exists():
        d = np.load(path)
        if "replay_time" not in d:
            return f"{path.name}: written before this report existed (no replay_time column)."
        runs = [(d, rows) for rows in _runs(d["mode"] == REPLAY_MODE)]
    else:
        return f"{path.name}: no such log, and no playback of its run."
    if not runs:
        return f"{path.name}: no playback in this log."
    notes = path.with_name(path.stem + "_playbacks.jsonl")
    said = [json.loads(line) for line in notes.read_text().splitlines()] if notes.exists() else []
    said = said if len(said) == len(runs) else [None] * len(runs)  # one line per playback, in order
    lines, summary = [f"# {path.name}", ""], []
    for k, ((d, rows), note) in enumerate(zip(runs, said), start=1):
        p = playback(d, rows)
        how = p["controller"] + (f", {note['waypoint_hz']:g} Hz waypoints" if note and note.get("waypoint_hz") else "")
        lines.append(f"## Playback {k}: {how}, {p['seconds']:.1f} s")
        if note:
            keep = ("kp", "kd", "max_torque", "fade_s", "clutch_gain_scale", "computed_damping", "damp_to_setpoint",
                    "speed_cutoff_hz", "service_hz", "stiffness", "gravity", "p", "d", "i",
                    "cap_mA", "lookahead_ms")
            lines.append("  ".join(f"{key}={note[key]}" for key in keep if key in note))
        if np.isnan(p["typical"]).all():
            lines += ["Nothing to measure: it ended before the controller was fully on.", ""]
            summary.append(f"| {k} | {how} | " + " | " * len(p["typical"]) + " |")
            continue
        lines += ["", "| J | typical ° | largest ° | lag ms | still ° | buzz rad/s | mA |", "|---|---|---|---|---|---|---|"]
        for j in range(len(p["typical"])):
            def cell(x, fmt):
                return "" if np.isnan(x) else format(x, fmt)

            lines.append(f"| {j + 1} | {cell(p['typical'][j], '.2f')} | {cell(p['largest'][j], '.2f')} "
                         f"| {cell(p['lag_ms'][j], '.0f')} | {cell(p['still'][j], '.2f')} "
                         f"| {cell(p['buzz'][j], '.3f')} | {cell(p['mA'][j], '.0f')} |")
        lines += [f"- {e}" for e in p["events"]] + [""]
        lag = f"{np.nanmean(p['lag_ms']):.0f}" if np.isfinite(p["lag_ms"]).any() else ""
        summary.append(f"| {k} | {how} | " + " | ".join("" if np.isnan(x) else f"{x:.1f}" for x in p["typical"])
                       + f" | {lag} |")
    n = runs[0][0]["raw_gello"].shape[1]
    lines += ["## Side by side: typical error ° per joint, mean lag ms", "",
              "| # | controller | " + " | ".join(f"J{j + 1}" for j in range(n)) + " | lag |",
              "|---|---|" + "---|" * (n + 1), *summary]
    return "\n".join(lines)


def main() -> None:
    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:  # the newest run: its files all start with gravity_comp_<date>_<time>
        stems = sorted({"_".join(p.stem.split("_")[:4]) for p in LOG_DIR.glob("gravity_comp_*_playback*")})
        if not stems:
            raise SystemExit(f"No playback found in {LOG_DIR}.")
        paths = [LOG_DIR / f"{stems[-1]}.npz"]
    print("\n\n".join(report(p) for p in paths))


if __name__ == "__main__":
    main()
