"""Bathymetric map from the field sonar run (sonar_read3) and the GPS track.

Each sonar return (fan angle a, range r) becomes a sounding
    s = p + R (m + r b(a)),
as in the article: p is the GPS position (NED; down from the ROV's depth
sensor), R the ROV attitude from the recording's ATTITUDE messages, m the
mount offset from the recording header and b the beam direction in the body
frame (FRD).

The Omniscan is tilted down to one side (article, Fig. mounting), but the
header stores no tilt. Each ping's returns lie on a line in the fan plane, so
the fan cuts the seabed along a line. The fan's tilt, its plane (across- or
along-track) and the side it looks to are chosen as the geometry under which
soundings from different passes over the same cell agree best.

Seabed returns per ping are picked with a RANSAC line fit in the fan plane,
which drops water-column clutter and multipath.

Reads gps_ned(in).csv, the sonar_read3 CSV and the 09-57 recording.
Writes imgs/sonar_bathymetry.png and field_soundings.csv (x = east,
y = north, sonar_depth = depth below surface [m], positive down).
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_dr_gt import INK, INK_2, SURFACE, save, style
from data import load_gps
from sonar_field import SOUNDINGS, load_run

RANSAC_TOL = 0.3      # max distance from the ping's seabed line [m]
RANSAC_ITERS = 60
MIN_INLIERS = 30
CELL_FIT = 0.5        # cell size for the geometry consistency test [m]
PASS_S = 20.0         # soundings this far apart in time count as different passes
CELL_MAP = 0.25       # map resolution [m]
MIN_PER_CELL = 3
TILTS_DEG = np.arange(20, 62, 2)
RNG = np.random.default_rng(0)


def seabed_inliers(son):
    """Mask of returns on each ping's dominant line (RANSAC in the fan plane)."""
    a = np.radians(son.angle_deg.values)
    u, w = son.range_m.values * np.sin(a), son.range_m.values * np.cos(a)
    keep = np.zeros(len(son), bool)
    starts = np.flatnonzero(np.r_[True, np.diff(son.ping_number.values) != 0])
    for lo, hi in zip(starts, np.r_[starts[1:], len(son)]):
        if hi - lo < MIN_INLIERS:
            continue
        P = np.c_[u[lo:hi], w[lo:hi]]
        i, j = RNG.integers(0, hi - lo, (2, RANSAC_ITERS))
        d = P[j] - P[i]                                   # one candidate line per row
        n = np.hypot(d[:, 0], d[:, 1])
        dist = np.abs(np.einsum("kpc,kc->kp", P[None] - P[i][:, None], np.c_[-d[:, 1], d[:, 0]]))
        inliers = dist < RANSAC_TOL * n[:, None]
        counts = np.where(n >= 0.5, inliers.sum(1), -1)   # skip near-degenerate pairs
        k = counts.argmax()
        if counts[k] >= MIN_INLIERS:
            keep[lo:hi] = inliers[k]
    return keep


def rot_body_to_ned(roll, pitch, yaw):
    """ZYX Euler rotation matrices, shape (n, 3, 3)."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch),
                              np.sin(pitch), np.cos(yaw), np.sin(yaw))
    return np.stack([
        np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        np.stack([-sp, cp * sr, cp * cr], -1),
    ], -2)


def beams(angle_rad, tilt, plane, side):
    """Unit beam directions in the body frame (FRD).

    The fan is a vertical plane, rotated by `tilt` [rad] so that its
    negative-angle edge points down; `plane` is "across" (body y-z) or "along" (body x-z),
    and `side` (+1/-1) picks starboard/port or forward/aft.
    """
    lateral, down = side * np.sin(angle_rad + tilt), np.cos(angle_rad + tilt)
    zero = np.zeros_like(down)
    if plane == "across":
        return np.c_[zero, lateral, down]
    return np.c_[lateral, zero, down]


def project(pts, p, R, mnt, tilt_deg, plane, side):
    """Soundings (north, east, depth) for one mount geometry."""
    offset = np.array([mnt["mount_x"], mnt["mount_y"], mnt["mount_z"]])
    if plane == "across":
        offset[1] *= side
    body = offset + pts.range_m.values[:, None] * beams(
        np.radians(pts.angle_deg.values), np.radians(tilt_deg), plane, side)
    return np.einsum("nij,nj->ni", R, body) + p


def nav_at(pts, gps, att):
    """GPS position p (north, east, down) and ROV attitude R at each return."""
    p = np.c_[np.interp(pts.t, gps.time, gps.north),
              np.interp(pts.t, gps.time, gps.east),
              np.interp(pts.boot_s, att.boot_s, att.depth)]
    R = rot_body_to_ned(*(np.interp(pts.boot_s, att.boot_s, att[c])
                          for c in ("roll", "pitch", "yaw")))
    return p, R


def pass_disagreement(ned, t):
    """Median spread of per-pass median depths in cells crossed by >1 pass."""
    df = pd.DataFrame({"i": np.floor(ned[:, 0] / CELL_FIT),
                       "j": np.floor(ned[:, 1] / CELL_FIT),
                       "k": np.floor(t / PASS_S), "d": ned[:, 2]})
    per_pass = df.groupby(["i", "j", "k"]).d.median()
    g = per_pass.groupby(level=[0, 1]).agg(["max", "min", "size"])
    return (g["max"] - g["min"])[g["size"] > 1].median()


def grid(ned, cell):
    df = pd.DataFrame({"i": np.floor(ned[:, 0] / cell).astype(int),
                       "j": np.floor(ned[:, 1] / cell).astype(int), "d": ned[:, 2]})
    g = df.groupby(["i", "j"]).d.agg(["median", "std", "size"])
    g = g[g["size"] >= MIN_PER_CELL]
    i0, j0 = g.index.get_level_values(0), g.index.get_level_values(1)
    shape = (i0.max() - i0.min() + 1, j0.max() - j0.min() + 1)
    med, std = np.full(shape, np.nan), np.full(shape, np.nan)
    med[i0 - i0.min(), j0 - j0.min()] = g["median"]
    std[i0 - i0.min(), j0 - j0.min()] = g["std"]
    extent = [j0.min() * cell, (j0.max() + 1) * cell,
              i0.min() * cell, (i0.max() + 1) * cell]
    return med, std, extent


def main():
    gps = load_gps()
    son, att, mnt = load_run()

    pts = son[seabed_inliers(son)].reset_index(drop=True)
    print(f"seabed returns: {len(pts):,} of {len(son):,} "
          f"in {pts.ping_number.nunique()} of {son.ping_number.nunique()} pings")
    p, R = nav_at(pts, gps, att)

    # Mount geometry: the one under which separate passes agree best.
    sub = RNG.choice(len(pts), min(len(pts), 150_000), replace=False)
    pts_s, p_s, R_s = pts.iloc[sub], p[sub], R[sub]
    print("best tilt per fan plane and side (median pass-to-pass depth spread):")
    best = {}
    for plane, side in itertools.product(("across", "along"), (1, -1)):
        spreads = [pass_disagreement(project(pts_s, p_s, R_s, mnt, tilt, plane, side),
                                     pts_s.t.values) for tilt in TILTS_DEG]
        k = int(np.argmin(spreads))
        best[plane, side] = (spreads[k], TILTS_DEG[k])
        print(f"  {plane:6s} side={side:+d}: tilt {TILTS_DEG[k]:.0f} deg, {spreads[k]:.3f} m")
    (plane, side), (_, tilt_deg) = min(best.items(), key=lambda kv: kv[1][0])

    ned = project(pts, p, R, mnt, tilt_deg, plane, side)
    pd.DataFrame({"x": ned[:, 1], "y": ned[:, 0], "sonar_depth": ned[:, 2]}
                 ).to_csv(SOUNDINGS, index=False)
    print(f"Saved {SOUNDINGS.name} ({len(ned):,} soundings), depth "
          f"{np.percentile(ned[:, 2], 1):.2f}..{np.percentile(ned[:, 2], 99):.2f} m (1-99 %)")

    med, std, extent = grid(ned, CELL_MAP)
    track = (gps.time >= pts.t.min()) & (gps.time <= pts.t.max())
    lo, hi = np.nanpercentile(med, [2, 98])

    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), facecolor=SURFACE)
    for ax, img, cmap, label, vlim in (
            (axs[0], med, "viridis", "depth below surface [m]", (lo, hi)),
            (axs[1], std, "magma", "sounding std in cell [m]",
             (0, np.nanpercentile(std, 98)))):
        im = ax.imshow(img, origin="lower", extent=extent, cmap=cmap,
                       vmin=vlim[0], vmax=vlim[1], interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, label=label, shrink=0.85)
        if ax is axs[0]:
            cb.ax.invert_yaxis()
        ax.plot(gps.east, gps.north, color=INK_2, lw=0.8, alpha=0.4, label="GPS (whole log)")
        ax.plot(gps.east[track], gps.north[track], color=INK, lw=1.4, label="GPS during sonar")
        ax.plot(0, 0, "s", color=INK, ms=5, label="GPS start / origin")
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        ax.set_aspect("equal")
        style(ax)
    axs[0].set_title(f"Seabed depth, median per {CELL_MAP} m cell "
                     f"(fan {plane}-track, side {side:+d}, tilt {tilt_deg:.0f}°)",
                     loc="left", fontsize=10)
    axs[1].set_title("Spread of soundings per cell", loc="left", fontsize=10)
    axs[0].legend(fontsize=8, loc="lower right")
    save(fig, "sonar_bathymetry.png")


if __name__ == "__main__":
    main()
