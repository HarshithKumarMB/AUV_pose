"""GPS track and ground truth over the GP bathymetry map.

Assumes the map's local (easting, northing) and the GPS NED frame share the
same origin. Reads vecchia_field.pkl (fit_field_gp.py), smoothed_nav.csv (build_dr_gt.py)
and gps_ned(in).csv. Writes imgs/track_on_map.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bathymetry_map import BathymetryMap
from build_dr_gt import INK, SMOOTH, DR, save
from data import load_gps

STD_MASK = 0.5   # hide map where the GP std exceeds this [m] (no data nearby)


def main():
    bmap = BathymetryMap()
    gps = load_gps()
    gt = pd.read_csv("smoothed_nav.csv")
    dr = pd.read_csv("dead_reckoning.csv")

    lo, hi = bmap.bounds_en
    e_lo = min(lo[0], gps.east.min()) - 1
    e_hi = max(hi[0], gps.east.max()) + 1
    n_lo = min(lo[1], gps.north.min()) - 1
    n_hi = max(hi[1], gps.north.max()) + 1
    E, N = np.meshgrid(np.linspace(e_lo, e_hi, 400), np.linspace(n_lo, n_hi, 300))
    d, s = bmap.depth_ned(N.ravel(), E.ravel())
    d = np.where(s < STD_MASK, d, np.nan).reshape(E.shape)

    # Map std along the ground-truth track (how much of the run the map covers).
    _, s_gt = bmap.depth_ned(gt.pN.values[::100], gt.pE.values[::100])
    print(f"GT track points with map std < {STD_MASK} m: "
          f"{(s_gt < STD_MASK).mean() * 100:.0f} %")

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(d, origin="lower", extent=[e_lo, e_hi, n_lo, n_hi],
                   cmap="viridis_r")
    fig.colorbar(im, ax=ax, label=f"seabed depth [m] (shown where std < {STD_MASK} m)")
    ax.plot(gps.east, gps.north, "o", ms=2.5, color="0.4", alpha=0.6, label="GPS")
    ax.plot(gt.pE, gt.pN, color=SMOOTH, lw=1.8, label="GPS+IMU (GT)")
    ax.plot(dr.pE, dr.pN, color=DR, lw=1.4, label="IMU")
    ax.plot(0, 0, "s", color=INK, ms=6, label="Start / origin")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title("Track over GP bathymetry map (shared origin assumed)", loc="left")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "track_on_map.png")


if __name__ == "__main__":
    main()
