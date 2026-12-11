"""Horizontal track: GPS, IMU dead reckoning, GPS+IMU ground truth (from
build_dr_gt.py) and the smoothed trajectory from pipeline.py.

Reads smoothed_nav.csv, dead_reckoning.csv (build_dr_gt.py) and
rts_smoothed_field1.csv (pipeline.py). Writes imgs/smoothed_vs_gt.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_dr_gt import INK, INK_2, SMOOTH, DR, SURFACE, save, style
from data import load_gps

SMOOTHED = "#1f9e74"


def main():
    gps = load_gps()
    gt = pd.read_csv("smoothed_nav.csv")
    dr = pd.read_csv("dead_reckoning.csv")
    sm = pd.read_csv("rts_smoothed_field1.csv")   # one row per GPS epoch; x=N, y=E

    # Final horizontal errors vs ground truth at the GPS epochs.
    gt_epochs = gt.set_index("time").loc[gps.time[: len(sm)].values]
    e_sm = np.hypot(sm.x.values - gt_epochs.pN.values,
                     sm.y.values - gt_epochs.pE.values)
    print(f"smoothed vs GT: final {e_sm[-1]:.2f} m, max {e_sm.max():.2f} m, "
          f"RMS {np.sqrt((e_sm**2).mean()):.2f} m")

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=SURFACE)
    ax.plot(gps.east, gps.north, "o", ms=3, color=INK_2, alpha=0.5, label="GPS")
    ax.plot(dr.pE, dr.pN, color=DR, lw=1.6, label="IMU")
    ax.plot(gt.pE, gt.pN, color=SMOOTH, lw=2, label="GPS+IMU (GT)")
    ax.plot(sm.y, sm.x, "--", color=SMOOTHED, lw=1.8, label="Smoothed (pipeline.py)")
    ax.plot(gt.pE.iloc[0], gt.pN.iloc[0], "s", color=INK, ms=6, label="Start")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title("Horizontal track", loc="left", color=INK)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    style(ax)
    save(fig, "smoothed_vs_gt.png")


if __name__ == "__main__":
    main()
