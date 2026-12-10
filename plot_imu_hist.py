"""Histograms of the field IMU channels, one panel per axis.

Writes imgs/gyro_hist.png (gx, gy, gz) and imgs/accel_hist.png (ax, ay, az).
"""

from pathlib import Path

import matplotlib.pyplot as plt

from data import load_imu

SERIES = "#2a78d6"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def plot_hist(imu, channels, xlabel, title, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), facecolor=SURFACE)

    for ax, ch in zip(axes, channels):
        x = imu[ch]
        ax.hist(x, bins=100, color=SERIES, edgecolor=SURFACE, linewidth=0.5)
        ax.set_yscale("log")
        ax.set_facecolor(SURFACE)
        ax.set_title(ch, color=INK, fontsize=13, loc="left")
        ax.set_xlabel(xlabel, color=INK_2)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2)
        ax.text(
            0.98, 0.97,
            f"mean {x.mean():.4g}\nstd  {x.std():.4g}\nmin  {x.min():.4g}\nmax  {x.max():.4g}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=INK_2, family="monospace",
        )

    axes[0].set_ylabel("Count (log scale)", color=INK_2)
    fig.suptitle(
        f"{title} (n = {len(imu)}, 100 Hz)",
        color=INK, fontsize=14, x=0.01, ha="left",
    )
    fig.tight_layout()
    Path("imgs").mkdir(exist_ok=True)
    fig.savefig(Path("imgs") / out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved imgs/{out}")


if __name__ == "__main__":
    imu = load_imu()
    plot_hist(imu, ["gx", "gy", "gz"], "Angular rate [rad/s]",
              "Field IMU gyro distributions", "gyro_hist.png")
    plot_hist(imu, ["ax", "ay", "az"], "Specific force [m/s²]",
              "Field IMU accelerometer distributions", "accel_hist.png")
