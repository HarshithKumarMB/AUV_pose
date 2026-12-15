"""Test whether the field IMU accelerations were derived from the GPS.

Reproduces and extends the evidence from the 2026-12-10 analysis (notes in
imu_from_gps_evidence.md):

1. The GPS log is rounded: N/E are whole multiples of the NMEA resolution
   (1e-4 arcmin = 0.185 m north, 0.104 m east at 55.86 N, as stored in the
   GGA messages of ../data/csv/field.csv) and the height moves in 0.1 m
   steps.
2. Over every 2 s window, the IMU-predicted change in velocity (triangle-
   weighted integral of the acceleration) matches the GPS displacement change
   p[k+1] - 2 p[k] + p[k-1] to well under a millimetre on all three axes
   (ax = north, ay = east, az - g = down).
3. Bound for a real IMU: even a perfect accelerometer measuring the true
   motion would miss the GPS rounding, whose displacement change has
   std q / sqrt(2) (uniform rounding error, std q / sqrt(12), times sqrt(6)).
   That is 7-13 cm, before any GPS noise. The observed mismatch is
   ~0.2-0.3 mm, i.e. the accelerations know the rounded GPS output.
4. While the GPS displacement change is exactly zero, the IMU prediction is
   essentially zero too.
5. At-rest accelerometer noise is 6-14x below the MPU-6000 datasheet.

Run: nix develop -c python check_imu_from_gps.py
Writes imgs/imu_vs_gps_displacement_change.png.
"""

import os

import numpy as np

from data import load_gps, load_imu

G0 = 9.80665
IMU_HZ, GPS_HZ = 100, 1
T_STILL = 2.0                       # vehicle is stationary for the first 2 s
EARTH_R = 6371000.0
Q_DOWN = 0.1                        # NMEA GGA altitude resolution [m]
# MPU-6000 (PS-MPU-6000A-00 rev 3.4): 400 ug/sqrt(Hz), 50 Hz bandwidth at 100 Hz
SIGMA_ACC_SAMPLE = 400e-6 * G0 * np.sqrt(IMU_HZ / 2)
AXES = ("North", "East", "Down")

GPS_C, IMU_C = "#52514e", "#2a78d6"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def quantisation(gps):
    """GPS N/E are integer multiples of the NMEA resolution; returns quanta."""
    print("== 1. GPS quantisation")
    qN = 1e-4 / 60 * np.pi / 180 * EARTH_R      # 1e-4 arcmin latitude [m]
    dE = np.abs(np.diff(gps.east.values))
    qE = dE[dE > 1e-6].min()
    devN = np.abs(gps.north / qN - (gps.north / qN).round()).max()
    devE = np.abs(gps.east / qE - (gps.east / qE).round()).max()
    print(f"north quantum {qN:.4f} m (1e-4 arcmin), max dev from integer {devN:.3f}")
    print(f"east  quantum {qE:.4f} m, max dev from integer {devE:.3f}")
    print(f"implied latitude {np.degrees(np.arccos(qE / qN)):.2f} deg")
    dd = np.round(np.diff(gps.down.values), 3)
    vals, counts = np.unique(dd, return_counts=True)
    print("down steps per fix:", dict(zip(vals.tolist(), counts.tolist())))
    return np.array([qN, qE, Q_DOWN])


def nav_accel(imu):
    """Bias-free kinematic acceleration in NED from the frame-aligned IMU.

    ax, ay are already north/east; az includes gravity and az - g is *down*.
    The stationary mean is removed, which takes out gravity and the bias.
    """
    a = imu[["ax", "ay", "az"]].values
    return a - a[(imu.time < T_STILL).values].mean(0)


def displacement_changes(acc, P):
    """GPS displacement change vs. IMU prediction over each 2 s window.

    p[k+1] - 2p[k] + p[k-1] = integral of a(t) * triangle(t) dt over [k-1, k+1].
    """
    dt = 1 / IMU_HZ
    n = IMU_HZ // GPS_HZ
    w = np.r_[np.arange(n) * dt, (n - np.arange(n)) * dt]     # triangle kernel
    K = min(len(P) - 1, len(acc) // n - 1)
    gps_dd, imu_dd = [], []
    for k in range(1, K):
        seg = acc[(k - 1) * n:(k + 1) * n]
        imu_dd.append((w[:, None] * seg).sum(0) * dt)
        gps_dd.append(P[k + 1] - 2 * P[k] + P[k - 1])
    return np.array(gps_dd), np.array(imu_dd)


def main():
    imu, gps = load_imu(), load_gps()
    q = quantisation(gps)

    a = nav_accel(imu)
    P = gps[["north", "east", "down"]].values
    g, m = displacement_changes(a, P)
    rms = lambda x: np.sqrt((x ** 2).mean(0))

    print("\n== 2. IMU-predicted vs GPS displacement change (2 s windows, N E D)")
    print(f"  GPS displ.-change RMS     {rms(g).round(4)} m")
    print(f"  IMU prediction RMS        {rms(m).round(4)} m")
    print(f"  mismatch RMS              {rms(g - m).round(5)} m")
    print("  correlation               "
          f"{np.round([np.corrcoef(g[:, j], m[:, j])[0, 1] for j in range(3)], 5)}")
    print(f"  mismatch if az were 'up'  {rms(g[:, 2] + m[:, 2]):.4f} m")

    print("\n== 3. Lower bound for a real IMU (GPS rounding alone, q/sqrt(2))")
    print(f"  expected mismatch >=      {(q / np.sqrt(2)).round(3)} m")
    print(f"  observed / bound          {(rms(g - m) / (q / np.sqrt(2))).round(4)}")

    print("\n== 4. Windows where the GPS does not move")
    for j, name in enumerate(AXES):
        zero = np.abs(g[:, j]) < 1e-9
        print(f"  {name:5s}: {zero.sum():3d} windows with GPS displacement change exactly 0; "
              f"IMU prediction RMS there {np.sqrt((m[zero, j] ** 2).mean()):.5f} m")

    print("\n== 5. At-rest accelerometer noise (first 2 s)")
    still = imu.time < T_STILL
    for c in ("ax", "ay", "az"):
        s = imu[c][still].std()
        print(f"  {c} std {s:.5f} m/s^2  ({SIGMA_ACC_SAMPLE / s:.0f}x below datasheet)")
    print(f"  MPU-6000 datasheet per-sample sigma: {SIGMA_ACC_SAMPLE:.4f} m/s^2")

    plot(g, m, q)



def plot(g, m, q):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 2, figsize=(13, 10), facecolor=SURFACE,
                           gridspec_kw={"width_ratios": [2, 1]})
    t = np.arange(1, len(g) + 1)
    for j, name in enumerate(AXES):
        a = ax[j, 0]
        a.plot(t, g[:, j], color=GPS_C, lw=2.5, label="GPS displacement change")
        a.plot(t, m[:, j], color=IMU_C, lw=1.2, ls="--", label="IMU prediction")
        a.set_ylabel(f"{name} [m]")
        a.set_title(f"{name}: change in 1 s displacement "
                    f"(GPS quantum {q[j]:.3f} m)", loc="left", color=INK)
        if j == 0:
            a.legend(fontsize=9, loc="upper right", facecolor=SURFACE,
                     edgecolor=GRID, framealpha=0.95)

        b = ax[j, 1]
        lim = np.abs(g[:, j]).max() * 1.1
        b.plot([-lim, lim], [-lim, lim], color=GRID, lw=1)
        b.scatter(g[:, j], m[:, j], s=14, color=IMU_C, edgecolor="none")
        b.set_xlabel("GPS [m]")
        b.set_ylabel("IMU prediction [m]")
        b.set_aspect("equal")
        mis = np.sqrt(((g[:, j] - m[:, j]) ** 2).mean()) * 1000
        b.set_title(f"{name}: mismatch RMS {mis:.2f} mm", loc="left", color=INK)
    ax[2, 0].set_xlabel("GPS fix index [s]")

    for a in ax.flat:
        a.set_facecolor(SURFACE)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=INK_2)
        a.xaxis.label.set_color(INK_2)
        a.yaxis.label.set_color(INK_2)
    fig.tight_layout()
    os.makedirs("imgs", exist_ok=True)
    fig.savefig("imgs/imu_vs_gps_displacement_change.png", dpi=150, facecolor=SURFACE)
    print("\nSaved imgs/imu_vs_gps_displacement_change.png")


if __name__ == "__main__":
    main()
