"""INS/GPS fusion: Kalman filter + Rauch-Tung-Striebel smoother.

The IMU (100 Hz) drives the prediction; GPS NED positions (1 Hz) are the
measurements. The IMU accelerations were already rotated into the GPS frame
during preprocessing (ax = north, ay = east, az = up incl. gravity), so no
attitude is estimated and the model is linear.

State (9): pN pE pD | vN vE vD | b_aN b_aE b_aD

Writes smoothed_nav.csv, imgs/smoother.png, dead_reckoning.csv and
imgs/dead_reckoning_vs_gps.png.
"""

import os

import numpy as np
import pandas as pd

from data import load_gps, load_imu

# ---------------------------------------------------------------------------
# Noise parameters (1-sigma), grounded in the datasheets where they give a value.
#
# IMU: Pixhawk (assumed MPU-6000), InvenSense PS-MPU-6000A-00 rev 3.4, sec. 6.2
#   accel noise PSD        400 ug/sqrt(Hz)      (@10 Hz, AFS_SEL=0, ODR=1 kHz)
#   accel zero-g offset    +-50 mg (X, Y), +-80 mg (Z)   initial tolerance
# GPS: Adafruit Ultimate GPS = CDTop CD-PA1616S, datasheet V.04
#   position accuracy      3.0 m CEP50 without aid, 2.5 m CEP50 with SBAS
#   velocity accuracy      0.1 m/s without aid, 0.05 m/s with SBAS
#   no vertical accuracy is specified.
#
# The datasheets give no bias random walk; that value is an engineering guess.
# USE_DATASHEET_GPS=False uses the likelihood-tuned GPS noise instead
# (the GPS track in this dataset is far cleaner than the receiver spec).
# ---------------------------------------------------------------------------
G0 = 9.80665
CEP50_TO_SIGMA = 1 / 1.1774   # 2D circular Gaussian: CEP50 = 1.1774 sigma

SIGMA_ACC = 400e-6 * G0               # accel noise density    [m/s^2/sqrt(Hz)]
SIGMA_BACC_RW = 1e-4                  # accel bias random walk [m/s^2/sqrt(s)]  (guess)

USE_DATASHEET_GPS = True
if USE_DATASHEET_GPS:
    SIGMA_GPS_NE = 3.0 * CEP50_TO_SIGMA   # ~2.55 m per axis, without aid
    SIGMA_GPS_D = 1.5 * SIGMA_GPS_NE      # not in datasheet; vertical ~1.5x rule of thumb
else:
    SIGMA_GPS_NE = 0.005                  # likelihood-tuned on this dataset
    SIGMA_GPS_D = 0.1

# Flat trajectory: the vehicle stays at constant depth (at the surface), so the
# GPS altitude is noise. Replace it with a pseudo-measurement down = 0.
FLAT = True
SIGMA_FLAT = 0.02                     # how tightly depth is held at 0 [m]

# Initial uncertainty. Biases start from the stationary calibration, so their
# sigma is the residual after calibration, not the datasheet's +-50 mg.
SIGMA0_POS = SIGMA_GPS_NE
SIGMA0_VEL = 0.05
SIGMA0_BACC = 0.05

# The vehicle starts accelerating at ~2-5 s; only the first 2 s are truly still.
T_STILL = 2.0

N = 9
IP, IV, IBA = slice(0, 3), slice(3, 6), slice(6, 9)
H = np.zeros((3, N))
H[:, IP] = np.eye(3)
R = np.diag([SIGMA_GPS_NE**2, SIGMA_GPS_NE**2,
             (SIGMA_FLAT if FLAT else SIGMA_GPS_D) ** 2])


def gps_index(imu_t, gps):
    """Map each GPS fix to the IMU sample at the same time (-1 if none)."""
    k = np.full(len(imu_t), -1)
    for j, t in enumerate(gps.time.values):
        i = np.searchsorted(imu_t, t - 1e-9)
        if i < len(imu_t) and abs(imu_t[i] - t) < 1e-6:
            k[i] = j
    return k


def nav_accel(imu):
    """Kinematic acceleration in NED from the frame-aligned IMU (before bias).

    ax, ay are north/east; az is 'up' and includes gravity (~ +g at rest).
    """
    g = imu.az[imu.time < T_STILL].mean()       # gravity as read while still
    return np.column_stack([imu.ax, imu.ay, g - imu.az])


def stationary_biases(imu):
    """Accelerometer biases (N, E, D) from the stationary start."""
    still = imu.time < T_STILL
    a = nav_accel(imu)[still]
    return a.mean(axis=0)            # D is 0 by construction (g is taken from it)


def transition(dt):
    """Linear model x' = F x + B a: constant-acceleration with bias states."""
    F = np.eye(N)
    F[IP, IV] = np.eye(3) * dt
    F[IP, IBA] = -0.5 * dt**2 * np.eye(3)
    F[IV, IBA] = -dt * np.eye(3)
    B = np.zeros((N, 3))
    B[IP] = 0.5 * dt**2 * np.eye(3)
    B[IV] = dt * np.eye(3)
    Q = np.diag([0.0] * 3 + [SIGMA_ACC**2 * dt] * 3 + [SIGMA_BACC_RW**2 * dt] * 3)
    return F, B, Q


def run_filter(imu, gps):
    t = imu.time.values
    a = nav_accel(imu)
    k = gps_index(t, gps)
    z_all = gps[["north", "east", "down"]].values.copy()
    if FLAT:
        z_all[:, 2] = 0.0

    x = np.zeros(N)
    x[IP] = z_all[0]
    x[IBA] = stationary_biases(imu)
    P = np.diag([SIGMA0_POS**2] * 3 + [SIGMA0_VEL**2] * 3 + [SIGMA0_BACC**2] * 3)

    n = len(t)
    xs_p, Ps_p = np.zeros((n, N)), np.zeros((n, N, N))
    xs_f, Ps_f = np.zeros((n, N)), np.zeros((n, N, N))
    Fs = np.zeros((n, N, N))
    nll = 0.0

    for i in range(n):
        if i > 0:
            F, B, Q = transition(t[i] - t[i - 1])
            x = F @ x + B @ a[i - 1]
            P = F @ P @ F.T + Q
            Fs[i] = F
        xs_p[i], Ps_p[i] = x, P

        if k[i] >= 0:
            y = z_all[k[i]] - H @ x
            S = H @ P @ H.T + R
            Si = np.linalg.inv(S)
            K = P @ H.T @ Si
            x = x + K @ y
            IKH = np.eye(N) - K @ H
            P = IKH @ P @ IKH.T + K @ R @ K.T      # Joseph form
            nll += 0.5 * (y @ Si @ y + np.log(np.linalg.det(S)))

        xs_f[i], Ps_f[i] = x, P

    return nll, (xs_p, Ps_p, xs_f, Ps_f, Fs)


def rts(xs_p, Ps_p, xs_f, Ps_f, Fs):
    """Rauch-Tung-Striebel backward pass."""
    xs, Ps = xs_f.copy(), Ps_f.copy()
    for i in range(len(xs) - 2, -1, -1):
        C = np.linalg.solve(Ps_p[i + 1].T, Fs[i + 1] @ Ps_f[i].T).T  # Pf F' Pp^-1
        xs[i] = xs_f[i] + C @ (xs[i + 1] - xs_p[i + 1])
        Ps[i] = Ps_f[i] + C @ (Ps[i + 1] - Ps_p[i + 1]) @ C.T
    return xs, Ps


def dead_reckon(imu, x0):
    """IMU-only integration from x0, no GPS. Biases are taken from x0."""
    t = imu.time.values
    a = nav_accel(imu)
    xs = np.zeros((len(t), N))
    xs[0] = x = x0.copy()
    for i in range(1, len(t)):
        F, B, _ = transition(t[i] - t[i - 1])
        x = F @ x + B @ a[i - 1]
        if FLAT:                      # known constraint, not a GPS measurement
            x[2] = x[5] = 0.0
        xs[i] = x
    return xs


def main():
    imu, gps = load_imu(), load_gps()
    gps = gps[gps.time <= imu.time.iloc[-1]]

    # --- filter + smoother ---
    nll, store = run_filter(imu, gps)
    xs_f = store[2]
    xs_s, Ps_s = rts(*store)
    print(f"neg. log-likelihood = {nll:.1f}")

    t = imu.time.values
    sd = np.sqrt(np.diagonal(Ps_s, axis1=1, axis2=2))
    cols = ["pN", "pE", "pD", "vN", "vE", "vD", "b_aN", "b_aE", "b_aD"]
    out = pd.DataFrame(xs_s, columns=cols)
    for j, c in enumerate(cols):
        out[f"sd_{c}"] = sd[:, j]
    out.insert(0, "time", t)
    out.to_csv("smoothed_nav.csv", index=False)
    print("Saved smoothed_nav.csv")

    k = gps_index(t, gps) >= 0
    for name, xs in (("filter", xs_f), ("smoother", xs_s)):
        r = gps[["north", "east", "down"]].values[: k.sum()] - xs[k][:, :3]
        print(f"{name:8s} RMS residual to GPS  N {np.sqrt((r[:,0]**2).mean()):.3f}"
              f"  E {np.sqrt((r[:,1]**2).mean()):.3f}  D {np.sqrt((r[:,2]**2).mean()):.3f} m")
    print("smoothed accel bias (mean) N, E, D: %s m/s^2"
          % np.round(xs_s[:, IBA].mean(0), 4))

    # --- dead reckoning: same start, stationary-calibrated biases, no GPS ---
    x0 = np.zeros(N)
    x0[IP] = gps[["north", "east", "down"]].values[0]
    if FLAT:
        x0[2] = 0.0
    x0[IBA] = stationary_biases(imu)
    xs_dr = dead_reckon(imu, x0)
    out_dr = pd.DataFrame(xs_dr[:, :6], columns=cols[:6])
    out_dr.insert(0, "time", t)
    out_dr.to_csv("dead_reckoning.csv", index=False)
    print("Saved dead_reckoning.csv")

    for name, xs in (("dead reckoning", xs_dr), ("smoother", xs_s)):
        e = np.hypot(*(xs[k][:, :2] - gps[["north", "east"]].values[: k.sum()]).T)
        print(f"{name:15s} horizontal error vs GPS: final {e[-1]:.3f} m, max {e.max():.3f} m")
    plot(t, xs_s, gps, xs_dr)
    plot_dr(xs_dr, xs_s, gps)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
SMOOTH, DR = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def save(fig, name):
    fig.tight_layout()
    os.makedirs("imgs", exist_ok=True)
    fig.savefig(f"imgs/{name}", dpi=150, facecolor=SURFACE)
    print(f"Saved imgs/{name}")


def plot_dr(xs_dr, xs_s, gps):
    """IMU-only vs GPS+IMU horizontal trajectory."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=SURFACE)
    ax.plot(gps.east, gps.north, "o", ms=3, color=INK_2, alpha=0.5, label="GPS")
    ax.plot(xs_dr[:, 1], xs_dr[:, 0], color=DR, lw=1.6, label="IMU")
    ax.plot(xs_s[:, 1], xs_s[:, 0], color=SMOOTH, lw=2, label="GPS+IMU")
    ax.plot(xs_s[0, 1], xs_s[0, 0], "s", color=INK, ms=6, label="Start")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title("Horizontal track", loc="left", color=INK)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    style(ax)
    save(fig, "dead_reckoning_vs_gps.png")


def plot(t, xs_s, gps, xs_dr):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 8), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_v = fig.add_subplot(gs[1, 1], sharex=ax_d)

    ax_map.plot(gps.east, gps.north, "o", ms=3.5, color=INK_2, alpha=0.6, label="GPS")
    ax_map.plot(xs_dr[:, 1], xs_dr[:, 0], color=DR, lw=1.6, label="IMU")
    ax_map.plot(xs_s[:, 1], xs_s[:, 0], color=SMOOTH, lw=2, label="GPS+IMU")
    ax_map.set_xlabel("East [m]")
    ax_map.set_ylabel("North [m]")
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_title("Horizontal track", loc="left", color=INK)
    ax_map.legend(frameon=False)

    ax_d.plot(gps.time, gps.down, "o", ms=2.5, color=INK_2, alpha=0.6, label="GPS")
    ax_d.plot(t, xs_dr[:, 2], color=DR, lw=1.6, label="IMU")
    ax_d.plot(t, xs_s[:, 2], color=SMOOTH, lw=2, label="GPS+IMU")
    ax_d.invert_yaxis()
    ax_d.set_ylabel("Down [m]")
    ax_d.set_title("Depth", loc="left", color=INK)

    ax_v.plot(t, np.hypot(xs_dr[:, 3], xs_dr[:, 4]), color=DR, lw=1.6)
    ax_v.plot(t, np.hypot(xs_s[:, 3], xs_s[:, 4]), color=SMOOTH, lw=2)
    ax_v.set_ylabel("Speed [m/s]")
    ax_v.set_xlabel("Time [s]")
    ax_v.set_title("Horizontal speed", loc="left", color=INK)

    for ax in (ax_map, ax_d, ax_v):
        style(ax)
    save(fig, "smoother.png")


if __name__ == "__main__":
    main()
