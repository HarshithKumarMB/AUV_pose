import holoocean
import numpy as np
import csv
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import pickle
import torch
import gpytorch
from scipy.linalg import cho_factor, cho_solve
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
from matplotlib.patches import Ellipse
from bathymetry_map import BathymetryMap

# IMU noise, Pixhawk (assumed MPU-6000), PS-MPU-6000A-00 rev 3.4, sec. 6.2:
# accel noise PSD 400 ug/sqrt(Hz). Same values as build_dr_gt.py.
G0 = 9.80665
SIGMA_ACC = 400e-6 * G0  # accel noise density [m/s^2/sqrt(Hz)]

# Accelerometer bias model.
# Initial value from the stationary start; its sigma is the averaging error of
# that mean, sigma_acc / sqrt(T_STILL). This omits misalignment and turn-on
# effects, so it is a lower bound. The random walk is not in the datasheet
# (engineering guess, as in build_dr_gt.py).
T_STILL = 2.0                              # vehicle is still for the first 2 s [s]
SIGMA_BACC0 = SIGMA_ACC / np.sqrt(T_STILL)  # initial bias sigma [m/s^2] (~2.8e-3)
SIGMA_BACC_RW = 1e-4     # bias random walk [m/s^2/sqrt(s)]

# Initial position/velocity: starts at the first GPS fix, at rest.
SIGMA_POS0 = 1.0         # [m]
SIGMA_VEL0 = 0.05        # [m/s] (as in build_dr_gt.py)


class EKF:
    def __init__(self):
        print("Initializing UKF...")

        # State:
        # [x, y, z, vx, vy, vz, b_ax, b_ay, b_az]
        self.dim_x = 9
        self.dim_z = 4

        points = MerweScaledSigmaPoints(
            n=self.dim_x,
            # alpha=1, kappa=0 gives lambda=0, so the centre covariance weight
            # Wc0 = 1 - alpha^2 + beta = 2 >= 0 and the predicted P stays PSD
            # (alpha=0.1 gave Wc0 = -96).
            alpha=1.0,
            beta=2.0,
            kappa=0.0
        )

        self.ekf = UnscentedKalmanFilter(
            dim_x=self.dim_x,
            dim_z=self.dim_z,
            dt=1.0,
            hx=self.hx,
            fx=self.fx,
            points=points
        )

        self.ekf.x = np.zeros(self.dim_x)

        self.ekf.P = np.diag([SIGMA_POS0**2] * 3 + [SIGMA_VEL0**2] * 3
                             + [SIGMA_BACC0**2] * 3)

        self.ekf.R = np.diag([
            0.5,   # position x
            0.5,   # position y
            0.5,   # position z
            0.5    # depth
        ])


        self.filtered_x = []
        self.filtered_P = []

        self.predicted_x = []
        self.predicted_P = []

        self.cross_cov = []

        # variables used by fx
        self.current_acc = np.zeros(3)
        self.current_sonar_vel = None
        self.current_depth = None
        self.current_sound = None

    #################################################################
    # State transition model
    #################################################################
    def fx(self, x, dt):

        px, py, pz, vx, vy, vz, bx, by, bz = x

        # Bias-corrected acceleration
        ax, ay, az = self.current_acc - np.array([bx, by, bz])

        px = px + vx * dt + 0.5 * ax * dt**2
        py = py + vy * dt + 0.5 * ay * dt**2
        pz = pz + vz * dt + 0.5 * az * dt**2

        vx = vx + ax * dt
        vy = vy + ay * dt
        vz = vz + az * dt

        x_new = np.array([
            px,
            py,
            pz,
            vx,
            vy,
            vz,
            bx,     # biases: random walk, mean unchanged
            by,
            bz
        ])

        # Optional sonar correction
        if self.current_sonar_vel is not None:
            beta_gp = 0.0
            x_new[2] = (
                beta_gp * (self.current_sonar_vel - self.current_sound[0])
                + (1.0 - beta_gp) * x_new[2]
            )

        # Optional depth blending
        if self.current_depth is not None:
            beta = 0.8
            x_new[2] = (
                beta * float(self.current_depth)
                + (1.0 - beta) * x_new[2]
            )

        return x_new

    #################################################################
    # Measurement model
    #################################################################
    def hx(self, x):

        return np.array([
            x[0],   # position x
            x[1],   # position y
            x[2],   # position z
            x[2]    # depth measurement
        ])

    #################################################################
    # Predict step
    #################################################################
    def predict(self, acc, sonar_vel, depth_m, dt, sound):

        print(f"Predicting with dt={dt:.3f} seconds")

        self.current_acc = acc.reshape(3)

        self.current_sonar_vel = sonar_vel
        self.current_depth = depth_m
        self.current_sound = sound

        # White-noise acceleration (datasheet density) integrated over dt,
        # per axis: [[dt^3/3, dt^2/2], [dt^2/2, dt]] * SIGMA_ACC^2.
        q = SIGMA_ACC**2
        I3 = np.eye(3)
        Q = np.zeros((9, 9))
        Q[0:3, 0:3] = q * dt**3 / 3 * I3
        Q[0:3, 3:6] = q * dt**2 / 2 * I3
        Q[3:6, 0:3] = q * dt**2 / 2 * I3
        Q[3:6, 3:6] = q * dt * I3
        Q[6:9, 6:9] = SIGMA_BACC_RW**2 * dt * I3
        self.ekf.Q = Q

        P_prev = self.ekf.P.copy()

        self.ekf.predict(dt=dt)
        self.ekf.P = 0.5 * (self.ekf.P + self.ekf.P.T)

        #self.predicted_x.append(self.ekf.x.copy())
        #self.predicted_P.append(self.ekf.P.copy())

        #self.cross_cov.append(P_prev)

        return self.ekf.x

    #################################################################
    # Update step
    #################################################################
    def update(self, position_meas, depth, sound):

        print("Updating with position measurement")

        z = np.array([
            position_meas[0],
            position_meas[1],
            position_meas[2],
            depth
        ])

        self.ekf.update(z)
        self.ekf.P = 0.5 * (self.ekf.P + self.ekf.P.T)

        self.filtered_x.append(self.ekf.x.copy())
        self.filtered_P.append(self.ekf.P.copy())

        return self.ekf.x

    #################################################################
    # Convenience properties
    #################################################################
    @property
    def x(self):
        return self.ekf.x.reshape(-1, 1)

    @property
    def P(self):
        return self.ekf.P


    def rts_smoother(self):
        print("filtered_x :", len(self.filtered_x))
        print("filtered_P :", len(self.filtered_P))
        print("predicted_x:", len(self.predicted_x))
        print("predicted_P:", len(self.predicted_P))
        print("cross_cov  :", len(self.cross_cov))
        N = len(self.filtered_x)
        if N == 0:
            return [], []
        smoothed_x = [None] * N
        smoothed_P = [None] * N
        smoothed_x[-1] = self.filtered_x[-1]
        smoothed_P[-1] = self.filtered_P[-1]
        for k in range(N - 2, -1, -1):
            P_f = self.filtered_P[k]
            P_pred = self.predicted_P[k+1]
            F = np.eye(9)
            F[0:3, 3:6] = np.eye(3) * dt
            F[0:3, 6:9] = -0.5 * dt**2 * np.eye(3)
            F[3:6, 6:9] = -dt * np.eye(3)
            #C = self.cross_cov[k]
            # G = P_f F^T P_pred^-1 via Cholesky of P_pred (no explicit inverse)
            G = cho_solve(cho_factor(P_pred), F @ P_f.T).T
            dx = (smoothed_x[k + 1]- self.predicted_x[k+1])
            smoothed_x[k] = (self.filtered_x[k]+ G @ dx)
            smoothed_P[k] = (P_f + G @ (smoothed_P[k + 1] - P_pred)@ G.T)
            smoothed_P[k] = (0.5 * (smoothed_P[k] + smoothed_P[k].T))
        return smoothed_x, smoothed_P

    


print("Loading bathymetry GP model...")

# Restores the GP with its saved covariance parameters (no refit).
bathymetry = BathymetryMap()

print("GPBoost model ready")


def predict_depth(n, e):
    """Seabed depth (positive down) and std at NED north n, east e [m]."""
    depth, sigma = bathymetry.depth_ned(n, e)
    return depth[0], sigma[0]


###############################################################################
# LOAD CSV FILES
###############################################################################

imu_df = pd.read_csv("field_imu(in).csv")

gps_df = pd.read_csv(
    "gps_ned(in).csv",
    header=None,
    names=["x", "y", "z"]
)
gps_df = gps_df.astype(float)

print(f"IMU samples : {len(imu_df)}")
print(f"GPS samples : {len(gps_df)}")

###############################################################################
# RUN UKF
###############################################################################

###############################################################################
# GRAVITY AND ACCELEROMETER BIAS FROM THE STATIONARY START
#
# ax, ay are north/east; az is down and includes gravity (~ +g at rest), so
# a_down = az - g, with g the mean az while still (see check_imu_from_gps.py).
###############################################################################

still = imu_df["time"] < T_STILL
g_still = imu_df.loc[still, "az"].mean()
acc_ned = np.column_stack([
    imu_df["ax"].values,
    imu_df["ay"].values,
    imu_df["az"].values - g_still
])
bias0 = acc_ned[still.values].mean(axis=0)   # down is 0 by construction

print(f"Gravity (still) : {g_still:.4f} m/s^2")
print(f"Initial bias    : {bias0} m/s^2")

ekf = EKF()
ekf.ekf.x[6:9] = bias0

results = []

print("Running UKF...")

gps_idx = 0
gps_interval = 100

for i in range(len(imu_df)):

    row = imu_df.iloc[i]

    ###########################################################################
    # DT
    ###########################################################################

    if i == 0:
        dt = 0.01
    else:
        dt = row["time"] - imu_df.iloc[i - 1]["time"]

        if dt <= 0:
            dt = 0.01

    ###########################################################################
    # IMU ACCELERATION
    ###########################################################################

    acc = acc_ned[i]

    ###########################################################################
    # GPS EPOCH (EVERY 100 IMU SAMPLES)
    #
    # GPS is a reference only (used for evaluation below); the filter is not
    # conditioned on it. Epochs are kept so the stored states line up with
    # the GPS fixes.
    ###########################################################################

    gps_update = False

    if (i % gps_interval == 0) and (gps_idx < len(gps_df)):

        # GP queried at the current estimate, not at the GPS fix.
        gp_depth, gp_sigma = predict_depth(ekf.ekf.x[0], ekf.ekf.x[1])
        sound = np.array([gp_depth])

        gps_update = True

        gps_idx += 1

    ###########################################################################
    # PREDICT
    #
    # depth_m = 0.0 pulls z toward the surface (pD ~ 0) at every step; this
    # replaces the GPS height that was blended in at GPS epochs.
    ###########################################################################

    x_pred = ekf.predict(
        acc=acc,
        sonar_vel=None,
        depth_m=0.0,
        dt=dt,
        sound=np.array([sound])
    )

    ###########################################################################
    # NO MEASUREMENT UPDATE: store the prediction as the filtered state at
    # GPS epochs so the RTS smoother and the evaluation still run.
    ###########################################################################

    if gps_update:

        ekf.predicted_x.append(ekf.ekf.x.copy())
        ekf.predicted_P.append(ekf.ekf.P.copy())
        ekf.cross_cov.append(ekf.ekf.P.copy())

        ekf.filtered_x.append(ekf.ekf.x.copy())
        ekf.filtered_P.append(ekf.ekf.P.copy())

    x_upd = ekf.x.flatten()

    ###########################################################################
    # STORE RESULTS
    ###########################################################################

    result = {

        "time": row["time"],

        "gps_update": int(gps_update),

        "pred_x": x_pred[0],
        "pred_y": x_pred[1],
        "pred_z": x_pred[2],

        "pred_vx": x_pred[3],
        "pred_vy": x_pred[4],
        "pred_vz": x_pred[5],

        "upd_x": x_upd[0],
        "upd_y": x_upd[1],
        "upd_z": x_upd[2],

        "upd_vx": x_upd[3],
        "upd_vy": x_upd[4],
        "upd_vz": x_upd[5]
    }

    # Add filter mean
    for j in range(9):
        result[f"mu_{j}"] = ekf.ekf.x[j]

    # Add covariance matrix
    for r in range(9):
        for c in range(9):
            result[f"P_{r}_{c}"] = ekf.ekf.P[r, c]

    results.append(result)

###############################################################################
# SAVE EKF OUTPUT
###############################################################################

ekf_df = pd.DataFrame(results)

ekf_df.to_csv(
    "ekf_output1.csv",
    index=False
)

print("Saved ekf_output1.csv")

###############################################################################
# RTS SMOOTHER
###############################################################################

print("Running RTS smoother...")

smoothed_x, smoothed_P = ekf.rts_smoother()

smooth_results = []

# One smoothed state per GPS epoch, so take the times of those epochs.
epoch_times = ekf_df.loc[ekf_df["gps_update"] == 1, "time"].values

for k, x in enumerate(smoothed_x):

    entry = {

        "time": epoch_times[k],

        "x": x[0],
        "y": x[1],
        "z": x[2],

        "vx": x[3],
        "vy": x[4],
        "vz": x[5]
    }
    # Store full smoothed mean
    for j in range(9):
        entry[f"mu_{j}"] = smoothed_x[k][j]

    # Store smoothed covariance
    for r in range(9):
        for c in range(9):
            entry[f"P_{r}_{c}"] = smoothed_P[k][r, c]

    smooth_results.append(entry)

smooth_df = pd.DataFrame(
    smooth_results
)

smooth_df.to_csv(
    "rts_smoothed_field1.csv",
    index=False
)

print("Saved rts_smoothed_field1.csv")

###############################################################################
# PLOT RESULTS
###############################################################################


'''
plt.figure(figsize=(12, 8))

# GPS trajectory
plt.plot(
    gps_df["x"],
    gps_df["y"],
    "ko-",
    markersize=3,
    linewidth=1,
    label="GPS NED"
)

# EKF
plt.plot(
    ekf_df["upd_x"],
    ekf_df["upd_y"],
    "b",
    linewidth=2,
    label="EKF"
)

# RTS
plt.plot(
    smooth_df["x"],
    smooth_df["y"],
    "r",
    linewidth=2,
    label="RTS Smoothed"
)

# Start
plt.scatter(
    gps_df["x"].iloc[0],
    gps_df["y"].iloc[0],
    color="green",
    s=100,
    label="Start"
)

# End
plt.scatter(
    gps_df["x"].iloc[-1],
    gps_df["y"].iloc[-1],
    color="magenta",
    s=100,
    label="End"
)

plt.xlabel("X Position (m)")
plt.ylabel("Y Position (m)")
plt.title("GPS vs EKF vs RTS")
plt.grid(True)
plt.axis("equal")
plt.legend()
plt.tight_layout()

plt.show()

print("Finished.")'''


filtered_xy = np.array(ekf.filtered_x)

plt.figure(figsize=(12,8))

# GPS
plt.plot(
    gps_df["x"],
    gps_df["y"],
    'ko-',
    markersize=3,
    linewidth=1,
    label="GPS"
)

# EKF
plt.plot(
    filtered_xy[:,0],
    filtered_xy[:,1],
    'b',
    linewidth=2,
    label="EKF"
)

# RTS
rts_xy = np.array(smoothed_x)

plt.plot(
    rts_xy[:,0],
    rts_xy[:,1],
    'r',
    linewidth=2,
    label="RTS"
)

# EKF covariance ellipses
ax = plt.gca()

ellipse_stride = 10

for i in range(0, len(filtered_xy), ellipse_stride):

    Pxy = ekf.filtered_P[i][:2,:2]

    vals, vecs = np.linalg.eigh(Pxy)

    vals = np.maximum(vals, 1e-6)

    angle = np.degrees(
        np.arctan2(
            vecs[1,1],
            vecs[0,1]
        )
    )

    width = 4*np.sqrt(vals[0])     # 2 sigma
    height = 4*np.sqrt(vals[1])    # 2 sigma

    e = Ellipse(
        (
            filtered_xy[i,0],
            filtered_xy[i,1]
        ),
        width,
        height,
        angle=angle,
        fill=False,
        edgecolor='blue',
        alpha=0.25
    )

    ax.add_patch(e)

plt.scatter(
    gps_df["x"].iloc[0],
    gps_df["y"].iloc[0],
    color='green',
    s=100,
    label='Start'
)

plt.scatter(
    gps_df["x"].iloc[-1],
    gps_df["y"].iloc[-1],
    color='magenta',
    s=100,
    label='End'
)

plt.xlabel("X Position [m]")
plt.ylabel("Y Position [m]")

plt.title(
    "GPS / EKF / RTS with 2σ Covariance Ellipses"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

# Convert to arrays
filtered_xy = np.array(ekf.filtered_x)
rts_xy = np.array(smoothed_x)
gps_xy = gps_df[["x", "y", "z"]].values

# Make sure all arrays have the same length
N = min(
    len(filtered_xy),
    len(rts_xy),
    len(gps_xy)
)

filtered_xy = filtered_xy[:N]
rts_xy = rts_xy[:N]
gps_xy = gps_xy[:N]

# Compute position error
ekf_error = np.sqrt(
    (filtered_xy[:, 0] - gps_xy[:, 0])**2 +
    (filtered_xy[:, 1] - gps_xy[:, 1])**2 +
    ((filtered_xy[:, 2] - gps_xy[:, 2])**2)
)

rts_error = np.sqrt(
    (rts_xy[:, 0] - gps_xy[:, 0])**2 +
    (rts_xy[:, 1] - gps_xy[:, 1])**2 +
    ((rts_xy[:, 2] - gps_xy[:, 2])**2)
)

# RMSE
ekf_rmse = np.sqrt(np.mean(ekf_error**2))
rts_rmse = np.sqrt(np.mean(rts_error**2))

print(f"EKF RMSE = {ekf_rmse:.3f} m")
print(f"RTS RMSE = {rts_rmse:.3f} m")

plt.figure(figsize=(12,6))

plt.plot(
    ekf_error,
    'b',
    linewidth=2,
    label=f"EKF Error (RMSE={ekf_rmse:.2f} m)"
)

plt.plot(
    rts_error,
    'r',
    linewidth=2,
    label=f"RTS Error (RMSE={rts_rmse:.2f} m)"
)

plt.xlabel("GPS Measurement Index")
plt.ylabel("Position Error [m]")
plt.title("Position Error w.r.t GPS")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

ekf_sigma = np.array([
    np.sqrt(P[0,0] + P[1,1])
    for P in ekf.filtered_P
])

rts_sigma = np.array([
    np.sqrt(P[0,0] + P[1,1])
    for P in smoothed_P
])

plt.figure(figsize=(12,6))

plt.plot(
    ekf_error,
    color='blue',
    linewidth=2,
    label='EKF Error'
)

plt.plot(
    2*ekf_sigma,
    '--',
    color='blue',
    linewidth=2,
    label='EKF 2σ'
)

plt.plot(
    rts_error,
    color='red',
    linewidth=2,
    label='RTS Error'
)

plt.plot(
    2*rts_sigma,
    '--',
    color='red',
    linewidth=2,
    label='RTS 2σ'
)

plt.xlabel("GPS Measurement Index")
plt.ylabel("Error [m]")

plt.title(
    "Error versus Predicted Uncertainty"
)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.show()