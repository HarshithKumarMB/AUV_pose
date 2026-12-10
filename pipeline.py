import holoocean
import numpy as np
import csv
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import pickle
import torch
import gpytorch
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
from matplotlib.patches import Ellipse
import gpboost as gpb


class EKF:
    def __init__(self):
        print("Initializing UKF...")

        # State:
        # [x, y, z, vx, vy, vz]
        self.dim_x = 6
        self.dim_z = 4

        points = MerweScaledSigmaPoints(
            n=self.dim_x,
            alpha=0.1,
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

        self.ekf.P = np.eye(self.dim_x)

        self.ekf.R = np.diag([
            0.5,   # position x
            0.5,   # position y
            0.5,   # position z
            0.5    # depth
        ])

        self.sigma_a = 0.5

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

        px, py, pz, vx, vy, vz = x

        ax, ay, az = self.current_acc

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
            vz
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

        q_pos = 0.5 * dt**2 * self.sigma_a
        q_vel = dt * self.sigma_a

        self.ekf.Q = np.diag([
            q_pos**2,
            q_pos**2,
            q_pos**2,
            q_vel**2,
            q_vel**2,
            q_vel**2
        ]) * 10

        P_prev = self.ekf.P.copy()

        self.ekf.predict(dt=dt)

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
            F = np.array([[1,0,0,dt,0,0],[0,1,0,0,dt,0],[0,0,1,0,0,dt],[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1]]) 
            #C = self.cross_cov[k]
            G = P_f @ F.T @ np.linalg.inv(P_pred)
            dx = (smoothed_x[k + 1]- self.predicted_x[k+1])
            smoothed_x[k] = (self.filtered_x[k]+ G @ dx)
            smoothed_P[k] = (P_f + G @ (smoothed_P[k + 1] - P_pred)@ G.T)
            smoothed_P[k] = (0.5 * (smoothed_P[k] + smoothed_P[k].T))
        return smoothed_x, smoothed_P

    


with open("vecchia_bathymetry1.pkl", "rb") as f:
    checkpoint = pickle.load(f)

X_scaled = checkpoint["X_scaled"]
y_scaled = checkpoint["y_scaled"]

x_scaler = checkpoint["x_scaler"]
y_mean = checkpoint["y_mean"]
y_std = checkpoint["y_std"]

cov_pars = checkpoint["cov_pars"]
n_neighbors = checkpoint["n_neighbors"]
print("Loading bathymetry GP model...")

gp_model = gpb.GPModel(
    gp_coords=X_scaled,
    cov_function="matern",
    cov_fct_shape=1.5,
    gp_approx="vecchia",
    num_neighbors=n_neighbors
)

gp_model.fit(
    y=y_scaled
)

print("GPBoost model ready")

df = pd.read_csv("/home/harshith/sims/HoloOcean-release/simulated_imu.csv")




def predict_depth(x, y):

    X = np.array([[x, y]])

    X_scaled_pred = x_scaler.transform(X)

    pred = gp_model.predict(
        gp_coords_pred=X_scaled_pred,
        predict_var=True
    )

    depth = (
        pred["mu"][0] * y_std
        + y_mean
    )

    sigma = (
        np.sqrt(pred["var"][0])
        * y_std
    )

    return depth, sigma


###############################################################################
# LOAD CSV FILES
###############################################################################

imu_df = pd.read_csv("simulated_imu.csv")

gps_df = pd.read_csv(
    "gps_ned.csv",
    header=None,
    names=["x", "y", "z"]
)
gps_df = gps_df.astype(float)

print(f"IMU samples : {len(imu_df)}")
print(f"GPS samples : {len(gps_df)}")

###############################################################################
# RUN UKF
###############################################################################

ekf = EKF()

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

    acc = np.array([
        row["ax"],
        row["ay"],
        row["az"]
    ])

    ###########################################################################
    # GPS MEASUREMENT (ONLY EVERY 100 IMU SAMPLES)
    ###########################################################################

    gps_update = False

    position_meas = None

    depth = np.array([0.0])

    if (i % gps_interval == 0) and (gps_idx < len(gps_df)):

        gps_row = gps_df.iloc[gps_idx]
        '''if gps_row["z"] > 0:
            gps_row["z"] = gps_row["z"]'''

        position_meas = np.array([
            gps_row["x"],
            gps_row["y"],
            gps_row["z"]
        ])

        gp_depth, gp_sigma = predict_depth(gps_row["x"], (gps_row["y"]))
        sound = np.array([gp_depth])

        gps_update = True

        gps_idx += 1

    ###########################################################################
    # PREDICT
    ###########################################################################

    x_pred = ekf.predict(
        acc=acc,
        sonar_vel=None,
        depth_m=position_meas[2] if position_meas is not None else 0.0,
        dt=dt,
        sound=np.array([sound])
    )

    ###########################################################################
    # UPDATE ONLY WHEN GPS IS AVAILABLE
    ###########################################################################

    if gps_update:

        ekf.predicted_x.append(ekf.ekf.x.copy())
        ekf.predicted_P.append(ekf.ekf.P.copy())
        ekf.cross_cov.append(ekf.ekf.P.copy())

        x_upd = ekf.update(
            position_meas=position_meas,
            depth=position_meas[2] if position_meas is not None else 0.0,
            sound=None
        )

    else:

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
    for j in range(6):
        result[f"mu_{j}"] = ekf.ekf.x[j]

    # Add covariance matrix
    for r in range(6):
        for c in range(6):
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

for k, x in enumerate(smoothed_x):

    entry = {

        "time": ekf_df.iloc[k]["time"],

        "x": x[0],
        "y": x[1],
        "z": x[2],

        "vx": x[3],
        "vy": x[4],
        "vz": x[5]
    }
    # Store full smoothed mean
    for j in range(6):
        entry[f"mu_{j}"] = smoothed_x[k][j]

    # Store smoothed covariance
    for r in range(6):
        for c in range(6):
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