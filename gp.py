import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rerun as rr
import gpboost as gpb

from sklearn.preprocessing import StandardScaler

# =====================================================
# SETTINGS
# =====================================================

SEED = 450

GRID_X = 2000
GRID_Y = 2000

N_NEIGHBORS = 100

np.random.seed(SEED)

# =====================================================
# LOAD DATA
# =====================================================

'''df1 = pd.read_csv("map.csv")
df2 = pd.read_csv("map1.csv")

df = pd.concat([df1, df2], ignore_index=True)

X = df[["x", "y"]].values.astype(np.float64)

y = (-df["sonar_depth"].values).astype(np.float64)'''
df = pd.read_csv("/home/harshith/Downloads/pool.csv")

X = df[["easting (local m)", "northing (local m)"]].values.astype(np.float64)

y = (df["altitude (m)"].values).astype(np.float64)

print(f"Total points: {len(X)}")

# =====================================================
# NORMALIZATION
# =====================================================

x_scaler = StandardScaler()

X_scaled = x_scaler.fit_transform(X)

y_mean = y.mean()
y_std = y.std()

y_scaled = (y - y_mean) / y_std

# =====================================================
# CREATE GPBOOST DATASET
# =====================================================

gp_model = gpb.GPModel(
    gp_coords=X_scaled,
    cov_function="matern",
    cov_fct_shape=1.5,
    gp_approx="vecchia",
    num_neighbors=N_NEIGHBORS
)

print("\nTraining Vecchia GP...\n")

gp_model.fit(
    y=y_scaled
)

print("\nTraining complete.")

# =====================================================
# MODEL DIAGNOSTICS
# =====================================================

print("\nEstimated Parameters\n")

print(
    gp_model.get_cov_pars()
)

# =====================================================
# SAVE MODEL INFO
# =====================================================

model_package = {
    "X_scaled": X_scaled,
    "y_scaled": y_scaled,
    "cov_pars": gp_model.get_cov_pars(),
    "x_scaler": x_scaler,
    "y_mean": y_mean,
    "y_std": y_std,
    "n_neighbors": N_NEIGHBORS,
    #"gp_model": gp_model
}

with open("pool_vecchia_bathymetry1.pkl", "wb") as f:
    pickle.dump(model_package, f)

print("Saved model metadata")


# =====================================================
# CREATE PREDICTION GRID
# =====================================================

xmin = df["easting (local m)"].min()
xmax = df["easting (local m)"].max()

ymin = df["northing (local m)"].min()
ymax = df["northing (local m)"].max()

xgrid = np.linspace(
    xmin,
    xmax,
    GRID_X
)

ygrid = np.linspace(
    ymin,
    ymax,
    GRID_Y
)

xx, yy = np.meshgrid(
    xgrid,
    ygrid
)

grid_points = np.column_stack(
    [
        xx.ravel(),
        yy.ravel()
    ]
)

grid_scaled = x_scaler.transform(
    grid_points
)

# =====================================================
# PREDICT
# =====================================================

print("\nPredicting...\n")

pred = gp_model.predict(
    gp_coords_pred=grid_scaled,
    predict_var=True
)

mean_depth = pred["mu"]
var_depth = pred["var"]

print("Prediction keys:", pred.keys())

print("Predicted mean:")
print("Min:", pred["mu"].min())
print("Max:", pred["mu"].max())

print("Predicted variance:")
print("Min:", pred["var"].min())
print("Max:", pred["var"].max())

# =====================================================
# UNDO SCALING
# =====================================================

mean_depth = (
    mean_depth * y_std
    + y_mean
)

std_depth = (
    np.sqrt(var_depth)
    * y_std
)

# =====================================================
# RESHAPE
# =====================================================

Z = mean_depth.reshape(
    GRID_Y,
    GRID_X
)

STD = std_depth.reshape(
    GRID_Y,
    GRID_X
)

# =====================================================
# BATHYMETRY MAP
# =====================================================

plt.figure(figsize=(10, 8))

plt.imshow(
    Z,
    extent=[
        xx.min(),
        xx.max(),
        yy.min(),
        yy.max()
    ],
    origin="lower",
    cmap="viridis",
    aspect="auto"
)

plt.colorbar(label="Depth(in meters)")

plt.xlabel("X(in meters)")
plt.ylabel("Y(in meters)")
plt.title("")

plt.tight_layout()

plt.savefig(
    "pool_vecchia_map1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# UNCERTAINTY MAP
# =====================================================

plt.figure(figsize=(10, 8))

plt.imshow(
    STD,
    extent=[
        xx.min(),
        xx.max(),
        yy.min(),
        yy.max()
    ],
    origin="lower",
    cmap="plasma",
    aspect="auto"
)

plt.colorbar(
    label="Posterior Std"
)

plt.xlabel("X(in meters)")
plt.ylabel("Y(in meters)")

plt.title(
    "Vecchia GP Uncertainty"
)

plt.tight_layout()

plt.savefig(
    "pool_vecchia_uncertainty_map1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# =====================================================
# RERUN VISUALIZATION
# =====================================================

rr.init(
    "pool_vecchia_bathymetry1",
    spawn=True
)

bath_points = np.column_stack(
    [
        xx.ravel(),
        yy.ravel(),
        Z.ravel()
    ]
)

z_norm = (
    Z.ravel()
    - Z.min()
) / (
    Z.max()
    - Z.min()
    + 1e-12
)

bath_colors = (
    plt.cm.viridis(
        z_norm
    )[:, :3] * 255
).astype(np.uint8)

rr.log(
    "bathymetry/mean",
    rr.Points3D(
        positions=bath_points,
        colors=bath_colors,
        radii=0.03
    )
)

uncertainty_points = np.column_stack(
    [
        xx.ravel(),
        yy.ravel(),
        STD.ravel()
    ]
)

std_norm = (
    STD.ravel()
    - STD.min()
) / (
    STD.max()
    - STD.min()
    + 1e-12
)

std_colors = (
    plt.cm.plasma(
        std_norm
    )[:, :3] * 255
).astype(np.uint8)

rr.log(
    "bathymetry/uncertainty",
    rr.Points3D(
        positions=uncertainty_points,
        colors=std_colors,
        radii=0.03
    )
)

# heatmaps

z_img = (
    plt.cm.viridis(
        z_norm.reshape(Z.shape)
    )[:, :, :3] * 255
).astype(np.uint8)

std_img = (
    plt.cm.plasma(
        std_norm.reshape(STD.shape)
    )[:, :, :3] * 255
).astype(np.uint8)

rr.log(
    "heatmaps/bathymetry",
    rr.Image(z_img)
)

rr.log(
    "heatmaps/uncertainty",
    rr.Image(std_img)
)

print("\nRerun visualization loaded.")

rr.script_teardown()