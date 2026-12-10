import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gpboost as gpb
import rerun as rr

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from scipy.spatial import cKDTree

import pickle
import os

# =====================================================
# SETTINGS
# =====================================================

SEED = 450

GRID_X = 500
GRID_Y = 500

PINGS_PER_TILE = 100
OVERLAP_PINGS = 20

N_NEIGHBORS = 100

PATCH_SIZE = 5.0

OUTPUT_DIR = "gp_results"

MODEL_DIR = os.path.join(
    OUTPUT_DIR,
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

np.random.seed(SEED)

# =====================================================
# LOAD DATA
# =====================================================

DATA_FILE = "/home/harshith/Downloads/field_test.csv"

df = pd.read_csv(DATA_FILE)

X = df[
    [
        "easting (local m)",
        "northing (local m)"
    ]
].values.astype(np.float64)

y = df[
    "altitude (m)"
].values.astype(np.float64)

print(f"\nTotal points: {len(df)}")
print(
    f"Ping range: "
    f"{df['ping number'].min()} "
    f"to "
    f"{df['ping number'].max()}"
)

# =====================================================
# GLOBAL NORMALIZATION
# =====================================================

x_scaler = StandardScaler()

x_scaler.fit(X)

y_mean = y.mean()
y_std = y.std()

# =====================================================
# CREATE GLOBAL GRID
# =====================================================

xmin = X[:, 0].min()
xmax = X[:, 0].max()

ymin = X[:, 1].min()
ymax = X[:, 1].max()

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
    (
        xx.ravel(),
        yy.ravel()
    )
)

grid_scaled = x_scaler.transform(
    grid_points
)

n_grid = len(grid_points)

print(
    f"Prediction grid contains "
    f"{n_grid:,} points"
)

# =====================================================
# CREATE OVERLAPPING TILES
# =====================================================

ping_min = int(
    df["ping number"].min()
)

ping_max = int(
    df["ping number"].max()
)

tile_ranges = []

start_ping = ping_min

while start_ping <= ping_max:

    end_ping = (
        start_ping
        + PINGS_PER_TILE
        - 1
    )

    tile_ranges.append(
        (
            start_ping,
            end_ping
        )
    )

    start_ping += (
        PINGS_PER_TILE
        - OVERLAP_PINGS
    )

print(
    f"Generated "
    f"{len(tile_ranges)} "
    f"tiles"
)

# =====================================================
# GLOBAL FUSION STORAGE
# =====================================================

global_weighted_mean = np.zeros(
    n_grid,
    dtype=np.float64
)

global_precision = np.zeros(
    n_grid,
    dtype=np.float64
)

# =====================================================
# PROCESS EACH TILE
# =====================================================
tile_metrics = []
for tile_id, (
    start_ping,
    end_ping
) in enumerate(tile_ranges):

    print(
        f"\n------------------------------------------------"
    )

    print(
        f"Tile {tile_id}"
    )

    print(
        f"Pings: "
        f"{start_ping}"
        f" -> "
        f"{end_ping}"
    )

    tile_df = df[
        (
            df["ping number"]
            >= start_ping
        )
        &
        (
            df["ping number"]
            <= end_ping
        )
    ].copy()

    if len(tile_df) < 5:

        print(
            "Skipped "
            "(too few samples)"
        )

        continue

    X_tile = tile_df[
        [
            "easting (local m)",
            "northing (local m)"
        ]
    ].values.astype(np.float64)

    y_tile = tile_df[
        "altitude (m)"
    ].values.astype(np.float64)

    X_tile_scaled = (
        x_scaler.transform(
            X_tile
        )
    )

    y_tile_scaled = (
        y_tile
        - y_mean
    ) / y_std

    # ======================================
    # GP
    # ======================================

    X_train, X_test, y_train, y_test = train_test_split(
        X_tile_scaled,
        y_tile_scaled,
        test_size=0.2,
        random_state=SEED)
        
    gp_model = gpb.GPModel(
        gp_coords=X_train,
        cov_function="matern",
        cov_fct_shape=1.5,
        gp_approx="vecchia",
        num_neighbors=N_NEIGHBORS)
        
    gp_model.fit(
        y=y_train
        )
    
    test_pred = gp_model.predict(
        gp_coords_pred=X_test,
        predict_var=True
        )
    y_pred_scaled = test_pred["mu"]
    rmse_tile = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred_scaled
            )
            )
    
    mae_tile = mean_absolute_error(
        y_test,
        y_pred_scaled
        )
        
    r2_tile = r2_score(
        y_test,
        y_pred_scaled
        )
        
    rmse_tile_m = rmse_tile * y_std
    mae_tile_m = mae_tile * y_std
    print(
        f"RMSE={rmse_tile_m:.3f} m | "
        f"MAE={mae_tile_m:.3f} m | "
        f"R2={r2_tile:.3f}"
        )
        
    tile_metrics.append({
        "tile_id": tile_id,
        "start_ping": start_ping,
        "end_ping": end_ping,
        "n_points": len(tile_df),
        "rmse_m": rmse_tile_m,
        "mae_m": mae_tile_m,
        "r2": r2_tile})
        
    tile_archive = {
        "tile_id": tile_id,
        "start_ping": start_ping,
        "end_ping": end_ping,
        #"gp_model": gp_model,
        "x_scaler": x_scaler,
        "y_mean": y_mean,
        "y_std": y_std,
        #"x_pred": grid_points[grid_mask,0],
        #"y_pred": grid_points[grid_mask,1],
        #"mean": mu,
        #"var": var,
        #"rmse": rmse_tile_m,
        #"mae": mae_tile_m,
        #"r2": r2_tile,
        "tile_bounds": {
            "xmin": X_tile[:, 0].min(),
            "xmax": X_tile[:, 0].max(),
            "ymin": X_tile[:, 1].min(),
            "ymax": X_tile[:, 1].max(),}}
            
    with open(
        os.path.join(
            MODEL_DIR,
            f"tile_{tile_id}.pkl"
            ),"wb"
            ) as f:
            pickle.dump(tile_archive,f,protocol=pickle.HIGHEST_PROTOCOL)
    # ======================================
    # TILE BOUNDING BOX
    # ======================================

    xmin_tile = X_tile[:, 0].min()
    xmax_tile = X_tile[:, 0].max()

    ymin_tile = X_tile[:, 1].min()
    ymax_tile = X_tile[:, 1].max()

    grid_mask = (
        (grid_points[:, 0] >= xmin_tile)
        &
        (grid_points[:, 0] <= xmax_tile)
        &
        (grid_points[:, 1] >= ymin_tile)
        &
        (grid_points[:, 1] <= ymax_tile)
    )

    n_pred = np.sum(
        grid_mask
    )

    print(
        f"Grid points: "
        f"{n_pred}"
    )

    if n_pred == 0:
        continue

    # ======================================
    # PREDICT
    # ======================================

    gp_model_full = gpb.GPModel(
        gp_coords=X_tile_scaled,
        cov_function="matern",
        cov_fct_shape=1.5,
        gp_approx="vecchia",
        num_neighbors=N_NEIGHBORS
        )
        
    gp_model_full.fit(y=y_tile_scaled)

    pred = gp_model.predict(
        gp_coords_pred=
        grid_scaled[grid_mask],
        predict_var=True
    )

    mu = pred["mu"]

    var = pred["var"]

    var = np.maximum(
        var,
        1e-10
    )

    # ======================================
    # RETURN TO ORIGINAL UNITS
    # ======================================

    mu = (
        mu * y_std
        + y_mean
    )

    var = (
        var
        * y_std
        * y_std
    )

    precision = (
        1.0 / var
    )

    # ======================================
    # POE FUSION
    # ======================================

    global_weighted_mean[
        grid_mask
    ] += (
        precision
        * mu
    )

    global_precision[
        grid_mask
    ] += precision

# =====================================================
# FINAL MERGE
# =====================================================
tile_metrics_df = pd.DataFrame(
    tile_metrics
)

tile_metrics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tile_validation.csv"
    ),
    index=False
)

print(
    "\nFinal fusion..."
)

global_mean = np.full(
    n_grid,
    np.nan
)

global_var = np.full(
    n_grid,
    np.nan
)

valid = (
    global_precision >
    0
)

global_mean[valid] = (
    global_weighted_mean[valid]
    /
    global_precision[valid]
)

global_var[valid] = (
    1.0
    /
    global_precision[valid]
)

global_std = np.sqrt(
    global_var
)

global_archive = {

    "xgrid": xgrid,
    "ygrid": ygrid,

    "global_mean": global_mean,
    "global_var": global_var,
    "global_std": global_std,

    "xmin": xmin,
    "xmax": xmax,
    "ymin": ymin,
    "ymax": ymax,

    "x_scaler": x_scaler,
    "y_mean": y_mean,
    "y_std": y_std

}

with open(
    os.path.join(
        OUTPUT_DIR,
        "global_map.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        global_archive,
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )


tree = cKDTree(
    grid_points[valid]
)

_, idx = tree.query(
    X,
    k=1
)

pred_depths = (
    global_mean[valid][idx]
)

global_rmse = np.sqrt(
    mean_squared_error(
        y,
        pred_depths
    )
)

global_mae = mean_absolute_error(
    y,
    pred_depths
)

global_r2 = r2_score(
    y,
    pred_depths
)

print("\nGLOBAL VALIDATION")

print(
    f"RMSE = {global_rmse:.3f} m"
)

print(
    f"MAE = {global_mae:.3f} m"
)

print(
    f"R2 = {global_r2:.3f}"
)

pd.DataFrame([{
    "rmse_m": global_rmse,
    "mae_m": global_mae,
    "r2": global_r2,
    "n_points": len(X)
}]).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "global_validation.csv"
    ),
    index=False
)

patch_x = (
    (X[:,0] - xmin)
    / PATCH_SIZE
).astype(int)

patch_y = (
    (X[:,1] - ymin)
    / PATCH_SIZE
).astype(int)

patch_df = pd.DataFrame({

    "patch_x": patch_x,
    "patch_y": patch_y,

    "gt_depth": y,

    "pred_depth": pred_depths

})

patch_stats = (
    patch_df
    .groupby(
        ["patch_x","patch_y"]
    )
    .agg({
        "gt_depth":"mean",
        "pred_depth":"mean"
    })
    .reset_index()
)

patch_stats["error"] = (
    patch_stats["pred_depth"]
    -
    patch_stats["gt_depth"]
)

patch_stats["abs_error"] = np.abs(
    patch_stats["error"]
)

patch_stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "patch_validation.csv"
    ),
    index=False
)

plt.figure(figsize=(8,8))

plt.scatter(
    y,
    pred_depths,
    s=3,
    alpha=0.5
)

plt.xlabel("Ground Truth Depth")
plt.ylabel("Predicted Depth")

plt.title(
    "GP Prediction vs Ground Truth"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "prediction_vs_groundtruth.png"
    ),
    dpi=300
)

plt.close()

# =====================================================
# RESHAPE
# =====================================================

Z = global_mean.reshape(
    GRID_Y,
    GRID_X
)

STD = global_std.reshape(
    GRID_Y,
    GRID_X
)

# =====================================================
# BATHYMETRY MAP
# =====================================================

plt.figure(
    figsize=(12, 8)
)

plt.imshow(
    Z,
    extent=[
        xmin,
        xmax,
        ymin,
        ymax
    ],
    origin="lower",
    cmap="viridis",
    aspect="auto"
)

plt.colorbar(
    label="Depth (m)"
)

plt.xlabel("Easting")
plt.ylabel("Northing")

plt.title(
    "Merged Vecchia GP Bathymetry"
)

plt.tight_layout()

plt.savefig(
    "global_bathymetry.png",
    dpi=300
)

plt.show()

# =====================================================
# UNCERTAINTY MAP
# =====================================================

plt.figure(
    figsize=(12, 8)
)

plt.imshow(
    STD,
    extent=[
        xmin,
        xmax,
        ymin,
        ymax
    ],
    origin="lower",
    cmap="plasma",
    aspect="auto"
)

plt.colorbar(
    label="Std Dev (m)"
)

plt.xlabel("Easting")
plt.ylabel("Northing")

plt.title(
    "Merged GP Uncertainty"
)

plt.tight_layout()

plt.savefig(
    "global_uncertainty.png",
    dpi=300
)

plt.show()

# =====================================================
# RERUN
# =====================================================

rr.init(
    "vecchia_submap_global",
    spawn=True
)

bath_points = np.column_stack(
    (
        xx.ravel(),
        yy.ravel(),
        Z.ravel()
    )
)

valid_points = (
    ~np.isnan(
        bath_points[:, 2]
    )
)

bath_points = bath_points[
    valid_points
]

zvals = bath_points[:, 2]

z_norm = (
    zvals
    - zvals.min()
) / (
    zvals.max()
    - zvals.min()
    + 1e-12
)

bath_colors = (
    plt.cm.viridis(
        z_norm
    )[:, :3] * 255
).astype(np.uint8)

rr.log(
    "bathymetry/global",
    rr.Points3D(
        positions=bath_points,
        colors=bath_colors,
        radii=0.05
    )
)

std_points = np.column_stack(
    (
        xx.ravel(),
        yy.ravel(),
        STD.ravel()
    )
)

valid_std = (
    ~np.isnan(
        std_points[:, 2]
    )
)

std_points = std_points[
    valid_std
]

svals = std_points[:, 2]

s_norm = (
    svals
    - svals.min()
) / (
    svals.max()
    - svals.min()
    + 1e-12
)

std_colors = (
    plt.cm.plasma(
        s_norm
    )[:, :3] * 255
).astype(np.uint8)

rr.log(
    "bathymetry/uncertainty",
    rr.Points3D(
        positions=std_points,
        colors=std_colors,
        radii=0.05
    )
)

print(
    "\nFinished.\n"
)

rr.script_teardown()