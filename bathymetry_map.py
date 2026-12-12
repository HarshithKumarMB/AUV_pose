"""Vecchia GP bathymetry map restored from a checkpoint.

The checkpoint (CHECKPOINT, written by fit_field_gp.py) holds the training
data, the scalers and the fitted covariance parameters. The model is rebuilt
with those parameters fixed; it is not refitted.

Frames and units:
- Inputs are (easting, northing) in local metres, in that column order.
- The output is altitude in metres, positive up (seabed below surface < 0).

`depth_ned(n, e)` converts to the NED convention (north/east input, depth
positive down) used by the navigation code.
"""

import pickle
from pathlib import Path

import gpboost as gpb
import numpy as np

CHECKPOINT = Path(__file__).parent / "vecchia_field.pkl"
# Matern 3/2; the checkpoint does not store the kernel, so writers import these.
COV_FUNCTION = "matern"
COV_FCT_SHAPE = 1.5


class BathymetryMap:
    def __init__(self, path=CHECKPOINT):
        with open(path, "rb") as f:
            ckpt = pickle.load(f)

        self.x_scaler = ckpt["x_scaler"]
        self.y_mean = float(ckpt["y_mean"])
        self.y_std = float(ckpt["y_std"])
        self.n_neighbors = int(ckpt["n_neighbors"])
        self._y_scaled = np.asarray(ckpt["y_scaled"], dtype=np.float64)
        # Order: error variance, GP variance, GP range (scaled units).
        self.cov_pars = np.asarray(ckpt["cov_pars"], dtype=np.float64).ravel()

        X_scaled = np.asarray(ckpt["X_scaled"], dtype=np.float64)
        X = self.x_scaler.inverse_transform(X_scaled)
        self.bounds_en = (X.min(axis=0), X.max(axis=0))

        self.model = gpb.GPModel(
            gp_coords=X_scaled,
            cov_function=COV_FUNCTION,
            cov_fct_shape=COV_FCT_SHAPE,
            gp_approx="vecchia",
            num_neighbors=self.n_neighbors,
        )

    @property
    def noise_std(self):
        """Fitted observation noise std of the training soundings [m]."""
        return np.sqrt(self.cov_pars[0]) * self.y_std

    @property
    def range_m(self):
        """GP range parameter in metres per input axis (easting, northing)."""
        return self.cov_pars[2] * self.x_scaler.scale_

    def in_bounds(self, e, n):
        lo, hi = self.bounds_en
        e, n = np.asarray(e), np.asarray(n)
        return (e >= lo[0]) & (e <= hi[0]) & (n >= lo[1]) & (n <= hi[1])

    def altitude(self, e, n, return_std=True):
        """Seabed altitude (positive up) at easting e, northing n [m].

        Returns mean and std of the latent seabed (no observation noise).
        """
        E = np.column_stack([np.ravel(e), np.ravel(n)]).astype(np.float64)
        pred = self.model.predict(
            y=self._y_scaled,
            gp_coords_pred=self.x_scaler.transform(E),
            cov_pars=self.cov_pars,
            predict_var=return_std,
            predict_response=False,
        )
        mu = np.asarray(pred["mu"]) * self.y_std + self.y_mean
        if not return_std:
            return mu
        std = np.sqrt(np.asarray(pred["var"])) * self.y_std
        return mu, std

    def depth_ned(self, n, e, return_std=True):
        """Seabed depth (positive down) at north n, east e [m]."""
        out = self.altitude(e, n, return_std=return_std)
        if not return_std:
            return -out
        mu, std = out
        return -mu, std


if __name__ == "__main__":
    import time

    t0 = time.time()
    bmap = BathymetryMap()
    print(f"loaded in {time.time() - t0:.1f} s")
    print("cov_pars (err var, GP var, range):", bmap.cov_pars)
    print("range [m] (E, N):", bmap.range_m)
    print("noise std [m]:", bmap.noise_std)
    print("bounds E/N min:", bmap.bounds_en[0], "max:", bmap.bounds_en[1])

    e = np.linspace(bmap.bounds_en[0][0], bmap.bounds_en[1][0], 5)
    n = np.zeros_like(e)
    t0 = time.time()
    d, s = bmap.depth_ned(n, e)
    print(f"predict 5 pts in {time.time() - t0:.2f} s")
    for ei, di, si in zip(e, d, s):
        print(f"  E={ei:6.2f} N=0.00 depth={di:6.2f} +/- {si:.2f} m")
