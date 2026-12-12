"""Vecchia GP bathymetry map from the field soundings (sonar_read3).

Same model as gp.py (Matern 3/2, Vecchia, standardized inputs, altitude
positive up) and the same checkpoint layout, so BathymetryMap can load it.

Soundings are first averaged into THIN_CELL cells (median), which keeps the
fit tractable and evens out the much denser near-track coverage.

Error estimate: random HOLD_BLOCK blocks are left out, the GP is fitted on
the rest and scored on the held-out cells. The saved map is then fitted on
all cells.

Reads field_soundings.csv (sonar_bathymetry.py). Writes vecchia_field.pkl and
imgs/field_gp.png.
"""

import pickle

import gpboost as gpb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from build_dr_gt import INK, SURFACE, save, style
from data import load_gps

THIN_CELL = 0.2       # [m]
HOLD_BLOCK = 2.0      # [m]
HOLD_FRAC = 0.15
N_NEIGHBORS = 30
GRID_CELL = 0.25      # prediction grid [m]
STD_MASK = 0.3        # hide prediction where posterior std exceeds this [m]
RNG = np.random.default_rng(0)


def thin(path):
    """Median sounding per THIN_CELL cell: columns x (east), y (north), alt (up)."""
    s = pd.read_csv(path)
    g = s.groupby([np.floor(s.x / THIN_CELL), np.floor(s.y / THIN_CELL)])
    out = g.agg(x=("x", "median"), y=("y", "median"), d=("sonar_depth", "median"))
    out = out.reset_index(drop=True)
    out["alt"] = -out.pop("d")
    return out


def fit(df):
    X = df[["x", "y"]].values.astype(np.float64)
    y = df.alt.values.astype(np.float64)
    xs = StandardScaler().fit(X)
    y_mean, y_std = y.mean(), y.std()
    model = gpb.GPModel(gp_coords=xs.transform(X), cov_function="matern",
                        cov_fct_shape=1.5, gp_approx="vecchia",
                        num_neighbors=N_NEIGHBORS)
    model.fit(y=(y - y_mean) / y_std)
    return {"model": model, "x_scaler": xs, "y_mean": y_mean, "y_std": y_std,
            "X_scaled": xs.transform(X), "y_scaled": (y - y_mean) / y_std}


def predict(f, xy, var=False):
    p = f["model"].predict(gp_coords_pred=f["x_scaler"].transform(xy),
                           predict_var=var, predict_response=False)
    mu = np.asarray(p["mu"]) * f["y_std"] + f["y_mean"]
    if not var:
        return mu
    return mu, np.sqrt(np.asarray(p["var"])) * f["y_std"]


def main():
    cells = thin("field_soundings.csv")
    blocks = pd.Series(list(zip(np.floor(cells.x / HOLD_BLOCK).astype(int),
                                np.floor(cells.y / HOLD_BLOCK).astype(int))))
    uniq = blocks.unique()
    held = set(map(tuple, uniq[RNG.random(len(uniq)) < HOLD_FRAC]))
    test = blocks.isin(held).values
    err = predict(fit(cells[~test]), cells.loc[test, ["x", "y"]].values) - cells.alt.values[test]
    rmse = np.sqrt(np.mean(err ** 2))
    print(f"{len(cells):,} cells of {THIN_CELL} m; holdout {test.sum():,} cells in "
          f"{len(held)} of {len(uniq)} blocks: RMSE {rmse:.3f} m, "
          f"median |err| {np.median(np.abs(err)):.3f} m")

    full = fit(cells)
    ckpt = {k: full[k] for k in ("X_scaled", "y_scaled", "x_scaler", "y_mean", "y_std")}
    ckpt.update(cov_pars=full["model"].get_cov_pars(), n_neighbors=N_NEIGHBORS)
    with open("vecchia_field.pkl", "wb") as fh:
        pickle.dump(ckpt, fh)
    print("Saved vecchia_field.pkl")

    e = np.arange(cells.x.min(), cells.x.max(), GRID_CELL)
    n = np.arange(cells.y.min(), cells.y.max(), GRID_CELL)
    E, N = np.meshgrid(e, n)
    mu, sd = predict(full, np.c_[E.ravel(), N.ravel()], var=True)
    depth = np.where(sd < STD_MASK, -mu, np.nan).reshape(E.shape)
    sd = sd.reshape(E.shape)

    gps = load_gps()
    ext = [e[0], e[-1], n[0], n[-1]]
    fig, axs = plt.subplots(1, 3, figsize=(19, 6), facecolor=SURFACE,
                            gridspec_kw={"width_ratios": [1, 1, 0.7]})
    im = axs[0].imshow(depth, origin="lower", extent=ext, cmap="viridis_r")
    fig.colorbar(im, ax=axs[0], label="depth below surface [m]", shrink=0.85).ax.invert_yaxis()
    axs[0].set_title(f"GP mean depth (std < {STD_MASK} m)", loc="left", fontsize=10)
    im = axs[1].imshow(sd, origin="lower", extent=ext, cmap="magma",
                       vmax=np.percentile(sd, 95))
    fig.colorbar(im, ax=axs[1], label="posterior std [m]", shrink=0.85)
    axs[1].set_title("GP posterior std", loc="left", fontsize=10)
    for ax in axs[:2]:
        ax.plot(gps.east, gps.north, color=INK, lw=1.0, label="GPS track")
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        ax.set_aspect("equal")
        style(ax)
    axs[0].legend(fontsize=8, loc="lower right")

    lim = np.percentile(np.abs(err), 99)
    axs[2].hist(err, bins=np.linspace(-lim, lim, 60), color="#2a78d6")
    axs[2].set_xlabel("prediction - sounding, held-out cells [m]")
    axs[2].set_title(f"Holdout: RMSE {rmse:.3f} m", loc="left", fontsize=10)
    style(axs[2])
    save(fig, "field_gp.png")


if __name__ == "__main__":
    main()
