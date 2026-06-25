"""Render the M0 baroclinic-wave surface-pressure-anomaly maps.

Loads the snapshots saved by examples/baroclinic_wave_numpy.py and draws the
NH wave train at the saved days (the day-7-9 panels are the standard
Jablonowski-Williamson / DCMIP-4.1 comparison). Writes a PNG.

    python -m examples.plot_baroclinic_numpy
"""

import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gfs_dynamical_core.numpy_backend.transforms import get_gaussian_latitudes


def main(npz="build/baroclinic_numpy_snapshots.npz", out="build/baroclinic_numpy.png"):
    data = np.load(npz)
    days = sorted(float(k.split("_")[1]) for k in data.files)
    # Prefer the late-time panels (the developed wave); show up to 6.
    show = days[-6:] if len(days) > 6 else days

    sample = data[f"day_{show[0]}"]
    n_lat, n_lon = sample.shape
    L = n_lat
    lat = np.degrees(get_gaussian_latitudes(L))
    lon = np.linspace(0.0, 360.0, n_lon, endpoint=False)

    ncol = min(3, len(show))
    nrow = int(np.ceil(len(show) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow),
                             squeeze=False)
    levels = np.linspace(-40, 40, 21)
    for i, day in enumerate(show):
        ax = axes[i // ncol][i % ncol]
        field = data[f"day_{day}"]
        c = ax.contourf(lon, lat, field, levels=levels, cmap="RdBu_r",
                        extend="both")
        ax.set_title(f"day {day:g}")
        ax.set_ylim(0, 90)  # NH, where the JW wave train lives
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        fig.colorbar(c, ax=ax, label="ps anomaly (hPa)")
    for j in range(len(show), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("Baroclinic wave (pure-numpy GFS dycore, L=%d) — surface pressure anomaly"
                 % L)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}  (days shown: {show})")


if __name__ == "__main__":
    main()
