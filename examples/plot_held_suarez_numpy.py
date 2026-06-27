"""Plot the Held-Suarez time-mean zonal-mean zonal wind (the jet diagnostic).

Loads build/held_suarez_numpy.npz (saved by examples/held_suarez_numpy.py) and
draws u(lat, sigma). The Held-Suarez climate signature is two midlatitude
westerly jets (~30 m/s) with surface easterlies in the tropics.

    python -m examples.plot_held_suarez_numpy
"""

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(npz="build/held_suarez_numpy.npz", out="build/held_suarez_numpy.png"):
    data = np.load(npz)
    umean = data["umean"]  # (n_lev, n_lat), bottom-to-top
    lat = data["lat"]  # degrees, N->S
    bk = data["bk"]  # interface sigma (bottom-to-top)
    sigma_mid = 0.5 * (bk[:-1] + bk[1:])  # (n_lev,)

    fig, ax = plt.subplots(figsize=(7, 5))
    vmax = max(10.0, float(np.abs(umean).max()))
    levels = np.linspace(-vmax, vmax, 21)
    c = ax.contourf(lat, sigma_mid, umean, levels=levels, cmap="RdBu_r",
                    extend="both")
    cs = ax.contour(lat, sigma_mid, umean, levels=[0], colors="k", linewidths=0.6)
    ax.clabel(cs, fmt="%d")
    ax.invert_yaxis()  # surface (sigma=1) at the bottom
    ax.set_xlabel("latitude")
    ax.set_ylabel("sigma")
    ax.set_title("Held-Suarez (pure-numpy GFS dycore, L=%d)\n"
                 "time-mean zonal-mean zonal wind (m/s)" % len(lat))
    fig.colorbar(c, ax=ax, label="u (m/s)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"wrote {out}  (peak u {umean.max():.1f} m/s)")


if __name__ == "__main__":
    main()
