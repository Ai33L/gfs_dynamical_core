"""OFFLINE build script: bake the dycore's SHT kernels to .npz bundles.

Run on a dev machine that has s2fft installed. The resulting .npz files are the
only transform artifact the browser/numpy backend needs at runtime.

    python -m gfs_dynamical_core.numpy_backend._bake_kernels --L 32 64 --out build/kernels

Produces ``build/kernels/kernels_gl_L{L}.npz`` for each L. Per the browser
plan, ship the L=32 bundle to the browser; L=64 is for desktop validation
(M0 baroclinic wave).
"""

import argparse
import os

# Bake on CPU in 64-bit so kernels are deterministic and full-precision,
# regardless of any GPU/Metal JAX backend present on the build machine. Must be
# set before s2fft (and thus jax) is imported inside save_kernels.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")

from .transforms import save_kernels


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bake SHT kernels to .npz.")
    parser.add_argument(
        "--L",
        type=int,
        nargs="+",
        default=[32, 64],
        help="Band-limits to bake (default: 32 64).",
    )
    parser.add_argument("--sampling", default="gl", help="Sampling scheme (default: gl).")
    parser.add_argument(
        "--out",
        default="build/kernels",
        help="Output directory (default: build/kernels).",
    )
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    for L in args.L:
        path = os.path.join(args.out, f"kernels_{args.sampling}_L{L}.npz")
        save_kernels(path, L, sampling=args.sampling)
        size_mb = os.path.getsize(path) / 1e6
        print(f"baked L={L:>3} {args.sampling}  ->  {path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
