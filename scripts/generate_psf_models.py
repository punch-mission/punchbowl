"""
Generate PSF calibration files with regularizepsf.

Both the static PSF models and the dynamic PSF target are built against the same fixed
symmetric Gaussian target, so the static correction and the per-image dynamic correction
regularize toward the same PSF.

Patch layout: punchbowl applies every transform with ``normalization_coefficient=(8/9)**2``.
That is only exact when patches overlap three ways (``sample_rate=3``) and the patch size is a
multiple of 3, so the overlapping sin^4 apodization windows sum to the constant (9/8)**2.
Any other layout leaves a grid-locked gain ripple that shifts star centroids, so both
subcommands always use ``sample_rate=3`` and reject patch sizes that are not multiples of 3.

Subcommands
-----------
static
    Build a static PSF model (an ``ArrayPSFTransform``) from a set of images for one
    spacecraft/polarization and save it as ``PUNCH_L1_R{M,Z,P,C}{obs}_<date>_v<version>.fits``.
    The input images should be processed to the step just before PSF correction
    (i.e. run level 1 with no PSF model) and have their data in HDU 1.

target
    Save the fixed Gaussian target as an ``ArrayPSF`` for the dynamic PSF correction,
    as ``PUNCH_L1_DFM_<date>_v<version>.fits``.

Examples
--------
    python scripts/generate_psf_models.py static --obs 1 --pol M --out-dir models/ data/obs1/*.fits
    python scripts/generate_psf_models.py target --date 2025-01-01 --out-dir models/

"""
import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from regularizepsf import ArrayPSF, ArrayPSFBuilder, ArrayPSFTransform, simple_functional_psf
from regularizepsf.util import IndexedCube, calculate_covering

from punchbowl.level1.psf import generate_projected_psf

# Maps the polarization character of a level 0 type code to its PSF model type code,
# mirroring PSF_MODEL_CORRESPONDING_TYPES in punchbowl/auto/flows/level1.py
PSF_MODEL_TYPES = {"M": "RM", "Z": "RZ", "P": "RP", "R": "RC"}
DYNAMIC_PSF_TARGET_TYPE = "DF"
DYNAMIC_PSF_TARGET_OBSERVATORY = "M"

FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))

# Three-way patch overlap, matching punchbowl's normalization_coefficient=(8/9)**2 (see module docstring)
SAMPLE_RATE = 3


def check_patch_size(size: int) -> None:
    """Exit with an explanation if a patch size breaks the evenly spaced three-way overlap."""
    if size % SAMPLE_RATE != 0:
        sys.exit(f"--psf-size must be a multiple of {SAMPLE_RATE} so the overlapping patches are evenly spaced "
                 f"and (8/9)**2 normalization is exact; got {size}.")


def make_gaussian_target(coordinates: list[tuple[int, int]] | np.ndarray, size: int, fwhm: float,
                         center: float) -> ArrayPSF:
    """
    Build the fixed, spatially uniform, symmetric Gaussian target PSF centered at ``center`` (row and column).

    The target must be centered exactly where the source PSF it is paired with is centered, or the transform
    shifts every star by the difference:

    - static models: ``ArrayPSFBuilder`` (regularizepsf 1.2.1) centers stars at ``(size - 1) / 2``, which is
      between pixels for even sizes; see ``static_center``.
    - dynamic target: ``correct_psf_per_image`` recenters its averaged star on pixel ``size // 2``;
      see ``dynamic_center``.

    For odd sizes the two conventions agree.
    """
    sigma = fwhm * FWHM_TO_SIGMA

    @simple_functional_psf
    def target(row, col, x0=center, y0=center, sigma_x=sigma, sigma_y=sigma) -> np.ndarray:  # noqa: ANN001
        return np.exp(-(np.square(row - x0) / (2 * np.square(sigma_x))
                        + np.square(col - y0) / (2 * np.square(sigma_y))))

    return target.as_array_psf(coordinates, size)


def static_center(size: int) -> float:
    return (size - 1) / 2


def dynamic_center(size: int) -> float:
    return float(size // 2)


def output_path(out_dir: Path, type_code: str, obs_code: str, date: datetime, version: str) -> Path:
    return out_dir / f"PUNCH_L1_{type_code}{obs_code}_{date:%Y%m%d%H%M%S}_v{version}.fits"


def earliest_date_obs(paths: list[Path], hdu: int) -> datetime:
    return min(datetime.fromisoformat(fits.getheader(p, hdu)["DATE-OBS"]) for p in paths)


def run_static(args: argparse.Namespace) -> Path:
    paths = sorted(Path(p) for p in args.images)
    if not paths:
        sys.exit("No input images given.")

    check_patch_size(args.psf_size)

    date = args.date or earliest_date_obs(paths, args.hdu)
    out = output_path(args.out_dir, PSF_MODEL_TYPES[args.pol], args.obs, date, args.version)
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists; pass --overwrite to replace it.")

    print(f"Building static PSF model from {len(paths)} images "
          f"(psf_size={args.psf_size}, sample_rate={SAMPLE_RATE})...")
    builder = ArrayPSFBuilder(args.psf_size)
    source, counts = builder.build(
        paths,
        hdu_choice=args.hdu,
        num_workers=args.workers,
        star_threshold=args.star_threshold,
        average_method=args.average_method,
        saturation_threshold=args.saturation_threshold,
        star_minimum=args.star_minimum,
        star_maximum=args.star_maximum,
        sample_rate=SAMPLE_RATE,
    )
    star_counts = np.array(list(counts.values()))
    print(f"Stars per patch: min={star_counts.min()}, median={np.median(star_counts):.0f}, "
          f"max={star_counts.max()} over {len(star_counts)} patches")

    # Sample the target on exactly the same grid and patch size as the measured model
    size = source.sample_shape[0]
    target = make_gaussian_target(source.coordinates, size, args.fwhm, static_center(size))

    # Patches with no usable stars (often the ones hanging off the image edge) come out NaN, which would
    # turn the whole corrected image NaN. Use the target there so the correction is close to a no-op.
    values = source.values.copy()
    empty = ~np.all(np.isfinite(values), axis=(1, 2)) | (np.nansum(values, axis=(1, 2)) == 0)
    if np.any(empty):
        print(f"WARNING: {np.sum(empty)} of {len(empty)} patches have no usable stars; "
              "filling them with the target PSF.")
        values[empty] = target.values[empty]
        source = ArrayPSF(IndexedCube(source.coordinates, values))
    transform = ArrayPSFTransform.construct(source, target, args.alpha, args.epsilon)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    transform.save(out, overwrite=args.overwrite)
    print(f"Wrote {out}")

    if args.save_source:
        source_out = out.with_name(out.stem + "_source.fits")
        source_out.unlink(missing_ok=True)
        source.save(source_out)
        print(f"Wrote measured source PSF to {source_out}")
    return out


def run_target(args: argparse.Namespace) -> Path:
    with fits.open(args.source_wcs_path) as hdul:
        source_wcs = WCS(hdul[1].header, key="A")
        image_shape = hdul[1].data.shape

    check_patch_size(args.psf_size)
    out = output_path(args.out_dir, DYNAMIC_PSF_TARGET_TYPE, DYNAMIC_PSF_TARGET_OBSERVATORY,
                      args.date, args.version)
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} already exists; pass --overwrite to replace it.")
        out.unlink()

    target = generate_projected_psf(source_wcs,
                           sample_rate=3,
                           psf_width=args.psf_size,
                           star_gaussian_sigma=args.star_gaussian_sigma)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target.save(out)
    print(f"Wrote dynamic PSF target ({args.psf_size}px, FWHM={args.fwhm}px) to {out}")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--fwhm", type=float, default=3.25, help="FWHM of the Gaussian target in pixels")
    common.add_argument("--out-dir", type=Path, default=Path(), help="directory to write the output file to")
    common.add_argument("--version", default="1", help="file version used in the output filename")
    common.add_argument("--overwrite", action="store_true", help="replace an existing output file")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    static = sub.add_parser("static", parents=[common],
                            help="build a static PSF model to the fixed target")
    static.add_argument("images", nargs="+",
                        help="input FITS images, all from one spacecraft and polarization")
    static.add_argument("--obs", required=True, choices=["1", "2", "3", "4"],
                        help="spacecraft observatory code")
    static.add_argument("--pol", required=True, choices=list(PSF_MODEL_TYPES),
                        help="polarization character of the level 0 type code (M, Z, P, or R for clear)")
    static.add_argument("--date", type=datetime.fromisoformat, default=None,
                        help="date for the output filename; models apply to observations on or after it "
                             "(default: earliest DATE-OBS among the inputs)")
    static.add_argument("--psf-size", type=int, default=48,
                        help="star cutout and patch size in pixels; a multiple of 3 (default 48, as in production)")
    static.add_argument("--alpha", type=float, default=2.0,
                        help="regularization alpha (Coma Off It paper)")
    static.add_argument("--epsilon", type=float, default=0.3,
                        help="regularization epsilon (Coma Off It paper)")
    static.add_argument("--hdu", type=int, default=1, help="HDU holding the image data")
    static.add_argument("--star-threshold", type=float, default=3,
                        help="star detection threshold in sigma")
    static.add_argument("--saturation-threshold", type=float, default=np.inf,
                        help="ignore stars with pixels above this value")
    static.add_argument("--star-minimum", type=float, default=0,
                        help="minimum star peak value to include")
    static.add_argument("--star-maximum", type=float, default=np.inf,
                        help="maximum star peak value to include")
    static.add_argument("--average-method", default="median", choices=["median", "mean", "percentile"])
    static.add_argument("--workers", type=int, default=None, help="worker processes (default: all CPUs)")
    static.add_argument("--save-source", action="store_true",
                        help="also save the measured source ArrayPSF for inspection")
    static.set_defaults(func=run_static)

    target = sub.add_parser("target", parents=[common],
                            help="save the fixed target for the dynamic PSF correction")
    target.add_argument("--source-wcs-path", type=str, required=True,
                        help="path to source image with a WCS to use")
    target.add_argument("--date", type=datetime.fromisoformat, required=True,
                        help="date for the output filename; the target applies to observations on or after it")
    target.add_argument("--psf-size", type=int, default=63,
                        help="patch size; a multiple of 3. The dynamic correction reads its patch size from "
                             "this file (default 63)")
    target.add_argument("--star-gaussian-fwhm",
                        type=float, default=3.3 / 2.355, help="full width half maximum of the star in pixels")
    target.set_defaults(func=run_target)

    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    args.func(args)
