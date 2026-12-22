import copy
import warnings
from math import floor
from datetime import UTC, datetime

import astropy.units as u
import numpy as np
import remove_starfield
from astropy.io import fits
from astropy.io.fits import getheader
from astropy.nddata import StdDevUncertainty
from astropy.wcs import WCS
from dateutil.parser import parse as parse_datetime_str
from ndcube import NDCollection
from remove_starfield import BlockMasker, ImageHolder, ImageProcessor, Starfield
from remove_starfield.reducers import GaussianReducer
from scipy.stats import circmean
from solpolpy import resolve
from solpolpy.util import solnorth_from_wcs

from punchbowl.data import NormalizedMetadata, load_ndcube_from_fits, write_ndcube_to_fits
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.wcs import calculate_helio_wcs_from_celestial, celestial_north_from_wcs
from punchbowl.exceptions import InvalidDataError
from punchbowl.prefect import get_logger, punch_flow, punch_task
from punchbowl.util import average_datetime, interpolate_data

warnings.filterwarnings("ignore")


def polarize_solar_to_celestial(input_data: PUNCHCube, dtype: np.dtype | None = None) -> PUNCHCube:
    """
    Convert polarization from mzpsolar to Celestial frame.

    All images need their polarization converted to Celestial frame
    to generate the background starfield model.
    """
    output = copy.deepcopy(input_data)

    # Create a data collection for M, Z, P components
    mzp_angles = [-60, 0, 60]*u.degree

    ncols, nrows = input_data.data.shape[-2:]
    wcs1 = calculate_helio_wcs_from_celestial(input_data.wcs.celestial, input_data.meta.astropy_time,
                                              input_data.data.shape[-2:])
    wcs2 = input_data.wcs.deepcopy().celestial

    # Converting polarization w.r.t. Celestial North
    angle_solar_north = solnorth_from_wcs(wcs1, (nrows, ncols))
    angle_celest_north = celestial_north_from_wcs(wcs2, (nrows, ncols))

    zoff = (angle_celest_north.value - angle_solar_north.value) * u.degree
    new_angles = np.stack([zoff - 60 * u.deg, zoff, zoff + 60 * u.deg])

    collection_contents = [
        (label,
         PUNCHCube(data=input_data.data[..., i, :, :],
                wcs=wcs1,
                meta={"POLAR": angle}))
        for label, i, angle in zip(["M", "Z", "P"], [0, 1, 2], mzp_angles, strict=False)
    ]
    data_collection = NDCollection(collection_contents, aligned_axes="all")

    # Resolve data to celestial frame
    celestial_data_collection = resolve(data_collection, "npol", out_angles=new_angles)

    valid_keys = [key for key in celestial_data_collection if key != "alpha"]

    output.data[...] = np.stack([celestial_data_collection[key].data for key in valid_keys], dtype=dtype, axis=-3)

    output.meta.history.add_now("LEVEL3-convert2celestial", "Convert mzpsolar to Celestial")

    return output


def polarize_celestial_to_solar(input_data: PUNCHCube, dtype: np.dtype | None = None) -> PUNCHCube:
    """
    Convert polarization from Celestial frame to mzpsolar.

    All images need their polarization converted back to Solar frame
    after removing the stellar polarization.
    """
    output = copy.deepcopy(input_data)

    # Compute new angles for celestial frame
    ncols, nrows = input_data.data.shape[-2:]
    wcs1 = calculate_helio_wcs_from_celestial(input_data.wcs.celestial, input_data.meta.astropy_time,
                                              input_data.data.shape[-2:])
    wcs2 = input_data.wcs.deepcopy().celestial

    # Converting polarization w.r.t. Celestial North
    angle_solar_north = solnorth_from_wcs(wcs1, (nrows, ncols))
    angle_celest_north = celestial_north_from_wcs(wcs2, (nrows, ncols))

    zoff = (angle_celest_north.value - angle_solar_north.value) * u.degree
    new_angles = np.stack([zoff - 60 * u.deg, zoff, zoff + 60 * u.deg])

    collection_contents = [
        (f"{np.round(new_angles[i, nrows//2, ncols//2].value)} deg",
         PUNCHCube(data=input_data.data[..., i, :, :],
                wcs=wcs1,
                meta={"POLAR": angle}))
        for i, angle in enumerate(new_angles)
    ]
    data_collection = NDCollection(collection_contents, aligned_axes="all")

    # Resolve data to mzpsolar frame
    solar_data_collection = resolve(data_collection, "mzpsolar", in_angles=new_angles)

    valid_keys = [key for key in solar_data_collection if key != "alpha"]

    output.data[...] = np.stack([solar_data_collection[key].data for key in valid_keys], dtype=dtype, axis=-3)

    output.meta.history.add_now("LEVEL3-convert2mzpsolar", "Convert Celestial to mzpsolar")

    return output


class PUNCHImageProcessor(ImageProcessor):
    """Special loader for PUNCH data."""

    def __init__(self, apply_mask: bool = True, key: str = " ") -> None:
        """Create PUNCHImageProcessor."""
        self.apply_mask = apply_mask
        self.key = key

    def load_image(self, filename: str) -> ImageHolder | None:
        """
        Load a PUNCH data into a container usable for starfield model generation.

        n.b. This loader is run during starfield generation but not starfield subtraction.

        Parameters
        ----------
        filename : str
            Input filename to load

        Returns
        -------
        ImageHolder | None
            Loaded data in object suitable for starfield processing, or None if data is corrupted

        """
        try:
            cube = load_ndcube_from_fits(filename,
                                         key=self.key,
                                         include_provenance=False,
                                         include_uncertainty=False,
                                         dtype=np.float32)
        except InvalidDataError:
            return None

        if self.apply_mask:
            mask = cube.data == 0

        data = cube.data

        if self.apply_mask:
            data[..., mask] = np.nan
        return ImageHolder(data, cube.wcs.celestial, cube.meta)

    def preprocess_image(self, image_holder: ImageHolder) -> ImageHolder:
        """
        Pre-process an image array.

        n.b. This pre-processor is run both during starfield generation and starfield subtraction.
        """
        if image_holder.meta["TYPECODE"].value[0] == "P":
            # Polarized data
            image_holder.data = polarize_solar_to_celestial(
                PUNCHCube(data=image_holder.data, wcs=image_holder.wcs, meta=image_holder.meta)).data

        return image_holder

def load_wcs(filename: str) -> WCS | None:
    """
    Safely load the WCS from a FITS file path, returning None if unable to do so.

    Parameters
    ----------
    filename : str
        Input filename from which to load the WCS

    Returns
    -------
    WCS | None
        Loaded WCS object if possible, None if not

    """
    try:
        with fits.open(filename) as hdul:
            wcs = WCS(hdul[1].header, hdul, key="A")
            if hdul[1].header["NAXIS"] == 3:
                    wcs = wcs.dropaxis(2)
            return wcs
    except (OSError, IndexError, KeyError, ValueError):
        return None

def determine_wcs(filenames: list, map_scale: float) -> WCS:
    """
    Calculate a tightly-cropped model WCS.

    This samples the data to determine a minimal celestial WCS to contain the full set.
    It ignores corrupted data, and will always include the first and last valid input file.

    Parameters
    ----------
    filenames : list
        Input filenames from which to calculate an enclosing WCS
    map_scale : float
        World coordinate to pixel ratio (CDELT) in celestial coordinates to use in the target map

    Returns
    -------
    WCS
        Coordinate frame of the celestial map encompassing the valid input data

    """
    logger = get_logger()
    # Load a sample of WCSes and see where they fall in the sky
    wcs_sample = []
    filenames = sorted(filenames)

    index_first = 0
    while load_wcs(filenames[index_first]) is None:
        index_first = index_first + 1

    index_last = len(filenames) - 1
    while load_wcs(filenames[index_last]) is None:
        index_last = index_last - 1

    # Load a sample evenly-spaced through the files, being sure to include the first and last valid images
    indices = np.linspace(index_first, index_last, 150, dtype=int)
    for i in indices:
        path = filenames[i]
        wcs_loaded = load_wcs(path)
        if wcs_loaded is None:
            logger.info(f"Skipped corrupted FITS file: {path}")
        else:
            wcs_sample.append(wcs_loaded)

    # Get the coordinates of the edge of each image
    ras = []
    decs = []
    xs = np.linspace(-1, wcs_sample[0].array_shape[1], 500)
    ys = np.linspace(-1, wcs_sample[0].array_shape[1], 500)
    edgex = np.concatenate((xs,  # bottom edge
                            np.full(len(ys), xs[-1]),  # right edge
                            xs,  # top edge
                            np.full(len(ys), xs[0])))  # left edge
    edgey = np.concatenate((np.full(len(xs), ys[0]),  # bottom edge
                            ys,  # right edge
                            np.full(len(xs), ys[-1]),  # top edge
                            ys))  # left edge
    for wcs in wcs_sample:
        w = wcs.pixel_to_world(edgex, edgey)
        ras.extend(w.ra.deg.ravel())
        decs.extend(w.dec.deg.ravel())

    # Find the center of all the images
    crval = circmean(ras, low=0, high=360), circmean(decs, low=-90, high=90)

    # Start with an all-sky WCS, which we'll crop in
    shape = [floor(180 / map_scale), floor(360 / map_scale)]
    starfield_wcs = WCS(naxis=2)
    # n.b. it seems the RA wrap point is chosen so there's 180 degrees
    # included on either side of crpix
    starfield_wcs.wcs.crpix = [shape[1] / 2 + .5, shape[0] / 2 + .5]
    starfield_wcs.wcs.crval = crval
    starfield_wcs.wcs.cdelt = -map_scale, map_scale
    starfield_wcs.wcs.ctype = "RA---CAR", "DEC--CAR"
    starfield_wcs.wcs.cunit = "deg", "deg"
    starfield_wcs.array_shape = shape

    # Find the crop bounds
    xs, ys = starfield_wcs.world_to_pixel_values(ras, decs)
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    margin = 5 # In degrees
    xmin = int(xmin - margin / map_scale)
    ymin = int(ymin - margin / map_scale)
    xmax = int(xmax + margin / map_scale)
    ymax = int(ymax + margin / map_scale)
    return starfield_wcs[ymin:ymax, xmin:xmax]


class LoggingProgressIndicator:
    """Class implementing remove_starfield's interface for progress indications, which sends progress to the logger."""

    def __init__(self, n_units: int, description: str) -> None:
        """
        Initialize the indicator.

        Parameters
        ----------
        n_units : int
            How high the "progress bar" should count to.
        description : str
            The descriptive name for the progress bar.

        """
        self.logger = get_logger()
        self.description = description
        self.n_units = n_units
        self.count = 0

    def update(self) -> None:
        """Increment the progress bar."""
        self.count += 1
        self.refresh()

    def refresh(self) -> None:
        """Display the progress bar."""
        frequency = 25 if self.description == "Reprojecting" else 250
        if self.count % frequency == 0:
            self.logger.info(f"{self.description} progress: {self.count} / {self.n_units}")

    def close(self) -> None:
        """Finish the progress bar."""
        self.logger.info(f"{self.description} complete")


def load_dateobs(filename: str) -> str | None:
    """
    Safely load the WCS from a FITS file path, returning None if unable to do so.

    Parameters
    ----------
    filename : str
        Input filename from which to load the dateobs metadata

    Returns
    -------
    str | None
        Loaded dateobs string if possible, None if not

    """
    try:
        return getheader(filename, 1)["DATE-OBS"]
    except (OSError, IndexError, KeyError, ValueError):
        return None


@punch_flow(log_prints=True, timeout_seconds=21_600)
def generate_starfield_background(
        filenames: list[str],
        map_scale: float = 0.01,
        target_mem_usage: float = 1000,
        n_procs: int | None = None,
        reference_time: datetime | None = None,
        is_polarized: bool = False,
        out_file: str | None = None) -> PUNCHCube | None :
    """Create a background starfield map from a series of PUNCH images over a long period of time."""
    logger = get_logger()

    if reference_time is None:
        reference_time = datetime.now(UTC)
    elif isinstance(reference_time, str):
        reference_time = parse_datetime_str(reference_time)

    logger.info("construct_starfield_background started")

    # create an empty array to fill with data
    # open the first file in the list to ge the shape of the file
    if len(filenames) == 0:
        msg = "filenames cannot be empty"
        raise ValueError(msg)

    starfield_wcs = determine_wcs(filenames, map_scale)

    date_obses = [d for f in filenames if (d := load_dateobs(f)) is not None]
    times = [datetime.fromisoformat(d) for d in date_obses]

    meta = NormalizedMetadata.load_template("PSM" if is_polarized else "CSM", "3")
    meta["DATE-OBS"] = reference_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    meta["DATE-BEG"] = min(times).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    meta["DATE-END"] = max(times).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    meta["DATE-AVG"] = average_datetime(times).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    meta["DATE"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

    if is_polarized:
        logger.info("Building starfields")
        starfield_mzp = remove_starfield.build_starfield_estimate(
            filenames,
            attribution=False,
            frame_count=False,
            reducer=GaussianReducer(min_size=20),
            starfield_wcs=starfield_wcs,
            starfield_shape=(3, *starfield_wcs.array_shape),
            n_procs=n_procs,
            processor=PUNCHImageProcessor(apply_mask=True, key="A"),
            handle_wrap_point=False,
            dtype=np.float32,
            mask_strategy=BlockMasker(128, 128),
            pbar_class=LoggingProgressIndicator,
            target_mem_usage=target_mem_usage)
        logger.info("Done building starfields")
        out_data = starfield_mzp.starfield
        out_wcs = calculate_helio_wcs_from_celestial(starfield_mzp.wcs, meta.astropy_time,
                                                     starfield_mzp.starfield.shape)
    else:
        logger.info("Starting clear starfield")
        starfield_clear = remove_starfield.build_starfield_estimate(
            filenames,
            attribution=False,
            frame_count=False,
            reducer=GaussianReducer(min_size=20),
            starfield_wcs=starfield_wcs,
            n_procs=n_procs,
            processor=PUNCHImageProcessor(apply_mask=True, key="A"),
            handle_wrap_point=False,
            dtype=np.float32,
            mask_strategy=BlockMasker(128, 128),
            pbar_class=LoggingProgressIndicator,
            target_mem_usage=target_mem_usage)
        logger.info("Ending clear starfield")
        out_data = starfield_clear.starfield
        out_wcs = calculate_helio_wcs_from_celestial(starfield_clear.wcs,
                                                        meta.astropy_time,
                                                        starfield_clear.starfield.shape)

    # TODO - Replace uncertainty below with values folded through starfield estimation logic
    output = PUNCHCube(data=out_data, uncertainty=StdDevUncertainty(np.sqrt(out_data)), wcs=out_wcs, meta=meta)
    output.meta.history.add_now("LEVEL3-starfield_background", "constructed starfield_bg model")

    logger.info("construct_starfield_background finished")

    if out_file is not None:
        write_ndcube_to_fits(output, filename=out_file, write_hash=False, overwrite=True)
        return None

    return [output]


@punch_task
def subtract_starfield_background_task(data_object: PUNCHCube,
                                       before_starfield_path: str | None = None,
                                       after_starfield_path: str | None = None,
                                       is_polarized: bool = False) -> PUNCHCube:
    """
    Subtracts a background starfield from an input data frame.

    checks the dimensions of input data frame and background starfield match and
    subtracts the background starfield from the data frame of interest.

    Parameters
    ----------
    data_object : PUNCHCube
        A PUNCHCube data frame to be background subtracted
    before_starfield_path : str
        path to a PUNCHCube background starfield map centered before the observation
    after_starfield_path : str
        path to a PUNCHCube background starfield map centered after the observation
    is_polarized : bool
        whether the data is polarized

    Returns
    -------
    PUNCHCube
        A background starfield subtracted data frame

    """
    logger = get_logger()
    logger.info("subtract_starfield_background started")

    if before_starfield_path is None and after_starfield_path is None:
        output = data_object
        output.meta.history.add_now("LEVEL3-subtract_starfield_background",
                                           "starfield subtraction skipped since model paths are empty")
        return output

    if before_starfield_path is None or after_starfield_path is None:
        raise ValueError("Both a starfield model before and after the observation must be provided.")

    star_datacube_before = load_ndcube_from_fits(before_starfield_path)
    star_datacube_after = load_ndcube_from_fits(after_starfield_path)

    original_mask = (data_object.data == 0) * ~np.isfinite(data_object.uncertainty.array)
    celestial_wcs = data_object.celestial_wcs.celestial

    # The starfield models are built in the celestial polarization frame, so the image must be put in that frame too
    image_data = data_object.data
    # Each starfield model is handed to remove_starfield in its own celestial frame, so that it is reprojected
    # exactly once (into the image frame). remove_starfield blurs the image to match one reprojection to build
    # the model plus one to bring it back, so any extra reprojection (e.g. pre-reprojecting the models into the
    # image frame to interpolate them) over-blurs the model relative to the image and leaves star residuals.
    # Interpolating the two subtracted images afterward is equivalent to interpolating the models, since the
    # subtraction is linear.
    image_holder = ImageHolder(image_data, celestial_wcs, data_object.meta)
    subtracted_cubes = []
    for star_datacube in (star_datacube_before, star_datacube_after):
        starfield_model = Starfield(
            np.stack((star_datacube.data, star_datacube.uncertainty.array), axis=0),
            star_datacube.celestial_wcs.celestial,
        )
        subtracted = starfield_model.subtract_from_image(
            # The second layer here doesn't actually get used, but we need something for compatibility with the
            # starfield model's second layer, which holds its uncertainty. (We keep the difference of the first
            # layers as our output image, but we use only the reprojected starfield's second layer, which we add in
            # quadrature with the input image's uncertainty.)
            ImageHolder(np.stack((image_holder.data, image_holder.data)), celestial_wcs, data_object.meta),
            handle_wrap_point=False, processor=PUNCHImageProcessor())

        # Channel 0 is the subtracted data; for channel 1 we only want the starfield uncertainty sample
        subtracted_cubes.append(PUNCHCube(data=subtracted.subtracted[0],
                                          uncertainty=StdDevUncertainty(subtracted.starfield_sample[1]),
                                          wcs=celestial_wcs,
                                          # Store the starfield meta to assign its DATE-OBS to this subtracted image,
                                          # which is used in the interpolation
                                          meta=star_datacube.meta))

    subtracted_data, starfield_uncertainty = interpolate_data(
        subtracted_cubes[0],
        subtracted_cubes[1],
        data_object.meta.datetime,
        allow_extrapolation=False,
        and_uncertainty=True,
        infill_nans=True)

    if is_polarized:
        subtracted_data = polarize_celestial_to_solar(
            PUNCHCube(data=subtracted_data, wcs=data_object.celestial_wcs, meta=data_object.meta)).data

    data_object.data[...] = subtracted_data
    data_object.uncertainty.array[...] = np.sqrt(data_object.uncertainty.array**2 + starfield_uncertainty**2)

    # Reset the data to be zero in invalid regions
    data_object.data[original_mask] = 0
    data_object.data[~np.isfinite(data_object.data)] = 0

    data_object.meta.history.add_now("LEVEL3-subtract_starfield_background", "subtracted starfield background")
    logger.info("subtract_starfield_background finished")

    return data_object


def create_empty_starfield_background(data_object: PUNCHCube) -> np.ndarray:
    """Create an empty starfield background map."""
    return np.zeros_like(data_object.data)
