from __future__ import annotations

import io
import os
import string
import hashlib
import os.path
import warnings
import traceback
import subprocess
import multiprocessing as mp
from copy import deepcopy
from typing import Any
from pathlib import Path
from datetime import UTC, datetime
from itertools import repeat
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import astropy.units as u
import lxml.etree as et
import numpy as np
from astropy.io import fits
from astropy.io.fits import Header
from astropy.nddata import StdDevUncertainty
from astropy.wcs import WCS, FITSFixedWarning
from glymur import Jp2k, jp2box
from matplotlib.colors import PowerNorm
from ndcube import NDCollection
from PIL import Image, ImageDraw, ImageFont

from punchbowl.data.color import cmap_punch
from punchbowl.data.meta import NormalizedMetadata
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.visualize import radial_distance
from punchbowl.data.wcs import GCRSWCS
from punchbowl.exceptions import InvalidDataError

_ROOT = os.path.abspath(os.path.dirname(__file__))

CALIBRATION_ANNOTATION = "{OBSRVTRY} - {TYPECODE}{OBSCODE} - {DATE-OBS} - exptime: {EXPTIME} s - polarizer: {POLAR} deg"


def write_file_hash(path: str, data: bytes | None = None) -> None:
    """Create a SHA-256 hash for a file."""
    file_hash = hashlib.sha256()
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    file_hash.update(data)

    with open(path + ".sha256", "w") as f:
        f.write(file_hash.hexdigest())


def get_base_file_name(cube: PUNCHCube) -> str:
    """Determine the base file name without file type extension."""
    obscode = cube.meta["OBSCODE"].value
    file_level = cube.meta["LEVEL"].value
    type_code = cube.meta["TYPECODE"].value
    date_string = cube.meta.datetime.strftime("%Y%m%d%H%M%S")
    file_version = cube.meta["FILEVRSN"].value
    file_version = "?" if file_version == "" else file_version  # file version should never be empty!
    return "PUNCH_L" + file_level + "_" + type_code + obscode + "_" + date_string + "_v" + file_version


class DefaultFormatter(string.Formatter):
    """A formatter that doesn't fail if a keyword is missing. Used for quicklook."""

    def get_field(self, field_name: str, args: Any, kwargs: Any) -> str:
        """Provide a special getter that returns the name if it fails."""
        try:
            return super().get_field(field_name, args, kwargs)
        except (KeyError, AttributeError, IndexError):
            return "{" + field_name + "}", ()

def _create_meta_for_helioviewer() -> et.Element:
    """Generate a helioviewer XML Tree so JPEG2000 files render properly."""
    now_no_microsecs = str(datetime.now(UTC).replace(microsecond=0))
    helioviewer_element = et.Element("helioviewer")
    et.SubElement(helioviewer_element,"HV_ROTATION").text = "0.0"
    et.SubElement(helioviewer_element,"HV_COMMENT").text = \
    f"""JP2 file created at Southwest Research Institute using punchbowl's write_ndcube_to_quicklook at {now_no_microsecs}.
    Contact punch_soc@swri.org for more details regarding this JP2 file.""" # noqa: E501
    et.SubElement(helioviewer_element,"HV_SUPPORTED").text = "TRUE"
    return helioviewer_element


def _header_to_xml(header: Header) -> et.Element:
    """
    Convert image header metadata into an XML Tree that can be inserted into a JPEG2000 file header.

    (Helper function adapted from SunPy)
    """
    fits = et.Element("fits")
    already_added = set()
    for key in header:
        if (key in already_added):
            continue
        already_added.add(key)
        el = et.SubElement(fits, key)
        data = header.get(key)
        data = ("1" if data else "0") if isinstance(data, bool) else str(data)
        el.text = data
    return fits


def _generate_jp2_xmlbox(header: Header) -> jp2box.XMLBox:
    """
    Generate the JPEG2000 XML box to be inserted into the JPEG2000 file.

    (Helper function adapted from SunPy)
    """
    header_xml = _header_to_xml(header)
    meta = et.Element("meta")
    meta.append(header_xml)
    meta.append(_create_meta_for_helioviewer())
    tree = et.ElementTree(meta)
    return jp2box.XMLBox(xml=tree)


def write_ndcube_to_quicklook(cube: PUNCHCube, # noqa: C901
                              filename: str,
                              layer: int | str | None = "tb",
                              vmin: float = 1e-14,
                              vmax: float = 1e-12,
                              include_meta: bool = True,
                              annotation: str | None = None,
                              color: bool = False,
                              gamma: float = 1/2.2,
                              trim_edge: float | tuple[float, float] | list[float, float] | None = 0.705,
                              write_hash: bool = False,
                              ) -> None:
    """
    Write a PUNCHCube to a Quicklook format as a jpeg.

    Parameters
    ----------
    cube : PUNCHCube
        data cube to visualize
    filename : str
        path to save output, must end in .jp2, .j2k, .jpeg, .jpg
    layer : int | str | None
        if the cube is 3D and an integer is provided, selects cube.data[layer] for visualization
        if the cube is 3D and the string 'tB' is provided, visualizes the computed total brightness
    vmin : float
        the lower limit value to visualize
    vmax : float
        the upper limit value to visualize
    include_meta : bool
        whether to include metadata in the JPEG2000 file
    annotation : str | None
        a formatted string to add to the bottom of the image as a label
        can access metadata by key, e.g. "typecode={TYPECODE}" would write the data's typecode into the image
    color : bool
        flag to generate RGB quicklook files, grayscale by default
    gamma : float
        power law exponent used for color normalization
    trim_edge : float, tuple[float, float], list[float, float], None
        Option to trim the edges of quicklook products to the specified fractional radial distance.
        One input value trims the outer boundary only, while two trim both the inner and outer boundaries.
        0.705 is a reasonable value for the outer boundary.
    write_hash : bool
        writes a .sha hash for each file, this is intended for QuickPUNCH products where the SHA is used

    Returns
    -------
    None

    """
    if (len(cube.data.shape) != 2) and layer is None:
        msg = "Output data must be two-dimensional, or a layer must be specified"
        raise ValueError(msg)

    if not filename.endswith((".jp2", ".j2k", ".jpeg", ".jpg")):
        msg = ("Filename must have a valid file extension `.jpeg`, `jpg`, `.jp2` or `.j2k`"
               f"Found: {os.path.splitext(filename)[1]}")
        raise ValueError(msg)

    norm = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)

    if cube.data.ndim == 2:
        image = cube.data
    elif cube.data.ndim == 3:
        if isinstance(layer, str) and layer.casefold() == "tb":
            if cube.meta["LEVEL"].value == "2":
                image = 2 / 3 * np.sum(cube.data, axis=0)
            elif cube.meta["LEVEL"].value == "3":
                if cube.meta["TYPECODE"].value == "PI": # noqa: SIM108
                    image = 2 / 3 * np.sum(cube.data, axis=0)
                else:
                    image = cube.data[0]
            else:
                raise RuntimeError("Level 0 and 1 data cannot be converted to tB because they're single polarizations.")
        elif isinstance(layer, int):
            image = cube.data[layer, :, :]
        else:
            raise ValueError("Provide a valid data layer (integer layer number or 'tB').")
    else:
        raise ValueError("Provide either two-dimensional or three-dimensional input data for quicklook display.")

    if (cube.meta["LEVEL"].value in ["2", "3", "Q"]):
        if isinstance(trim_edge, (tuple, list)):
            r_min, r_max = sorted(trim_edge)
            r = radial_distance(cube.data.shape[-2], cube.data.shape[-1])
            radial_mask = (r >= r_min) & (r <= r_max)
        elif isinstance(trim_edge, float):
            radial_mask = radial_distance(cube.data.shape[-2], cube.data.shape[-1]) < trim_edge
        else:
            radial_mask = 1
        image *= radial_mask

    if color:
        # deprecation: this RGBA is not really used anymore because JHelioviewer wants greyscale images
        mode = "RGBA"
        scaled_arr = (cmap_punch(norm(np.flipud(image))) * 255).astype(np.uint8)
        fill_value = (255, 255, 255)
    else:
        mode = "L"
        zero_mask = (np.flipud(image) == 0)
        scaled_arr = (np.clip(norm(np.flipud(image)) * 255, 1, 255)).astype(np.uint8)
        scaled_arr[zero_mask] = 0
        fill_value = 255

    pil_image = Image.fromarray(scaled_arr, mode=mode)

    if annotation:
        pad_height = int(image.shape[1] * 50 / 2048)
        padded_image = Image.new(mode, (pil_image.width, pil_image.height + pad_height))

        padded_image.paste(pil_image, (0, 0))

        draw = ImageDraw.Draw(padded_image)
        font = ImageFont.load_default(size=int(pad_height / 2))

        formatter = DefaultFormatter()
        text = formatter.format(annotation, **cube.meta)
        text_offset = int(10 * image.shape[1] / 2048)
        text_position = (text_offset, pil_image.height + text_offset)
        draw.text(text_position, text, font=font, fill=fill_value)
        pil_image = padded_image

    if filename.endswith((".jpeg", ".jpg")):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        pil_image.convert("RGB").save(filename)
        return

    arr_image = np.array(pil_image)

    tmp_filename = f"{filename}tmp.jp2"
    os.makedirs(os.path.dirname(tmp_filename), exist_ok=True)
    jp2 = Jp2k(tmp_filename, arr_image)
    meta_boxes = jp2.box
    target_index = len(meta_boxes) - 1
    if include_meta:
        header = cube.meta.to_fits_header(wcs=cube.wcs)
        header.remove("COMMENT", ignore_missing=True, remove_all=True)
        fits_box = _generate_jp2_xmlbox(header)
        meta_boxes.insert(target_index, fits_box)
    jp2.wrap(filename, boxes=meta_boxes)
    os.remove(tmp_filename)

    if write_hash:
        write_file_hash(filename)


def write_quicklook_to_mp4(files: list[str],
                           filename: str,
                           framerate: int = 5,
                           resolution: int = 1024,
                           codec: str = "libx264",
                           ffmpeg_cmd: str = "ffmpeg",
                           ) -> None:
    """
    Write a list of input quicklook jpeg2000 files to an output mp4 animation.

    Parameters
    ----------
    files : list[str]
        List of input files to animate
    filename : str
        Output filename
    framerate : int, optional
        Frame rate (default 5)
    resolution : int, optional
        Output resolution (default 1024)
    codec : str, optional
        Codec to use for encoding. For GPU acceleration.
        "h264_videotoolbox" can be used on ARM Macs, "h264_nvenc" can be used on Intel machines.
    ffmpeg_cmd : str
        path to the ffmpeg executable

    """
    input_sequence = f"concat:{'|'.join(files)}"

    ffmpeg_command = [
        ffmpeg_cmd,
        "-framerate", str(framerate),
        "-i", input_sequence,
        "-vf", f"scale=-1:{resolution}",
        "-c:v", codec,
        "-pix_fmt", "yuv420p",
        "-y",
        filename,
    ]

    subprocess.run(ffmpeg_command, check=False)  # noqa: S603


def write_ndcube_to_fits(cube: PUNCHCube,
                         filename: str,
                         overwrite: bool = False,
                         write_hash: bool = True,
                         skip_stats: bool = False,
                         skip_wcs_conversion: bool = False,
                         uncertainty_quantize_level: float = 16) -> None:
    """Write a PUNCHCube as a FITS file."""
    if not filename.endswith(".fits"):
        msg = (
            "Filename must have a valid file extension `.fits`"
            f"Found: {os.path.splitext(filename)[1]}"
        )
        raise ValueError(msg)

    if not overwrite and os.path.exists(filename):
        raise OSError(
            f'File {filename} already exists. If you mean to replace it then use the argument "overwrite=True".')

    cube.meta["FILENAME"] = os.path.basename(filename)

    meta = cube.meta if skip_stats else _update_statistics(cube)

    full_header = meta.to_fits_header(wcs=cube.wcs, write_celestial_wcs=not skip_wcs_conversion,
                                      celestial_wcs=cube.celestial_wcs if isinstance(cube, PUNCHCube) else None)

    hdu_data = fits.CompImageHDU(data=cube.data.astype(np.float32) if cube.data.dtype == np.float64 else cube.data,
                                 header=full_header,
                                 name="Primary data array")
    hdu_provenance = _make_provenance_hdu(meta.provenance)

    hdul = cube.wcs.to_fits()
    hdul[0] = fits.PrimaryHDU()
    hdul.insert(1, hdu_data)
    if meta["LEVEL"].value != "0" and cube.uncertainty is not None:
        hdu_uncertainty = fits.CompImageHDU(data=_pack_uncertainty(cube),
                                            header=full_header,
                                            name="Uncertainty array",
                                            quantize_level=uncertainty_quantize_level,
                                            quantize_method=2)
        hdul.insert(2, hdu_uncertainty)
    hdul.append(hdu_provenance)
    # We write the FITS file to an in-memory buffer, which then gets written to disk. Test show that over NFS this
    # halves the write-out time.
    buffer = io.BytesIO()
    hdul.writeto(buffer, checksum=True)
    hdul.close()
    if write_hash:
        # Generate a hash using the data in the buffer
        write_file_hash(filename, buffer.getbuffer())
    with open(filename, "wb") as f:
         # Now write the buffered data to disk
         f.write(buffer.getbuffer())


def _make_provenance_hdu(filenames: list[str]) -> fits.BinTableHDU:
    hdu_provenance = fits.BinTableHDU.from_columns(fits.ColDefs([fits.Column(
        name="provenance", format="A40", array=np.char.array(filenames))]))
    hdu_provenance.name = "File provenance"
    return hdu_provenance


def _pack_uncertainty(cube: PUNCHCube) -> np.ndarray:
    """Compress the uncertainty for writing to file."""
    output = np.zeros_like(cube.data) - 999 if cube.uncertainty is None else 1 / (cube.uncertainty.array / cube.data)
    if cube.mask is not None:
        output[cube.mask] = 0
    return output

def _unpack_uncertainty(uncertainty_array: np.ndarray, data_array: np.ndarray) -> np.ndarray:
    """Uncompress the uncertainty when reading from a file."""
    # This is (1/uncertainty_array) * data_array, but this way we save time on memory allocation
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(1, uncertainty_array, out=uncertainty_array)
        np.multiply(data_array, uncertainty_array, out=uncertainty_array)
        uncertainty_array[np.isnan(uncertainty_array) * (data_array == 0)] = np.inf
    return uncertainty_array


def _update_statistics(cube: PUNCHCube, modify_inplace: bool = False) -> NormalizedMetadata:
    """Update image statistics in metadata before writing to file."""
    meta = cube.meta
    if not modify_inplace:
        meta = deepcopy(meta)

    meta["DATAZER"] = len(np.where(cube.data == 0)[0])

    meta["DATASAT"] = len(np.where(cube.data >= meta["DSATVAL"].value)[0])

    nonzero_data = cube.data[np.isfinite(cube.data) * (cube.data != 0)].flatten()

    if len(nonzero_data) > 0:
        meta["DATAAVG"] = np.mean(nonzero_data).item()
        meta["DATAMDN"] = np.median(nonzero_data).item()
        meta["DATASIG"] = np.std(nonzero_data).item()
    else:
        meta["DATAAVG"] = -999.0
        meta["DATAMDN"] = -999.0
        meta["DATASIG"] = -999.0

    percentile_percentages = [1, 10, 25, 50, 75, 90, 95, 98, 99]
    if len(nonzero_data) > 0:
        percentile_values = np.percentile(nonzero_data, percentile_percentages)
        if np.any(np.isnan(percentile_values)):  # report nan if any of the values are nan
            percentile_values = [-999.0 for _ in percentile_percentages]

        for percent, value in zip(percentile_percentages, percentile_values, strict=True):
            meta[f"DATAP{percent:02d}"] = value

        meta["DATAMIN"] = np.min(nonzero_data).item()
        meta["DATAMAX"] = np.max(nonzero_data).item()
    else:
        for percent in percentile_percentages:
            meta[f"DATAP{percent:02d}"] = -999.0

        meta["DATAMIN"] = 0.0
        meta["DATAMAX"] = 0.0

    return meta


def load_ndcube_from_fits(path: str | Path, key: str = " ", include_provenance: bool = True,
                          include_uncertainty: bool = True, dtype: type = float) -> PUNCHCube:
    """Load a PUNCHCube from a FITS file."""
    try:
        with warnings.catch_warnings(), fits.open(path) as hdul:
            warnings.filterwarnings(action="ignore", message=".*CROTA.*Human-readable solar north pole angle.*",
                                    category=FITSFixedWarning)
            primary_hdu = hdul[1]
            data = primary_hdu.data
            header = primary_hdu.header
            # Reset checksum and datasum to match astropy.io.fits behavior
            header["CHECKSUM"] = ""
            header["DATASUM"] = ""
            meta = NormalizedMetadata.from_fits_header(header)
            if include_provenance:
                if isinstance(hdul[-1], fits.hdu.BinTableHDU):
                    meta._provenance = hdul[-1].data["provenance"]  # noqa: SLF001
                else:
                    msg = "Provenance HDU does not appear to be BinTableHDU type."
                    raise ValueError(msg)  # noqa: TRY301
            if "CPDIS1A" in header:
                # Work around a possible astropy bug, see https://github.com/astropy/astropy/issues/18914
                del header["CPDIS1A"]
                del header["CPDIS2A"]
                del header["DP1A"]
                del header["DP2A"]
            wcs = WCS(header, hdul, key=key)
            celestial_wcs = None
            if key == " ":
                try:
                    celestial_wcs = GCRSWCS(header, hdul, key="A", meta=meta)
                    # If we're loading *lots* of cubes at once, keeping two copies of the distortion tables can matter.
                    # Since they're identical, let's de-duplicate them.
                    celestial_wcs.cpdis1 = wcs.cpdis1
                    celestial_wcs.cpdis2 = wcs.cpdis2
                except KeyError:
                    # Raised if there isn't a WCS under the "A" key
                    warnings.warn("Celestial WCS not found")
            unit = u.ct

            if include_uncertainty and len(hdul) >= 3 and isinstance(hdul[2], fits.hdu.CompImageHDU):
                secondary_hdu = hdul[2]
                uncertainty = _unpack_uncertainty(secondary_hdu.data.astype(float), data).astype(dtype)
                mask = np.isinf(uncertainty)
                uncertainty = StdDevUncertainty(uncertainty)
            else:
                uncertainty = None
                mask = None
    except (OSError, IndexError, ValueError, KeyError) as err:
        msg = f"Could not read {path}, file may be corrupted."
        raise InvalidDataError(msg) from err

    return PUNCHCube(
        data.view(dtype=data.dtype.newbyteorder()).byteswap().astype(dtype),
        wcs=wcs,
        celestial_wcs=celestial_wcs,
        uncertainty=uncertainty,
        meta=meta,
        unit=unit,
        mask=mask,
    )


def _load_many_cubes_caller(path: str | Path, kwargs: dict, allow_errors: bool) -> PUNCHCube | str:
    try:
        return load_ndcube_from_fits(path, **kwargs)
    except KeyboardInterrupt:
        raise
    except:
        if allow_errors:
            return traceback.format_exc()
        raise


def load_many_cubes_iterable(paths: list[str | Path], n_workers: int | None = None, allow_errors: bool = False,
                             **kwargs: dict) -> list[PUNCHCube | str]:
    """
    Load many PUNCHCubes in parallel.

    Does not fork so as to be Prefect-compatible.

    When used as an iterator, cubes are yielded as they are loaded, allowing e.g. progress messages to be printed

    Parameters
    ----------
    paths
        File paths to load.
    n_workers
        Number of parallel workers to use. A large number may overwhelm the main thread (which has to receive each
        loaded cube), limiting the speed benefits of using many workers.
    allow_errors
        If True, if an exception is raised when loading a cube, the traceback is yielded rather than a PUNCHCube. If
        False, exceptions are raised in the normal way.
    kwargs
        Extra args are passed to `load_ndcube_from_fits`

    """
    context = mp.get_context("forkserver")
    if n_workers is None or n_workers < 0:
        n_workers = os.cpu_count()
    with ProcessPoolExecutor(min(n_workers, len(paths)), mp_context=context) as p:
        yield from p.map(_load_many_cubes_caller, paths, repeat(kwargs), repeat(allow_errors))


def load_many_cubes(paths: list[str | Path], n_workers: int | None = None, allow_errors: bool = False,
                    progress_bar: bool = False, **kwargs: dict) -> list[PUNCHCube | str]:
    """
    Load many PUNCHCubes in parallel.

    Does not fork so as to be Prefect-compatible.

    Parameters
    ----------
    paths
        File paths to load.
    n_workers
        Number of parallel workers to use. A large number may overwhelm the main thread (which has to receive each
        loaded cube), limiting the speed benefits of using many workers.
    allow_errors
        If True, if an exception is raised when loading a cube, the traceback is yielded rather than a PUNCHCube. If
        False, exceptions are raised in the normal way.
    progress_bar
        If True, show a progress bar
    kwargs
        Extra args are passed to `load_PUNCHCube_from_fits`

    Returns
    -------
    A list of PUNCHCubes (or traceback strings)

    """
    iterable = load_many_cubes_iterable(paths, n_workers, allow_errors, **kwargs)
    if progress_bar:
        from tqdm.auto import tqdm  # noqa: PLC0415
        iterable = tqdm(iterable, total=len(paths))
    return list(iterable)


def check_outlier(cube: PUNCHCube) -> bool:
    """Check the input data cube for outlier flagging."""
    for flag in ["OUTLIER", "BADPKTS"]:
        if flag not in cube.meta:
            warnings.warn(f"Input cube does not contain {flag} keyword.")
        elif cube.meta[flag].value != 0:
            return True
    return False


def encode_outliers(cubes: list[PUNCHCube]) -> int:
    """Encode the input data cube to return the outlier status for spacecraft 4321."""
    outliers = {}
    for cube in cubes:
        outliers[cube.meta["OBSCODE"].value] = cube.meta["OUTLIER"].value

    result = 0
    for i, code in enumerate(["1", "2", "3", "4"]):
        if outliers.get(code, False):
            result |= (1 << (i+1))

    return result


def decode_outliers(cube: PUNCHCube) -> dict:
    """Decode the input data cube to return the outlier status for spacecraft 4321."""
    return {
        "4": bool(cube.meta["OUTLIER"].value & 0b10000),
        "3": bool(cube.meta["OUTLIER"].value & 0b01000),
        "2": bool(cube.meta["OUTLIER"].value & 0b00100),
        "1": bool(cube.meta["OUTLIER"].value & 0b00010),
    }


def remix_collection(data: Sequence[Any] | np.ndarray,
                    wcs: WCS,
                    labels: tuple[str, ...] = ("M", "Z", "P"),
                    indices: tuple[int, ...] = (0, 1, 2),
                    angles: tuple[u.Quantity, ...] = (-60 * u.deg, 0 * u.deg, 60 * u.deg),
                    ) -> NDCollection:
    """
    Create an NDCollection of image cubes primarily used for solpolpy.

    Parameters
    ----------
    data : Sequence or numpy.ndarray
        Input cubes containing-
        - a sequence of PUNCHCube-like objects with a ``.data`` attribute, or
        - a 3D NumPy array / FITS cube with shape ``(nz, ny, nx)``
    wcs : astropy.wcs.WCS
        WCS to assign to the output cubes.
    labels : tuple[str, ...], optional
        Labels for the collection entries.
    indices : tuple[int, ...], optional
        Indices selecting elements from ``data``.
    angles : tuple[astropy.units.Quantity, ...], optional
        Polarizer angles stored in the ``POLAR`` metadata.

    Returns
    -------
    NDCollection
        Collection of ``PUNCHCube`` objects with aligned axes.

    """
    if not (len(labels) == len(indices) == len(angles)):
        raise ValueError("labels, indices, and angles must have the same length.")

    collection_contents: list[tuple[str, PUNCHCube]] = []

    for label, idx, angle in zip(labels, indices, angles, strict=False):
        cube = PUNCHCube(data=data[idx].data, wcs=wcs,
            meta={"POLAR": angle})
        collection_contents.append((label, cube))

    return NDCollection(collection_contents, aligned_axes="all")
