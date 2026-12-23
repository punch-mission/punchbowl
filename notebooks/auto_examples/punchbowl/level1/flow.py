import os
import pathlib
from datetime import UTC, datetime
from collections.abc import Generator

import astropy.units as u
import numpy as np
from regularizepsf import ArrayPSFBuilder, ArrayPSFTransform, simple_functional_psf
from regularizepsf.util import calculate_covering

from punchbowl.data import NormalizedMetadata
from punchbowl.data.meta import check_moon_in_fov
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.units import calculate_image_pixel_area, dn_to_msb
from punchbowl.level1.alignment import align_task
from punchbowl.level1.deficient_pixel import remove_deficient_pixels_task
from punchbowl.level1.despike import despike_polseq_task
from punchbowl.level1.destreak import destreak_task
from punchbowl.level1.dynamic_psf import correct_dynamic_psf_task
from punchbowl.level1.dynamic_stray_light import remove_dynamic_stray_light_task
from punchbowl.level1.initial_uncertainty import update_initial_uncertainty_task
from punchbowl.level1.nfi_dynamic_stray_light import remove_nfi_stray_light
from punchbowl.level1.quartic_fit import perform_quartic_fit_task
from punchbowl.level1.sqrt import decode_sqrt_data
from punchbowl.level1.static_psf import correct_static_psf_task
from punchbowl.level1.stray_light import remove_stray_light_task
from punchbowl.level1.vignette import correct_vignetting_task
from punchbowl.prefect import get_logger, punch_flow
from punchbowl.util import DataLoader, load_image_task, load_mask_file, output_image_task

KEYS_TO_NOT_COPY = ["BUNIT", "DESCRPTN", "FILENAME", "ISSQRT", "LEVEL", "TITLE", "TYPECODE", "FILEVRSN"]


@punch_flow
def generate_psf_model_core_flow(input_filepaths: list[str],
                                 masks: list[pathlib.Path | str] | np.ndarray | Generator = None,
                                 alpha: float = 2.0,
                                 epsilon: float = 0.3,
                                 image_shape: tuple[int, int] = (2048, 2048),
                                 psf_size: int = 32,
                                 target_fwhm: float = 3.25) -> ArrayPSFTransform:
    """Generate PSF model."""
    # Define the target PSF as a symmetric Gaussian
    center = psf_size / 2
    sigma = target_fwhm / 2.355
    @simple_functional_psf
    def target(row, col, x0=center, y0=center, sigma_x=sigma, sigma_y=sigma) -> np.ndarray:  # noqa: ANN001
        return np.exp(-(np.square(row - x0) / (2 * np.square(sigma_x))
                        + np.square(col - y0) / (2 * np.square(sigma_y))))

    image_psf, _ = ArrayPSFBuilder(psf_size).build(input_filepaths, hdu_choice=1, star_masks=masks)
    coords = calculate_covering(image_shape, psf_size)
    return ArrayPSFTransform.construct(image_psf, target.as_array_psf(coords, psf_size), alpha, epsilon)


@punch_flow
def level1_early_core_flow(  # noqa: C901
    input_data: list[str] | list[PUNCHCube],
    gain_bottom: float = 4.9,
    gain_top: float = 4.9,
    dark_level: float = 55.81,
    read_noise_level: float = 17,
    bitrate_signal: int = 16,
    quartic_coefficient_path: str | pathlib.Path | DataLoader | None = None,
    despike_neighbors: list[str] | list[PUNCHCube] | None = None,
    exposure_time: float = 49 * 1000,
    readout_line_time: float = 163/2148,
    reset_line_time: float = 163/2148,
    vignetting_function_path: str | DataLoader | None = None,
    second_vignetting_function_path: str | DataLoader | None = None,
    deficient_pixel_map_path: str | None = None,
    deficient_pixel_method: str = "median",
    deficient_pixel_required_good_count: int = 3,
    deficient_pixel_max_window_size: int = 10,
    do_align: bool = True,
    distortion_path: str | None = None,
    psf_model_path: str | DataLoader | None = None,
    dynamic_psf_target_path: str | DataLoader | None = None,
    max_workers: int | None = None,
    n_alignment_workers: int | None = None,
    n_alignment_iterations: int = 50,
    alignment_source_root: str | None = None,
    output_filename: list[str] | None = None,
    mask_path: str | None = None,
) -> list[PUNCHCube]:
    """Core flow for level 1, doing preliminary stray light subtraction."""
    logger = get_logger()

    logger.info("beginning level 1 early core flow")

    output_data = []
    for i, this_data in enumerate(input_data):
        l0_data = load_image_task(this_data) if isinstance(this_data, str) else this_data
        data = l0_data

        if alignment_source_root is not None:
            if not isinstance(this_data, str):
                raise ValueError("alignment_source_root requires the flow to have file path inputs, not NDCube inputs")
            # We have a full path to the L0 file we're processing. We need to work out the root_directory portion and
            # replace it with the alignment_source_root (as the source files for the alignment data might not be in
            # the same directory tree as the L0s). Then the latter portion has to be modified to point to the aligned
            # X file. This is all a little hacky but it works.
            # The '/0/' part of the file path is the end of the root directory portion
            j = this_data.index("/0/")
            typecode = l0_data.meta["TYPECODE"].value
            # Generate the latter portion of the file path by replacing the L0 markers and the typecode
            alignment_source = "1" + this_data[j+2:].replace("L0", "L1").replace(typecode, "X" + typecode[1])
            # Add alignment_source_root
            alignment_source = os.path.join(alignment_source_root, alignment_source)
            if not os.path.exists(alignment_source):
                logger.warning(f"Alignment source file {alignment_source} not found")
                alignment_source = None
        else:
            alignment_source = None

        if data.meta["ISSQRT"].value:
            data = decode_sqrt_data(data)

        if l0_data.meta["BADPKTS"].value:
            data.meta.history.add_now("LEVEL1", "Image has bad packets; saturated pixels not filled")
            logger.info("Bad packets---not filling saturated pixels")
            saturated_pixels = None
        else:
            saturated_pixels = data.data >= data.meta["DSATVAL"].value
        data = update_initial_uncertainty_task(data,
                                               dark_level=dark_level,
                                               gain_bottom=gain_bottom,
                                               gain_top=gain_top,
                                               read_noise_level=read_noise_level,
                                               bitrate_signal=bitrate_signal,
                                               saturated_pixels=saturated_pixels,
                                               )
        if l0_data.meta["BADPKTS"].value:
            data.meta.history.add_now("LEVEL1-despike", "Image has bad packets; no despiking applied")
            logger.info("Bad packets---despiking skipped")
        else:
            data = despike_polseq_task(data,
                                       despike_neighbors,
                                       max_workers=max_workers)

        data = perform_quartic_fit_task(data, quartic_coefficient_path)

        if data.meta["OBSCODE"].value == "4":
            scaling = {"gain_bottom": data.meta["GAINBTM"].value * u.photon / u.DN,
                       "gain_top": data.meta["GAINTOP"].value * u.photon / u.DN,
                       "wavelength": 530. * u.nm,
                       "exposure": data.meta["EXPTIME"].value * u.s,
                       "aperture": 49.57 * u.mm ** 2}
        else:
            scaling = {"gain_bottom": data.meta["GAINBTM"].value * u.photon / u.DN,
                       "gain_top": data.meta["GAINTOP"].value * u.photon / u.DN,
                       "wavelength": 530. * u.nm,
                       "exposure": data.meta["EXPTIME"].value * u.s,
                       "aperture": 34 * u.mm ** 2}
        scaling["pixel_scale"] = calculate_image_pixel_area(data.wcs, data.data.shape).to(u.sr) / u.pixel

        dsatval_msb = np.clip(dn_to_msb(np.zeros_like(data.data)+data.meta["DSATVAL"].value,
                                        data.wcs, **scaling), a_min=0, a_max=None)
        data.meta["DSATVAL"] = np.nanmin(dsatval_msb)

        data.data[:, :] = np.clip(dn_to_msb(data.data[:, :], data.wcs, **scaling), a_min=0, a_max=None)
        data.uncertainty.array[:, :] = dn_to_msb(data.uncertainty.array[:, :], data.wcs, **scaling)

        if l0_data.meta["BADPKTS"].value:
            data.meta.history.add_now("LEVEL1-destreak", "Image has bad packets; no destreaking applied")
            logger.info("Bad packets---destreaking skipped")
        else:
            data = destreak_task(data,
                                 exposure_time=exposure_time,
                                 reset_line_time=reset_line_time,
                                 readout_line_time=readout_line_time,
                                 max_workers=max_workers)
        data = correct_vignetting_task(data, vignetting_function_path, second_vignetting_function_path,
                                       allow_extrapolation=False)
        data = remove_deficient_pixels_task(data,
                                            deficient_pixel_map_path,
                                            required_good_count=deficient_pixel_required_good_count,
                                            max_window_size=deficient_pixel_max_window_size,
                                            method=deficient_pixel_method)

        if mask_path:
            mask = load_mask_file(mask_path)
            data.data[~mask] = 0
            data.uncertainty.array[~mask] = np.inf
            data.mask[~mask] = 1
        else:
            mask = None

        data = correct_static_psf_task(data, psf_model_path, max_workers=max_workers)
        data = correct_dynamic_psf_task(data, dynamic_psf_target_path)
        if do_align:
            if data.meta["BADPKTS"].value:
                data.meta.history.add_now("LEVEL1-align", "Image has bad packets; no alignment applied")
                logger.info("Bad packets---alignment skipped")
            elif alignment_source is not None:
                data.meta.history.add_now("LEVEL1-align", "Image alignment copied from " + alignment_source)
                source = load_image_task(alignment_source)
                data = data.replace(wcs=source.wcs, celestial_wcs=source.celestial_wcs)
            else:
                data = align_task(data, distortion_path, max_workers=n_alignment_workers or max_workers,
                                  n_rounds=n_alignment_iterations)

        if mask is not None:
            data.data[~mask] = 0
            data.uncertainty.array[~mask] = np.inf

        # Repackage data with proper metadata
        product_code = data.meta["TYPECODE"].value + data.meta["OBSCODE"].value
        product_code = "X" + product_code[1:]
        new_meta = NormalizedMetadata.load_template(product_code, "1")
        new_meta["TITLE"] = new_meta["TITLE"].value + " with Stray Light"
        # copy over the existing values
        for key in data.meta.keys(): # noqa: SIM118
            if key in KEYS_TO_NOT_COPY:
                continue
            if key in new_meta.keys(): # noqa: SIM118
                new_meta[key] = data.meta[key].value
        new_meta.history = data.meta.history
        new_meta["DATE-OBS"] = data.meta["DATE-OBS"].value
        new_meta["DATE"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

        if isinstance(vignetting_function_path, DataLoader):
            vignetting_function_path = vignetting_function_path.src_repr()
        new_meta["CALVI"] = os.path.basename(vignetting_function_path) if vignetting_function_path else ""

        if isinstance(second_vignetting_function_path, DataLoader):
            second_vignetting_function_path = second_vignetting_function_path.src_repr()
        new_meta["CALVI2"] = (os.path.basename(second_vignetting_function_path)
                              if second_vignetting_function_path else "")

        if isinstance(quartic_coefficient_path, DataLoader):
            quartic_coefficient_path = quartic_coefficient_path.src_repr()
        new_meta["CALCF"] = os.path.basename(quartic_coefficient_path) if quartic_coefficient_path else ""

        if isinstance(psf_model_path, DataLoader):
            psf_model_path = psf_model_path.src_repr()
        new_meta["CALPSF"] = os.path.basename(psf_model_path) if psf_model_path else ""

        if isinstance(dynamic_psf_target_path, DataLoader):
            dynamic_psf_target_path = dynamic_psf_target_path.src_repr()
        new_meta["CALDPSF"] = os.path.basename(dynamic_psf_target_path) if dynamic_psf_target_path else ""

        new_meta["FILEVRSN"] = data.meta["FILEVRSN"].value

        _, _, _, _, moondist, xpix, ypix = check_moon_in_fov(
            data.meta["DATE-OBS"].value, wcs=data.wcs, image_shape=data.data.shape)
        new_meta["MOONDIST"] = moondist[0]
        new_meta["MOON_X"] = xpix[0]
        new_meta["MOON_Y"] = ypix[0]

        filename = data.meta.get("FILENAME")
        if filename:
            new_meta.provenance = [filename]

        data = data.replace(meta=new_meta)

        if output_filename is not None and i < len(output_filename) and output_filename[i] is not None:
            output_image_task(data, output_filename[i])

        output_data.append(data)

    logger.info("ending level 1 early core flow")
    return output_data


@punch_flow
def level1_middle_core_flow(
    input_data: list[str] | list[PUNCHCube],
    dynamic_stray_light_before_path: str | DataLoader | None = None,
    dynamic_stray_light_after_path: str | DataLoader | None = None,
    output_filename: list[str] | None = None,
) -> list[PUNCHCube]:
    """Core flow for level 1, applying WFI dynamic stray light subtraction."""
    logger = get_logger()

    logger.info("beginning level 1 middle core flow")

    output_data = []
    for i, this_data in enumerate(input_data):
        data = load_image_task(this_data) if isinstance(this_data, str) else this_data
        remove_dynamic_stray_light_task(data, dynamic_stray_light_before_path, dynamic_stray_light_after_path)

        # Repackage data with proper metadata
        product_code = data.meta["TYPECODE"].value + data.meta["OBSCODE"].value
        product_code = "Y" + product_code[1:]
        new_meta = NormalizedMetadata.load_template(product_code, "1")
        # copy over the existing values
        for key in data.meta.keys():  # noqa: SIM118
            if key in KEYS_TO_NOT_COPY:
                continue
            if key in new_meta.keys():  # noqa: SIM118
                new_meta[key] = data.meta[key].value
        new_meta.history = data.meta.history
        new_meta["DATE-OBS"] = data.meta["DATE-OBS"].value
        new_meta["DATE"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

        if isinstance(dynamic_stray_light_before_path, DataLoader):
            dynamic_stray_light_before_path = dynamic_stray_light_before_path.src_repr()
        if isinstance(dynamic_stray_light_after_path, DataLoader):
            dynamic_stray_light_after_path = dynamic_stray_light_after_path.src_repr()
        new_meta["CALDSL0"] = (os.path.basename(dynamic_stray_light_before_path)
                               if dynamic_stray_light_before_path else "")
        new_meta["CALDSL1"] = (os.path.basename(dynamic_stray_light_after_path)
                               if dynamic_stray_light_after_path else "")

        new_meta["FILEVRSN"] = data.meta["FILEVRSN"].value

        data = data.replace(meta=new_meta)

        if output_filename is not None and i < len(output_filename) and output_filename[i] is not None:
            output_image_task(data, output_filename[i])

        output_data.append(data)
    logger.info("ending level 1 middle core flow")
    return output_data


@punch_flow
def level1_late_core_flow(
    input_data: list[str] | list[PUNCHCube],
    stray_light_before_path: str | DataLoader | None = None,
    stray_light_after_path: str | DataLoader | None = None,
    mask_path: str | None = None,
    output_as_Q_file: bool = False, # noqa: N803
    output_filename: list[str] | None = None,
) -> list[PUNCHCube]:
    """Core flow for level 1, applying final stray light subtraction."""
    logger = get_logger()

    logger.info("beginning level 1 late core flow")

    output_data = []
    for i, this_data in enumerate(input_data):
        data = load_image_task(this_data) if isinstance(this_data, str) else this_data
        data = remove_stray_light_task(data, stray_light_before_path, stray_light_after_path)

        if mask_path:
            mask = load_mask_file(mask_path)
            data.data[~mask] = 0
            data.uncertainty.array[~mask] = np.inf

        # Repackage data with proper metadata
        product_code = data.meta["TYPECODE"].value + data.meta["OBSCODE"].value
        if output_as_Q_file:
            product_code = "Q" + product_code[1:]
        else:
            product_code = ("C" if product_code[1] == "R" else "P") + product_code[1:]
        new_meta = NormalizedMetadata.load_template(product_code, "1")
        # copy over the existing values
        for key in data.meta.keys():  # noqa: SIM118
            if key in KEYS_TO_NOT_COPY:
                continue
            if key in new_meta.keys():  # noqa: SIM118
                new_meta[key] = data.meta[key].value
        new_meta.history = data.meta.history
        new_meta["DATE-OBS"] = data.meta["DATE-OBS"].value
        new_meta["DATE"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

        if isinstance(stray_light_before_path, DataLoader):
            stray_light_before_path = stray_light_before_path.src_repr()
        if isinstance(stray_light_after_path, DataLoader):
            stray_light_after_path = stray_light_after_path.src_repr()
        new_meta["CALSL0"] = os.path.basename(stray_light_before_path) if stray_light_before_path else ""
        new_meta["CALSL1"] = os.path.basename(stray_light_after_path) if stray_light_after_path else ""

        new_meta["FILEVRSN"] = data.meta["FILEVRSN"].value

        data = data.replace(meta=new_meta)

        if output_filename is not None and i < len(output_filename) and output_filename[i] is not None:
            output_image_task(data, output_filename[i])

        output_data.append(data)
    logger.info("ending level 1 late core flow")
    return output_data

@punch_flow
def level1_nfi_core_flow(input_data: list[str | PUNCHCube],*args:tuple,**kwargs:dict) -> list[PUNCHCube]:
    """
    Remove dynamic stray light from NFI images.

    Parameters
    ----------
    input_data : list[str | PUNCHCube]
        Input NFI images
    *args : tuple
        Arguments to pass to remove_nfi_stray_light
    **kwargs : dict
        Keyword arguments to remove_nfi_stray_light

    Returns
    -------
    output_data : list[PUNCHCube]
        The processed images.

    """
    logger = get_logger()

    logger.info("beginning level 1 NFI core flow")

    output_data = []

    for this_data in input_data:
        this_data = load_image_task(this_data) if isinstance(this_data, str) else this_data # noqa: PLW2901
        this_data = remove_nfi_stray_light(this_data, *args,**kwargs) # noqa: PLW2901

        # Repackage data with proper metadata
        product_code = "Z" + this_data.meta["TYPECODE"].value[1:] + this_data.meta["OBSCODE"].value
        new_meta = NormalizedMetadata.load_template(product_code, "1")
        # copy over the existing values
        for key in this_data.meta.keys():  # noqa: SIM118
            if key in KEYS_TO_NOT_COPY:
                continue
            if key in new_meta.keys():  # noqa: SIM118
                new_meta[key] = this_data.meta[key].value
        new_meta.history = this_data.meta.history
        new_meta["DATE"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        new_meta["FILEVRSN"] = this_data.meta["FILEVRSN"].value

        this_data = this_data.replace(meta=new_meta) # noqa: PLW2901

        output_data.append(this_data)

    logger.info("ending level 1 NFI core flow")

    return output_data
