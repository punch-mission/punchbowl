import os
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS
from remove_starfield import ImageHolder

from punchbowl.data import punch_io
from punchbowl.data.punch_io import write_ndcube_to_fits
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.tests.test_punch_io import sample_ndcube
from punchbowl.exceptions import InvalidDataError
from punchbowl.level3.polarization import convert_polarization
from punchbowl.level3.stellar import (
    PUNCHImageProcessor,
    determine_wcs,
    generate_starfield_background,
    load_wcs,
    polarize_celestial_to_solar,
    polarize_solar_to_celestial,
)

TESTDATA_DIR = os.path.dirname(__file__)
TEST_FILE = TESTDATA_DIR + '/data/downsampled_L2_PTM.fits'

SAMPLE_FITS_PATH_VALID = Path(TESTDATA_DIR).parent.parent / "data" / "tests" / "test_data_valid.fits"
SAMPLE_FITS_PATH_CORRUPTED = Path(TESTDATA_DIR).parent.parent / "data" / "tests" / "test_data_corrupted.fits"


def test_solar_celestial():
    data_cube = punch_io.load_ndcube_from_fits(TEST_FILE, include_provenance=False)
    data_cel = polarize_solar_to_celestial(data_cube)
    data_solar = polarize_celestial_to_solar(data_cel)

    assert isinstance(data_cel, PUNCHCube)
    assert isinstance(data_solar, PUNCHCube)
    assert np.allclose(data_solar.data, data_cube.data, atol=1e-30)
    assert data_cel.data.shape == data_cube.data.shape
    assert not np.shares_memory(data_cube.data, data_cel.data)
    assert not np.shares_memory(data_solar.data, data_cel.data)


def test_load_wcs_valid():
        wcs = load_wcs(SAMPLE_FITS_PATH_VALID)
        assert isinstance(wcs, WCS)


def test_load_wcs_corrupted():
        wcs = load_wcs(SAMPLE_FITS_PATH_CORRUPTED)
        assert wcs is None


def test_determine_wcs_corrupted():
        wcs = determine_wcs([SAMPLE_FITS_PATH_CORRUPTED, SAMPLE_FITS_PATH_VALID, SAMPLE_FITS_PATH_CORRUPTED, SAMPLE_FITS_PATH_VALID], map_scale=0.1)
        assert isinstance(wcs, WCS)


def test_PUNCHImageProcessor_valid():
    processor = PUNCHImageProcessor()
    data = processor.load_image(filename=SAMPLE_FITS_PATH_VALID)
    assert isinstance(data, ImageHolder)


def test_PUNCHImageProcessor_corrupted():
    processor = PUNCHImageProcessor()
    data = processor.load_image(filename=SAMPLE_FITS_PATH_CORRUPTED)
    assert data is None


def test_generate_starfield_background_clear():
    filenames = [SAMPLE_FITS_PATH_CORRUPTED, SAMPLE_FITS_PATH_VALID, SAMPLE_FITS_PATH_CORRUPTED, SAMPLE_FITS_PATH_VALID]
    starfield_model = generate_starfield_background.fn(filenames=filenames,
                                                       map_scale = 0.1,
                                                       target_mem_usage=1,
                                                       n_procs=1)[0]
    assert isinstance(starfield_model, PUNCHCube)
    assert starfield_model.data.ndim == 2


def test_generate_starfield_background_polarized(sample_ndcube, tmpdir):
    cube = sample_ndcube((3,256,256), code="PIM", level="3")
    outpath = os.path.join(tmpdir, "sample_PIM.fits")
    write_ndcube_to_fits(cube, filename=outpath, overwrite=True, write_hash=False)
    starfield_model = generate_starfield_background.fn(filenames=[outpath, outpath, outpath],
                                                       map_scale = 0.1,
                                                       target_mem_usage=1,
                                                       n_procs=1,
                                                       is_polarized=True)[0]
    assert isinstance(starfield_model, PUNCHCube)
    assert starfield_model.data.ndim == 3


def test_solar_celestial_metadata_handling(sample_ndcube):
    cube = sample_ndcube((3,64,64), code="PIM", level="3")

    metakeys_orig = set(cube.meta.keys())

    for key in metakeys_orig:
        if cube.meta[key].datatype is float:
            cube.meta[key] = 42.
        elif cube.meta[key].datatype is int:
            cube.meta[key] = 42
        elif cube.meta[key].datatype is str:
            cube.meta[key] = "42"
        else:
            cube.meta[key] = None

    cube_celestial = polarize_solar_to_celestial(cube)
    cube_solar = polarize_celestial_to_solar(cube_celestial)

    metakeys_original = set(cube.meta.keys())
    metakeys_celestial = set(cube_celestial.meta.keys())
    metakeys_solar = set(cube_solar.meta.keys())

    assert metakeys_celestial == metakeys_solar == metakeys_original

    for metakey in metakeys_solar & metakeys_celestial & metakeys_original:
        assert cube_celestial.meta[metakey].value == cube_solar.meta[metakey].value == cube.meta[metakey].value


def test_mzp_tbpb_metadata_handling(sample_ndcube):
    cube_mzp = sample_ndcube((3,64,64), code="PIM", level="3")

    metakeys_mzp = set(cube_mzp.meta.keys())

    for key in metakeys_mzp:
        if cube_mzp.meta[key].datatype is float:
            cube_mzp.meta[key] = 42.
        elif cube_mzp.meta[key].datatype is int:
            cube_mzp.meta[key] = 42
        elif cube_mzp.meta[key].datatype is str:
            cube_mzp.meta[key] = "42"
        else:
            cube_mzp.meta[key] = None

    cube_tbpb = convert_polarization(cube_mzp)

    metakeys_mzp = set(cube_mzp.meta.keys())
    metakeys_tbpb = set(cube_tbpb.meta.keys())

    metakeys_updated = {"OBS-MODE", "OBSLAYR1", "OBSLAYR2", "OBSLAYR3"}

    assert metakeys_mzp == metakeys_tbpb

    for metakey in (metakeys_mzp & metakeys_tbpb) - metakeys_updated:
        assert cube_mzp.meta[metakey].value == cube_tbpb.meta[metakey].value
