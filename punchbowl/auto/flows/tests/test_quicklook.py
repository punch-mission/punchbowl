import json
from datetime import UTC, datetime

import pytest
from prefect.logging import disable_run_logger
from prefect.testing.utilities import prefect_test_harness
from pytest_mock_resources import create_mysql_fixture

from punchbowl.auto.control.db import Base, File, Flow, Quicklook
from punchbowl.auto.flows import quicklook as ql
from punchbowl.auto.flows.quicklook import (
    generate_quicklook_mzp,
    generate_quicklook_tbpb,
    generate_quicklook_unpolarized,
    visualize_query_ready_files,
)
from punchbowl.data.punch_io import write_ndcube_to_fits
from punchbowl.data.tests.test_punch_io import sample_ndcube

pipeline_config = {"flows": {"quicklook": {
    "expected_files": {"L3_CAM": 3,
                       "L3_PAM": 3,
                       "L3_CTM": 3,
                       "L3_PTM": 3,
                       "LQ_QAM": 3,
                       "LQ_QNN": 3},
    "max_wait_days": 0,
    "flows_max": 1,
    "start_time": "2026-01-01T00:00:00+00:00",
    "priority": {"initial": 1},
    "options": {},
}}}


def session_fn(session):
    cam1 = File(level="3",
                file_type="CA",
                observatory="M",
                state="progressed",
                file_version="none",
                software_version="none",
                polarization="R",
                date_created=datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC),
                date_obs=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC))

    cam2 = File(level="3",
                file_type="CA",
                observatory="M",
                state="progressed",
                file_version="none",
                software_version="none",
                polarization="R",
                date_created=datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC),
                date_obs=datetime(2026, 1, 1, 12, 32, 0, tzinfo=UTC))

    cam3 = File(level="3",
                file_type="CA",
                observatory="M",
                state="progressed",
                file_version="none",
                software_version="none",
                polarization="R",
                date_created=datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC),
                date_obs=datetime(2026, 1, 1, 13, 4, 0, tzinfo=UTC))

    quicklook1 = Quicklook(day=datetime(2026, 1, 1, tzinfo=UTC),
                           level = "3",
                           code="CAM",
                           image_made=False,
                           movie_made=False)

    quicklook2 = Quicklook(day=datetime(2026, 1, 2, tzinfo=UTC),
                           level = "3",
                           code="CAM",
                           image_made=True,
                           movie_made=True)

    session.add(cam1)
    session.add(cam2)
    session.add(cam3)
    session.add(quicklook1)
    session.add(quicklook2)


db = create_mysql_fixture(Base, session_fn, session=True)


def test_quicklook_scheduler_flow(db, monkeypatch):
    monkeypatch.setattr(ql, "load_pipeline_configuration", lambda path: pipeline_config)

    with prefect_test_harness(), disable_run_logger():
        ql.quicklook_scheduler_flow(
            session=db,
            reference_time=datetime(2026, 1, 2, 12, tzinfo=UTC))

    flow = db.query(Flow).one()
    call_data = json.loads(flow.call_data)

    assert flow.state == "planned"
    assert call_data["product_code"] == "L3_CAM"
    assert len(call_data["file_list"]) == 3
    assert call_data["make_image"]
    assert call_data["make_movie"]


def test_visualize_query_ready_files_skip(db):
    # Think of the previous test having "made" those quicklook files...
    quicklook = db.query(Quicklook).filter(
        Quicklook.day == datetime(2026, 1, 1, tzinfo=UTC)).one()
    quicklook.image_made = True
    quicklook.movie_made = True
    db.commit()
    with disable_run_logger():
        files, codes, tasks = visualize_query_ready_files.fn(
            db, pipeline_config,
            reference_time=datetime(2026, 1, 3, 12, tzinfo=UTC))

    assert tasks == []


def test_quicklook_unpolarized(sample_ndcube, tmp_path):
    cube = sample_ndcube(shape=(10, 10), code="CAM", level="3")
    path_out = str(tmp_path / "test.fits")
    write_ndcube_to_fits(cube, path_out, write_hash=False)

    generate_quicklook_unpolarized(cube, file_list=[path_out, path_out, path_out],
                                   make_image=True, make_movie=True,
                                   output_quicklook_dir=str(tmp_path),
                                   framerate=10, ffmpeg_command="ffmpeg", n_threads=1)

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()


def test_quicklook_tbpb(sample_ndcube, tmp_path):
    cube = sample_ndcube(shape=(2, 10, 10), code="PAM", level="3")
    path_out = str(tmp_path / "test.fits")
    write_ndcube_to_fits(cube, path_out, write_hash=False)
    generate_quicklook_tbpb(cube, file_list=[path_out, path_out, path_out],
                            make_image=True, make_movie=True,
                            output_quicklook_dir=str(tmp_path),
                            framerate=10, ffmpeg_command="ffmpeg", n_threads=1)

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()


def test_quicklook_mzp(sample_ndcube, tmp_path):
    cube = sample_ndcube(shape=(3, 10, 10), code="PIM", level="3")
    path_out = str(tmp_path / "test.fits")
    write_ndcube_to_fits(cube, path_out, write_hash=False)
    generate_quicklook_mzp(cube, file_list=[path_out, path_out, path_out],
                           make_image=True, make_movie=True,
                           output_quicklook_dir=str(tmp_path),
                           framerate=10, ffmpeg_command="ffmpeg", n_threads=1)

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.mp4").exists()
