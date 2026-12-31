from datetime import UTC, datetime

import pytest
from prefect.logging import disable_run_logger
from pytest_mock_resources import create_mysql_fixture

from punchbowl.auto.control.db import Base, File, Flow, Quicklook
from punchbowl.auto.flows.quicklook import (
    generate_quicklook_mzp,
    generate_quicklook_tbpb,
    generate_quicklook_unpolarized,
    visualize_query_ready_files,
)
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


def test_visualize_query_ready_files(db):
    with disable_run_logger():
        files, codes, tasks = visualize_query_ready_files.fn(
            db, pipeline_config,
            reference_time=datetime(2026, 1, 2, 12, tzinfo=UTC))

    assert codes == ["L3_CAM"]
    assert len(files[0]) == 3
    assert tasks[0]["make_image"]
    assert tasks[0]["make_movie"]


def test_visualize_query_ready_files_skip(db):
    # The previous test "made" those quicklook files...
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
    generate_quicklook_unpolarized(cube, file_list=[],
                                   make_image=True, make_movie=False,
                                   output_quicklook_dir=str(tmp_path),
                                   framerate=10, ffmpeg_command="ffmpeg")

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()


def test_quicklook_tbpb(sample_ndcube, tmp_path):
    cube = sample_ndcube(shape=(2, 10, 10), code="PAM", level="3")
    generate_quicklook_tbpb(cube, file_list=[],
                                   make_image=True, make_movie=False,
                                   output_quicklook_dir=str(tmp_path),
                                   framerate=10, ffmpeg_command="ffmpeg")

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()


def test_quicklook_mzp(sample_ndcube, tmp_path):
    cube = sample_ndcube(shape=(3, 10, 10), code="PIM", level="3")
    generate_quicklook_mzp(cube, file_list=[],
                                   make_image=True, make_movie=False,
                                   output_quicklook_dir=str(tmp_path),
                                   framerate=10, ffmpeg_command="ffmpeg")

    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_M_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_Z_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
    assert (tmp_path / f"PUNCH_{cube.meta['TYPECODE'].value}{cube.meta['OBSCODE'].value}_P_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta['FILEVRSN'].value}_thumbnail.jpg").exists()
