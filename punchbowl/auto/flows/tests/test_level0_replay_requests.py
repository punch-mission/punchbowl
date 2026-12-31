from types import SimpleNamespace
from datetime import UTC, datetime

import pytest

import punchbowl.auto.flows.level0 as level0


# Fake db query setup
class FakeQuery:

    def __init__(self, rows):
        self.rows = rows

    def where(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def all(self):
        return self.rows


class FakeSession:

    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def query(self, model):
        return FakeQuery(self.rows)

    def close(self):
        self.closed = True


def packet(
    spacecraft_id,
    flash_block,
    last_skip_reason,
    timestamp=None,
):

    return SimpleNamespace(
        spacecraft_id=spacecraft_id,
        flash_block=flash_block,
        ccsds_sequence_count=flash_block,
        timestamp=timestamp or datetime(2025, 1, 1, tzinfo=UTC),
        last_skip_reason=last_skip_reason,
    )

# Fixtures
@pytest.fixture
def date_range():
    return (
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 2, tzinfo=UTC),
    )

@pytest.fixture
def spacecraft_ids(monkeypatch):
    # static spacecraft id mapping for these tests
    monkeypatch.setattr(
        level0,
        "SPACECRAFT_ID_HEX",
        {
            0x2F: "NFI00",
            0x10: "WFI01",
        },
    )

# Tests
def test_generates_request_for_contiguous_failure_sequence(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x2F, 100, "Waiting for replay"),
        packet(0x2F, 101, "Waiting for replay"),
        packet(0x2F, 102, None),
    ]

    session = FakeSession(rows)

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=session,
    )

    output_files = list(tmp_path.glob("*_ReplayRequest.txt"))

    assert len(output_files) == 1
    assert output_files[0].name.startswith("NFI00_")

    assert output_files[0].read_text() == (
        "start mops_fsw_start_fast_replay(xfi,100,2)\n"
    )

def test_generates_request_for_jpegls_decode_failure(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(
            0x2F,
            200,
            "Image decoding failed charls_jpegls_decoder: invalid stream",
        ),
        packet(
            0x2F,
            201,
            "Image decoding failed charls_jpegls_decoder: invalid stream",
        ),
        packet(0x2F, 202, None),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    output_files = list(tmp_path.glob("*_ReplayRequest.txt"))

    assert len(output_files) == 1
    assert output_files[0].read_text() == (
        "start mops_fsw_start_fast_replay(xfi,200,2)\n"
    )

def test_closes_replay_sequence_at_end_of_input(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x2F, 300, None),
        packet(0x2F, 301, "Waiting for replay"),
        packet(0x2F, 302, "Waiting for replay"),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    output_files = list(tmp_path.glob("*_ReplayRequest.txt"))

    assert len(output_files) == 1
    assert output_files[0].read_text() == (
        "start mops_fsw_start_fast_replay(xfi,301,2)\n"
    )

def test_ignores_non_replay_failures(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x2F, 500, "Packets are out of order"),
        packet(0x2F, 501, "Could not make metadata and write image"),
        packet(0x2F, 502, "PFW was stale so wait to make the image."),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    assert list(tmp_path.iterdir()) == []

def test_generates_separate_files_for_each_spacecraft(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x2F, 100, "Waiting for replay"),
        packet(0x2F, 101, None),

        packet(0x10, 500, "Waiting for replay"),
        packet(0x10, 501, "Waiting for replay"),
        packet(0x10, 502, None),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    output_files = list(tmp_path.glob("*_ReplayRequest.txt"))

    assert len(output_files) == 2

    output_by_name = {
        file.name.split("_")[0]: file.read_text()
        for file in output_files
    }

    assert output_by_name["NFI00"] == (
        "start mops_fsw_start_fast_replay(xfi,100,1)\n"
    )

    assert output_by_name["WFI01"] == (
        "start mops_fsw_start_fast_replay(xfi,500,2)\n"
    )

def test_ignores_unknown_spacecraft(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x99, 600, "Waiting for replay"),
        packet(0x99, 601, None),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    assert list(tmp_path.iterdir()) == []

def test_empty_query_creates_no_files(
    tmp_path,
    date_range,
):
    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession([]),
    )

    assert list(tmp_path.iterdir()) == []

def test_does_not_close_supplied_session(
    tmp_path,
    date_range,
):
    session = FakeSession([])

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=session,
    )

    assert session.closed is False

def test_writes_file_inside_output_directory(
    tmp_path,
    date_range,
    spacecraft_ids,
):
    rows = [
        packet(0x2F, 700, "Waiting for replay"),
    ]

    level0.generate_replay_requests(
        start_date=date_range[0],
        end_date=date_range[1],
        output_directory=str(tmp_path),
        session=FakeSession(rows),
    )

    files_in_output_directory = list(tmp_path.glob("*_ReplayRequest.txt"))

    assert len(files_in_output_directory) == 1

@pytest.mark.parametrize(
    ("start_block", "end_block", "expected"),
    [
        # Non-wrapping sequences
        (2048, 2048, 1),
        (2048, 2049, 2),
        (2048, 2050, 3),
        (2050, 2050, 1),

        # Sequence ending at the maximum block
        (24573, 24575, 3),

        # Sequences crossing the wrap boundary
        (24575, 2048, 2),
        (24574, 2048, 3),
        (24574, 2049, 4),

        # Entire circular range
        (2048, 24575, 22528),
    ],
)
def test_calculate_flash_blocks_needed(
        start_block,
        end_block,
        expected
):
    assert (
        level0.calculate_flash_blocks_needed(start_block, end_block)
        == expected
    )
