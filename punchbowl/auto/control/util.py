import os
import re
import socket
from math import inf
from pathlib import Path
from datetime import UTC, datetime
from itertools import islice

import yaml
from astropy.io import fits
from prefect.utilities.asyncutils import run_coro_as_sync
from prefect.variables import Variable
from prefect_sqlalchemy import SqlAlchemyConnector
from sqlalchemy import or_
from sqlalchemy.orm import Session
from yaml.loader import FullLoader

from punchbowl.auto.control.db import File
from punchbowl.data import get_base_file_name, write_ndcube_to_fits, write_ndcube_to_quicklook
from punchbowl.data.punch_io import _make_provenance_hdu
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.visualize import load_quicklook_scaling
from punchbowl.prefect import get_logger


def get_database_session(get_engine=False,
                         engine_kwargs={},
                         session_kwargs={},
                         credential_name: str = None):
    """Sets up a session to connect to the MariaDB punchpipe database

    Parameters
    ----------
    get_engine : bool
        if true returns engine as second parameter
    engine_kwargs : dict
        kwargs for the SqlAlchemy engine creation
    session_kwargs : dict
        kwargs for the SqlAlchemy session creation
    credential_name : str
        keyword for the credential block name in Prefect

    Returns
    -------
    session or (session, engine) tuple depending on ``get_engine``
    """
    if credential_name is None:
        credential_name = load_pipeline_configuration().get('credential_name', "mariadb_creds")

    credentials = SqlAlchemyConnector.load(credential_name, _sync=True)
    engine = credentials.get_engine(**engine_kwargs)
    session = Session(engine, **session_kwargs)

    if get_engine:
        return session, engine
    return session


def update_file_state(session, file_id, new_state):
    session.query(File).where(File.file_id == file_id).update({"state": new_state})
    session.commit()


def load_pipeline_configuration(path: str = None, raw: bool = False) -> dict:
    """
    Load the pipeline configuration from file.

    Parameters
    ----------
    path : str | None
        The path to the YAML file. If None, the path is pulled from Prefect
    raw : bool
        By default, keys of the format "{key name}-{this server's host name}" are converted to "{key name}",
        to allow for server-specific values. If raw is set to True, this conversion is skipped.

    Returns
    -------
    pipeline_config : dict
        The loaded configuration.

    """
    if path is None:
        path = Variable.get(f"punchpipe_config-{get_hostname()}", None)
        if path is None:
            path = Variable.get("punchpipe_config", "punchpipe_config.yaml")
    if not isinstance(path, (str, Path)):
        path = run_coro_as_sync(path)
    with open(path) as f:
        config = yaml.load(f, Loader=FullLoader)

    for included_path in config.pop("includes", []):
        if included_path.startswith('optional:'):
            optional = True
            included_path = included_path[len('optional:'):]
        else:
            optional = False
        if not os.path.isabs(included_path):
            # If the path isn't absolute, assume it's relative to the location of the main config file path
            included_path = os.path.join(os.path.dirname(os.path.abspath(path)), included_path)
        if optional and not os.path.exists(included_path):
            continue
        with open(included_path) as f:
            sub_config = yaml.load(f, Loader=FullLoader)
        config = _merge_dict(config, sub_config)

    if not raw:
        hostify_config(config)
    # TODO: add validation
    return config


def _merge_dict(main_dict: dict, other_dict: dict) -> dict:
    """
    Merge a dictionary recursively.

    Key-value pairs are copied from `other_dict` into `main_dict`. If a key exists in both, and if it corresponds to a
    dictionary in both, this function is called on that pair of dictionaries to merge them, and the merged dictionary
    goes into `main_dict`.

    Parameters
    ----------
    main_dict : dict
        The dict to merge values into
    other_dict : dict
        The dict to merge values from

    Returns
    -------
    dict
        The merged dictionary
    """
    for k, v in other_dict.items():
        if isinstance(v, dict) and k in main_dict and isinstance(main_dict[k], dict):
            main_dict[k] = _merge_dict(main_dict[k], v)
        else:
            main_dict[k] = v
    return main_dict



def hostify_config(config):
    tag = '-' + socket.gethostname().split(".")[0]
    for key in list(config.keys()):
        if isinstance(config[key], dict):
            hostify_config(config[key])
        if isinstance(key, str) and key.endswith(tag):
            new_key = key.replace(tag, '')
            config[new_key] = config[key]
            del config[key]


def write_file(data: PUNCHCube, corresponding_file_db_entry, pipeline_config) -> None:
    output_filename = os.path.join(
        corresponding_file_db_entry.directory(pipeline_config["root"]), corresponding_file_db_entry.filename(),
    )
    output_dir = os.path.dirname(output_filename)
    os.makedirs(output_dir, exist_ok=True)
    write_ndcube_to_fits(data,
                         output_filename,
                         write_hash=pipeline_config.get("write_sha_files", True))

    if old_version_pattern := pipeline_config.get('old_fileversion_to_filter_in_meta', None):
        replace_file_version_in_metadata(output_filename, old_version_pattern, pipeline_config['file_version'])

    if (pipeline_config.get('write_quicklooks', True)
            and corresponding_file_db_entry.file_type[0] not in ('S', 'T', 'A', 'V')):
        _write_quicklook(pipeline_config, corresponding_file_db_entry, data)
    return output_filename


def _write_quicklook(pipeline_config: dict, corresponding_file_db_entry: File, data: PUNCHCube):
        ql_directory = pipeline_config.get("ql_root", pipeline_config["root"])
        ql_filename = os.path.join(corresponding_file_db_entry.directory(ql_directory),
                                   corresponding_file_db_entry.filename())
        ql_filename = ql_filename.replace(".fits", ".jp2")
        os.makedirs(os.path.dirname(ql_filename), exist_ok=True)
        layer = 1 if data.meta["TYPECODE"].value in ["PA", "PT"] else "tB"
        vmin, vmax = load_quicklook_scaling(level=data.meta["LEVEL"].value, product=data.meta["TYPECODE"].value, obscode=data.meta["OBSCODE"].value, config=pipeline_config)
        write_ndcube_to_quicklook(data, ql_filename, layer=layer, vmin=vmin, vmax=vmax, write_hash=True)


def match_data_with_file_db_entry(data: PUNCHCube, file_db_entry_list):
    # figure out which file_db_entry this corresponds to
    matching_entries = [
        file_db_entry
        for file_db_entry in file_db_entry_list
        if file_db_entry.filename() == get_base_file_name(data) + ".fits"
    ]
    if len(matching_entries) == 0:
        for file in file_db_entry_list:
            raise RuntimeError(f"There did not exist a file_db_entry for this output cube: "
                               f"result={get_base_file_name(data)}. Candidate: {file.filename()}")
    elif len(matching_entries) > 1:
        logger = get_logger()
        logger.warning(f"For cube {get_base_file_name(data)}, have matching DB entries "
                       f"{', '.join([str(f.file_id) for f in matching_entries])} with names "
                       f"{', '.join([f.filename() for f in matching_entries])}.")
        raise RuntimeError("There were many database entries matching this result. There should only be one.")
    else:
        return matching_entries[0]


def get_files_in_time_window(level: str,
                             file_type: str,
                             obs_code: str,
                             start_time: datetime,
                             end_time: datetime,
                             session: Session | None) -> list[File]:
    if session is None:
        get_database_session()

    return (session.query(File).filter(or_(File.state == "created", File.state == "progressed"))
            .filter(File.level == level)
            .filter(File.file_type == file_type)
            .filter(File.observatory == obs_code)
            .filter(File.date_obs > start_time)
            .filter(File.date_obs <= end_time).all())


def batched(iterable, n):
    # batched('ABCDEFG', 3) → ABC DEF G
    # This is basically itertools.batched, but that only exists in Python >= 3.12
    if n < 1:
        raise ValueError("n must be at least one")
    iterator = iter(iterable)
    while batch := tuple(islice(iterator, n)):
        yield batch


def group_files_by_time(files: list[File],
                        max_duration_seconds: float = inf,
                        max_per_group: int = inf,
                        max_seconds_between_images: float = inf) -> list[list[File]]:
    """
    Group up a sequence of files by various criteria.

    The list of files will be walked through, and every time one of the criteria is tripped, a group boundary will be
    set.

    Parameters
    ----------
    files : list[File]
        A sequence of File objects, assumed to be sorted in either ascending or descending temporal order.
    max_duration_seconds : float
        The maximum duration of a group.
    max_per_group : int
        The maximum number of files per group.
    max_seconds_between_images : float
        The maximum-allowed gap between images.

    Returns
    -------
    grouped_files : list[list[File]]
        The resulting groups of files.
    """
    if len(files) == 0:
        return []
    # We need to group up files by date_obs, but we need to handle small variations in date_obs. The files are coming
    # from the database already sorted, so let's just walk through the list of files and cut a group boundary every time
    # date_obs increases by more than a threshold.
    grouped_files = []
    # We'll keep track of where the current group started, and then keep stepping to find the end of this group.
    group_start = 0
    timestamp_start = files[0].date_obs.replace(tzinfo=UTC).timestamp()
    timestamp_previous = timestamp_start
    file_under_consideration = 0
    while True:
        file_under_consideration += 1
        if file_under_consideration == len(files):
            break
        this_tstamp = files[file_under_consideration].date_obs.replace(tzinfo=UTC).timestamp()
        if (abs(this_tstamp - timestamp_start) > max_duration_seconds
                or abs(this_tstamp - timestamp_previous) > max_seconds_between_images
                or file_under_consideration - group_start >= max_per_group):
            # date_obs has jumped by more than our tolerance, so let's cut the group and then start tracking the next
            # one
            grouped_files.append(files[group_start:file_under_consideration])
            group_start = file_under_consideration
            timestamp_start = this_tstamp
        timestamp_previous = this_tstamp
    grouped_files.append(files[group_start:])
    return grouped_files


def replace_version(pattern, replacement, string):
    return re.sub(fr"_v{pattern}\.fits", f"_v{replacement}.fits", string)


def replace_file_version_in_metadata(path, old_pattern, new_version):
    with fits.open(path, mode='update', disable_image_compression=True, lazy_load_hdus=False) as hdul:
        for i, hdu in enumerate(hdul):
            if 'EXTNAME' not in hdu.header:
                continue
            if hdu.header['EXTNAME'] in ('PRIMARY DATA ARRAY', 'UNCERTAINTY ARRAY'):
                for key in hdu.header:
                    if isinstance(hdu.header[key], str):
                        hdu.header[key] = replace_version(old_pattern, new_version, hdu.header[key])
                if "FILEVRSN" in hdu.header:
                    hdu.header['FILEVRSN'] = new_version
                if "HISTORY" in hdu.header:
                    hist = hdu.header['HISTORY']
                    for i in range(len(hist)):
                        hist[i] = replace_version(old_pattern, new_version, hist[i])
            elif hdu.header['EXTNAME'] == 'FILE PROVENANCE':
                source_files = hdu.data['provenance']
                source_files = [replace_version(old_pattern, new_version, f) for f in source_files]
                hdu_provenance = _make_provenance_hdu(source_files)
                hdul[i] = hdu_provenance


def shorten_host(hostname):
    return hostname.split(".")[0]


def get_hostname():
    return shorten_host(socket.gethostname())
