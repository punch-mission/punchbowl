import json
import random
from datetime import datetime, timedelta

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from punchbowl import __version__
from punchbowl.auto.control.db import File, Flow
from punchbowl.auto.control.processor import generic_process_flow_logic
from punchbowl.auto.control.scheduler import generic_scheduler_flow_logic
from punchbowl.auto.control.util import batched, get_database_session, load_pipeline_configuration
from punchbowl.auto.flows.util import apply_stride, file_name_to_full_path, get_max_flows_to_schedule
from punchbowl.constants import NOMINAL_CLEAR_CADENCE_MINUTES, NOMINAL_POLARIZED_CADENCE_MINUTES
from punchbowl.level3.stellar import generate_starfield_background
from punchbowl.prefect import get_logger


def starfield_background_query_ready_files(session, pipeline_config: dict,
                                           reference_time: datetime, reference_file: File):
    logger = get_logger()
    logger.info(f"Querying for {reference_file.file_type} {reference_time.isoformat()}")
    data_type = {"PS": "pol", "CS": "clear"}[reference_file.file_type]

    before_min_files = pipeline_config["flows"]["construct_starfield_background"][f"{data_type}_before_min_files"]
    before_max_files = pipeline_config["flows"]["construct_starfield_background"][f"{data_type}_before_max_files"]
    after_min_files = pipeline_config["flows"]["construct_starfield_background"][f"{data_type}_after_min_files"]
    after_max_files = pipeline_config["flows"]["construct_starfield_background"][f"{data_type}_after_max_files"]

    days_before = pipeline_config["flows"]["construct_starfield_background"]["days_before"]
    days_after = pipeline_config["flows"]["construct_starfield_background"]["days_after"]

    image_cadence = pipeline_config["flows"]["construct_starfield_background"][f"{data_type}_image_cadence"]

    t_start = reference_time - timedelta(days=days_before)
    t_end = reference_time + timedelta(days=days_after)

    target_mapping = {"PS": "PI", "CS": "CI"}
    target_file_type = target_mapping[reference_file.file_type]

    base_query = (session.query(File)
                  .filter(File.state.in_(["created", "progressed"]))
                  .filter(File.observatory == reference_file.observatory)
                  .filter(~File.outlier)
                  )

    first_half_inputs = (base_query
                         .filter(File.date_obs >= t_start)
                         .filter(File.date_obs <= reference_time)
                         .filter(File.file_type == target_file_type)
                         .filter(File.level == "3")
                         .order_by(File.date_obs.desc()).all())
    second_half_inputs = (base_query
                          .filter(File.date_obs >= reference_time)
                          .filter(File.date_obs <= t_end)
                          .filter(File.file_type == target_file_type)
                          .filter(File.level == "3")
                          .order_by(File.date_obs.asc()).all())
    n_first_half, n_second_half = len(first_half_inputs), len(second_half_inputs)
    if image_cadence > 1:
        # Apply a stride that doesn't phase weirdly with where we are in a roll position
        nominal_cadence = NOMINAL_CLEAR_CADENCE_MINUTES if data_type == 'clear' else NOMINAL_POLARIZED_CADENCE_MINUTES
        first_half_inputs = apply_stride(first_half_inputs, image_cadence, nominal_cadence)
        second_half_inputs = apply_stride(second_half_inputs, image_cadence, nominal_cadence)

    first_half_inputs = first_half_inputs[0:before_max_files]
    second_half_inputs = second_half_inputs[0:after_max_files]
    logger.info(f"Cadence took the first half from {n_first_half} to {len(first_half_inputs)} files, and the second "
                f"half from {n_second_half} to {len(second_half_inputs)} files.")

    enough_inputs = len(first_half_inputs) > before_min_files and len(second_half_inputs) > after_min_files
    if enough_inputs:
        all_ready_files = first_half_inputs + second_half_inputs

        logger.info(f"{len(all_ready_files)} Level 3 {target_file_type}{reference_file.observatory} files will be used "
                    f"for starfield estimation for {reference_time.isoformat()}")
        return [f.file_id for f in all_ready_files]
    else:
        logger.info(f"Not scheduling. First half has {len(first_half_inputs)} / {before_min_files}. "
                    f"Second half has {len(second_half_inputs)} / {after_min_files}.")
    return []


@task(cache_policy=NO_CACHE)
def construct_starfield_background_flow_info(level3_fcorona_subtracted_files: list[File],
                                             level3_starfield_model_file: [File],
                                             pipeline_config: dict,
                                             reference_time: datetime,
                                             file_type: str,
                                             spacecraft: str,
                                             session=None ):
    flow_type = "construct_starfield_background"
    state = "planned"
    creation_time = datetime.now()
    priority = pipeline_config["flows"][flow_type]["priority"]["initial"]
    call_data = json.dumps(
        {
            "filenames": list(set([level3_file.filename() for level3_file in level3_fcorona_subtracted_files])),
            "reference_time": str(reference_time),
            "is_polarized": level3_starfield_model_file[0].file_type[0] == "P",
            "map_scale": pipeline_config["flows"][flow_type].get("map_scale", 0.01),
            "target_mem_usage": pipeline_config["flows"][flow_type].get("target_mem_usage", 250),
            "n_procs": pipeline_config["flows"][flow_type].get("n_procs", 20),
        },
    )
    return Flow(
        flow_type=flow_type,
        state=state,
        flow_level="3",
        creation_time=creation_time,
        priority=priority,
        call_data=call_data,
    )


@task(cache_policy=NO_CACHE)
def construct_starfield_background_file_info(level3_files: list[File], pipeline_config: dict,
                                             reference_time: datetime, file_type: str,
                                             spacecraft: str) -> list[File]:
    date_obses = [f.date_obs for f in level3_files]

    return [File(
                level="3",
                file_type=file_type,
                observatory="M",
                polarization=file_type[0],
                file_version=pipeline_config["file_version"],
                software_version=__version__,
                date_obs= reference_time,
                state="planned",
                date_beg=min(date_obses),
                date_end=max(date_obses),
            ),
    ]


@flow
def construct_starfield_background_scheduler_flow(pipeline_config_path=None, session=None, reference_time: datetime | None = None):
    session = get_database_session()
    pipeline_config = load_pipeline_configuration(pipeline_config_path)
    logger = get_logger()

    if not pipeline_config["flows"]["construct_starfield_background"].get("enabled", True):
        logger.info("Flow 'construct_starfield_background' is not enabled---halting scheduler")
        return 0

    max_flows = get_max_flows_to_schedule(pipeline_config, "construct_starfield_background")

    existing_flows = (session.query(Flow)
                      .where(Flow.flow_type == "construct_starfield_background")
                      .where(Flow.state.in_(["planned", "launched", "running"])).count())
    flows_to_schedule = max_flows - existing_flows
    if flows_to_schedule <= 0:
        logger.info("Our maximum flow count has been reached; halting")
        return None
    logger.info(f"Will schedule up to {flows_to_schedule} flows")

    existing_models = (session.query(File)
                       .filter(File.level == "3")
                       .filter(File.file_type.in_(["CS", "PS"]))
                       .all())
    logger.info(f"There are {len(existing_models)} model records in the DB")

    existing_models = {(model.file_type, model.observatory, model.date_obs): model for model in existing_models}
    t0 = datetime.strptime(pipeline_config["flows"]["construct_starfield_background"]["t0"], "%Y-%m-%d %H:%M:%S")
    increment = timedelta(days=float(pipeline_config["flows"]["construct_starfield_background"]["model_spacing_days"]))
    n = 0
    models_to_try_creating = []
    # I'm sure there's a better way to do this, but let's step forward by increments to the present, and then we'll work
    # backwards back to t0, so that we prioritize the stray light models that QuickPUNCH uses
    while t0 + n * increment < datetime.now():
        n += 1

    for i in range(n, -1, -1):
        t = t0 + i * increment
        for model_type in ["CS", "PS"]:
            observatory = "M"
            key = (model_type, observatory, t)
            model = existing_models.get(key)
            if model is None:
                new_model = File(state="waiting",
                                 level="3",
                                 file_type=model_type,
                                 observatory=observatory,
                                 polarization=model_type[0],
                                 date_obs=t,
                                 date_created=datetime.now(),
                                 file_version=pipeline_config["file_version"],
                                 software_version=__version__)
                session.add(new_model)
                models_to_try_creating.append(new_model)
            elif model.state == "waiting":
                models_to_try_creating.append(model)

    session.commit()
    logger.info(f"There are {len(models_to_try_creating)} waiting models")

    to_schedule = []
    for model in models_to_try_creating:
        ready_files = starfield_background_query_ready_files(
            session, pipeline_config, model.date_obs, model)
        if ready_files:
            to_schedule.append((model, ready_files))
            logger.info(f"Will schedule {model.file_type} at {model.date_obs}")
            if len(to_schedule) == flows_to_schedule:
                break

    if to_schedule:
        for model, input_files in to_schedule:
            # Clear the placeholder model entry---it'll be regenerated in the scheduling flow
            args_dictionary = {"file_type": model.file_type, "spacecraft": model.observatory}
            dateobs = model.date_obs
            session.delete(model)
            generic_scheduler_flow_logic(
                lambda *args, **kwargs: [input_files],
                construct_starfield_background_file_info,
                construct_starfield_background_flow_info,
                pipeline_config,
                update_input_file_state=False,
                session=session,
                args_dictionary=args_dictionary,
                cap_planned_flows=False,
                reference_time=dateobs,
            )

        logger.info(f"Scheduled {len(to_schedule)} models")
    session.commit()


def construct_starfield_call_data_processor(call_data: dict, pipeline_config, session=None) -> dict:
    call_data["filenames"] = file_name_to_full_path(call_data["filenames"], pipeline_config["root"])
    return call_data


@flow
def construct_starfield_background_process_flow(flow_id: int, pipeline_config_path=None, session=None):
    generic_process_flow_logic(flow_id,
                               generate_starfield_background,
                               pipeline_config_path,
                               session=session,
                               call_data_processor=construct_starfield_call_data_processor)
