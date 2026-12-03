import json
import random
from datetime import datetime, timedelta
from collections import Counter

from dateutil.parser import parse as parse_datetime_str
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from punchbowl import __version__
from punchbowl.auto.control.db import File, Flow
from punchbowl.auto.control.processor import generic_process_flow_logic
from punchbowl.auto.control.scheduler import generic_scheduler_flow_logic
from punchbowl.auto.control.util import batched, get_database_session, group_files_by_time, load_pipeline_configuration
from punchbowl.auto.flows.level2 import group_l2_inputs
from punchbowl.auto.flows.util import apply_stride, file_name_to_full_path, get_max_flows_to_schedule
from punchbowl.constants import NOMINAL_CLEAR_CADENCE_MINUTES
from punchbowl.level3.f_corona_model import construct_f_corona_model
from punchbowl.prefect import get_logger


def f_corona_background_query_ready_files(session, pipeline_config: dict, reference_time: datetime,
                                          reference_file: File):
    logger = get_logger()

    polarized = reference_file.file_type == "PF"
    pol_type = 'pol' if polarized else 'nfi' if reference_file.observatory == "N" else 'clear'
    target_file_type = 'XP' if polarized else 'CN' if reference_file.observatory == "N" else 'XR'

    max_hours_per_half = pipeline_config["flows"]["construct_f_corona_background"][f"{pol_type}_max_hours_per_half"]
    t_start = reference_time - timedelta(hours=max_hours_per_half)
    t_end = reference_time + timedelta(hours=max_hours_per_half)
    min_files_per_half = pipeline_config["flows"]["construct_f_corona_background"][f"{pol_type}_min_files_per_half"]
    max_files_per_half = pipeline_config["flows"]["construct_f_corona_background"][f"{pol_type}_max_files_per_half"]
    file_stride = pipeline_config["flows"]["construct_f_corona_background"].get(f"{pol_type}_file_stride", 1)

    count_multiplier = file_stride

    base_query = (session.query(File)
                  .filter(File.state.in_(["created", "progressed"]))
                  .filter(File.observatory == reference_file.observatory)
                  .filter(File.file_type == target_file_type)
                  .filter(File.level == "2")
                  .filter(File.outlier == 0)
                  )

    base_L0_query = (session.query(File)
                     .filter(File.state.in_(["created", "progressed"]))
                     .filter(File.observatory == ('4'
                             if reference_file.observatory == 'N'
                             else reference_file.observatory))
                     .filter(File.level == "0")
                     .filter(File.outlier == 0)
                     )
    if polarized:
        base_L0_query = base_L0_query.filter(File.file_type.in_(["PP", "PM", "PZ"]))
    else:
        base_L0_query = base_L0_query.filter(File.file_type == "CR")

    first_half_inputs = (base_query
                         .filter(File.date_obs >= t_start)
                         .filter(File.date_obs <= reference_time)
                         .order_by(File.date_obs.desc())
                         .limit(max_files_per_half * count_multiplier).all())
    second_half_inputs = (base_query
                          .filter(File.date_obs >= reference_time)
                          .filter(File.date_obs <= t_end)
                          .order_by(File.date_obs.asc())
                          .limit(max_files_per_half * count_multiplier).all())

    if file_stride > 1:
        if pol_type == 'nfi':
            first_half_inputs = apply_stride(first_half_inputs, file_stride, NOMINAL_CLEAR_CADENCE_MINUTES)
            second_half_inputs = apply_stride(second_half_inputs, file_stride, NOMINAL_CLEAR_CADENCE_MINUTES)
        else:
            random.seed(1)
            # Apply a stride that doesn't phase weirdly with where we are in a roll position
            first_half_inputs = [random.choice(pair) for pair in batched(first_half_inputs, file_stride)]
            second_half_inputs = [random.choice(pair) for pair in batched(second_half_inputs, file_stride)]

    enough_L2s = len(first_half_inputs) > min_files_per_half and len(second_half_inputs) > min_files_per_half
    if enough_L2s:
        all_ready_files = first_half_inputs + second_half_inputs
        logger.info(f"{len(all_ready_files)} Level 2 files will be used for F corona estimation.")
        return [f for f in all_ready_files]

    status = []
    status.append("not enough inputs")
    status.append(f"first half: {len(first_half_inputs)} / {min_files_per_half} files")
    status.append(f"second half: {len(second_half_inputs)} / {min_files_per_half} files")
    status.append(f"looked for inputs between {t_start.isoformat(' ')} and {t_end.isoformat(' ')}")
    logger.info(f'{reference_file.filename()}: ' + '; '.join(status))

    L0_impossible_after_days = pipeline_config["new_L0_impossible_after_days"]
    more_L0_impossible = datetime.now() - t_end > timedelta(days=L0_impossible_after_days)

    if more_L0_impossible:
        first_half_L0s = (base_L0_query
                          .filter(File.date_obs >= t_start)
                          .filter(File.date_obs <= reference_time)
                          .order_by(File.date_obs.asc()).all())
        second_half_L0s = (base_L0_query
                           .filter(File.date_obs >= reference_time)
                           .filter(File.date_obs <= t_end)
                           .order_by(File.date_obs.asc()).all())

        if pol_type == 'nfi':
            first_half_L0s = apply_stride(first_half_L0s, file_stride, 8)
            second_half_L0s = apply_stride(second_half_L0s, file_stride, 8)
            count_multiplier = 1
        elif polarized:
            # Group into polarization triplets and exclude incomplete triplets
            first_half_L0s = group_l2_inputs(first_half_L0s)
            second_half_L0s = group_l2_inputs(second_half_L0s)

        if (len(first_half_L0s) < min_files_per_half * count_multiplier
                or len(second_half_L0s) < min_files_per_half * count_multiplier):
            reference_file.state = "impossible"
            # Record who deemed this to be impossible
            reference_file.file_version = pipeline_config["file_version"]
            reference_file.software_version = __version__
            reference_file.date_created = datetime.now()
            logger.info(f"{reference_file.filename()} marked impossible. First half {len(first_half_L0s)} / "
                        f"{min_files_per_half * count_multiplier}, second half {len(second_half_L0s)} / "
                        f"{min_files_per_half * count_multiplier}")

    return []


@task(cache_policy=NO_CACHE)
def construct_f_corona_background_flow_info(level3_files: list[File],
                                            level3_f_model_file: [File],
                                            pipeline_config: dict,
                                            reference_time: datetime,
                                            file_type: str,
                                            spacecraft: str,
                                            session=None,
                                            ):
    flow_type = "construct_f_corona_background"
    state = "planned"
    creation_time = datetime.now()
    priority = pipeline_config["flows"][flow_type]["priority"]["initial"]
    call_data = json.dumps(
        {
            "filenames": [level3_file.filename() for level3_file in level3_files],
            "reference_time": str(reference_time),
            "polarized": level3_f_model_file[0].file_type[0] == "P",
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
def construct_f_corona_background_file_info(level2_files: list[File], pipeline_config: dict,
                                            reference_time: datetime, file_type: str,
                                    spacecraft: str) -> list[File]:
    date_obses = [f.date_obs for f in level2_files]

    return [File(
                level="3",
                file_type=file_type,
                observatory=spacecraft,
                polarization=level2_files[0].polarization,
                file_version=pipeline_config["file_version"],
                software_version=__version__,
                date_obs= reference_time,
                date_beg=min(date_obses),
                date_end=max(date_obses),
                state="planned",
            )]


@flow
def construct_f_corona_background_scheduler_flow(pipeline_config_path=None, session=None, reference_time: datetime | None = None):
    session = get_database_session()
    pipeline_config = load_pipeline_configuration(pipeline_config_path)
    logger = get_logger()

    if not pipeline_config["flows"]["construct_f_corona_background"].get("enabled", True):
        logger.info("Flow 'construct_f_corona_background' is not enabled---halting scheduler")
        return 0

    max_flows = get_max_flows_to_schedule(pipeline_config, "construct_f_corona_background")

    existing_flows = (session.query(Flow)
                      .where(Flow.flow_type == "construct_f_corona_background")
                      .where(Flow.state.in_(["planned", "launched", "running"])).count())
    flows_to_schedule = max_flows - existing_flows
    if flows_to_schedule <= 0:
        logger.info("Our maximum flow count has been reached; halting")
        return None
    logger.info(f"Will schedule up to {flows_to_schedule} flows")

    existing_models = (session.query(File)
                       .filter(File.level == "3")
                       .filter(File.file_type.in_(["CF", "PF"]))
                       .all())
    logger.info(f"There are {len(existing_models)} model records in the DB")

    existing_models = {(model.file_type, model.observatory, model.date_obs): model for model in existing_models}
    t0 = datetime.strptime(pipeline_config["flows"]["construct_f_corona_background"]["t0"], "%Y-%m-%d %H:%M:%S")
    increment = timedelta(hours=float(pipeline_config["flows"]["construct_f_corona_background"]["model_spacing_hours"]))
    n = 0
    models_to_try_creating = []
    # I'm sure there's a better way to do this, but let's step forward by increments to the present, and then we'll work
    # backwards back to t0, so that we prioritize the stray light models that QuickPUNCH uses
    while t0 + n * increment < datetime.now():
        n += 1

    for i in range(n, -1, -1):
        t = t0 + i * increment
        for model_type in ["CF", "PF"]:
            for observatory in ["1", "2", "3", "N"]:
                if model_type == "PF" and observatory == "N":
                    # We don't do polarized NFI right now, so we can speed up scheduler runs by skipping it.
                    # TODO: When we get polarized NFI working, remove this
                    continue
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


    target_date = pipeline_config.get("target_date", None)
    target_date = parse_datetime_str(target_date) if target_date else None
    if target_date:
        sorted_models = sorted(models_to_try_creating,
                                key=lambda x: abs((target_date - x.date_obs).total_seconds()))
    else:
        sorted_models = sorted(models_to_try_creating,
                                key=lambda x: x.date_obs,
                                reverse=True)

    to_schedule = []
    for model in sorted_models:
        ready_files = f_corona_background_query_ready_files(
            session, pipeline_config, model.date_obs, model)
        if ready_files:
            to_schedule.append((model, ready_files))
            logger.info(f"Will schedule {model.file_type}{model.observatory} at {model.date_obs}")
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
                construct_f_corona_background_file_info,
                construct_f_corona_background_flow_info,
                pipeline_config,
                update_input_file_state=False,
                session=session,
                args_dictionary=args_dictionary,
                cap_planned_flows=False,
                reference_time=dateobs,
            )

        logger.info(f"Scheduled {len(to_schedule)} models")
    session.commit()


def construct_f_corona_call_data_processor(call_data: dict, pipeline_config, session=None) -> dict:
    call_data["filenames"] = file_name_to_full_path(call_data["filenames"], pipeline_config["root"])
    call_data["num_workers"] = 10
    call_data["num_loaders"] = 5
    return call_data

@flow
def construct_f_corona_background_process_flow(flow_id: int, pipeline_config_path=None, session=None):
    generic_process_flow_logic(flow_id, construct_f_corona_model, pipeline_config_path, session=session,
                               call_data_processor=construct_f_corona_call_data_processor)
