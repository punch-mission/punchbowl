import os
import json
from datetime import UTC, datetime, timedelta

from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.context import get_run_context
from prefect.runtime import flow_run
from sqlalchemy.orm import Session

from punchbowl.auto.control.db import File, Flow, Quicklook
from punchbowl.auto.control.util import get_database_session, load_pipeline_configuration
from punchbowl.auto.flows.util import file_name_to_full_path
from punchbowl.data.punch_io import load_many_cubes, load_ndcube_from_fits
from punchbowl.data.punchcube import PUNCHCube
from punchbowl.data.visualize import animate_punch, load_quicklook_scaling, plot_punch
from punchbowl.prefect import get_logger


@task(cache_policy=NO_CACHE)
def visualize_query_ready_files(session: Session,
                                pipeline_config: dict,
                                reference_time: datetime) -> tuple[list, list, list]:
    """Queries files ready for visualization.

    Parameters
    ----------
    session : Session
        Database session
    pipeline_config : dict
        Pipeline configuration parameters
    reference_time : datetime
        Reference time up to which to create quicklook files

    Returns
    -------
    tuple[list, list, list]
        Lists of ready files, product codes, and all ready tasks
    """
    logger = get_logger()

    all_ready_files = []
    all_product_codes = []
    all_tasks = []

    code_mapping = {"3": ["CAM", "PAM", "CTM", "PTM"],
                    "Q": ["QAM", "QNN"]}

    expected_files = pipeline_config["flows"]["quicklook"]["expected_files"]
    max_wait_days = pipeline_config["flows"]["quicklook"]["max_wait_days"]

    flows_max = pipeline_config["flows"]["quicklook"]["flows_max"]

    day_zero = datetime.fromisoformat(pipeline_config["flows"]["quicklook"]["start_time"]).astimezone(UTC)
    day = reference_time.replace(hour=0, minute=0, second=0, microsecond=0)

    # Starting at the reference time, step backwards in time to query files ready for quicklook
    while (day >= day_zero) and (len(all_tasks) < flows_max):
        day = day - timedelta(days=1)
        for level, codes in code_mapping.items():
            for product_code in codes:
                quicklook_results = (session.query(Quicklook)
                                     .filter(Quicklook.day == day)
                                     .filter(Quicklook.level == level)
                                     .filter(Quicklook.code == product_code).all())
                image_made = quicklook_results[0].image_made if quicklook_results else False
                movie_made = quicklook_results[0].movie_made if quicklook_results else False

                if image_made and movie_made:
                    continue

                files = (session.query(File)
                        .filter(File.state.in_(["created", "progressed", "quickpunched"]))
                        .filter(File.date_obs >= day)
                        .filter(File.date_obs < day + timedelta(days=1))
                        .filter(File.level == level)
                        .filter(File.file_type == product_code[0:2])
                        .filter(File.observatory == product_code[2])
                        .order_by(File.date_obs.asc()).all())

                movie_nfiles = expected_files[f"L{level}_{product_code}"]

                make_image = (not image_made) and (len(files) > 0)
                if (reference_time - day) < timedelta(days=max_wait_days):
                    make_movie = (not movie_made) and (len(files) >= movie_nfiles)
                else: # we've been waiting more than the configured wait time
                    make_movie = len(files) > 0

                if make_image or make_movie:
                    all_ready_files.append(list(files))
                    all_product_codes.append(f"L{level}_{product_code}")
                    all_tasks.append({"day": day, "level": level, "code": product_code,
                                    "make_image": make_image, "make_movie": make_movie})


    logger.info(f"{len(all_product_codes)} days x products will be visualized.")
    for task_item in all_tasks:
        logger.info(f"Quicklooking L{task_item["level"]}_{task_item["code"]} : {task_item["day"].date()} : movie {task_item["make_movie"]} : image {task_item["make_image"]}")

    return all_ready_files, all_product_codes, all_tasks


@task(cache_policy=NO_CACHE)
def visualize_flow_info(input_files: list[File],
                        product_code: str,
                        pipeline_config: dict,
                        task_item: dict,
                        framerate: int = 10,
                        resolution: int = 1024,
                        ) -> Flow:
    """Constructs visualization flow.

    Parameters
    ----------
    input_files : list[File]
        List of input files
    product_code : str
        Data product code
    pipeline_config : dict
        Pipeline configuration parameters
    task_item : dict
        Task descriptive dictionary
    framerate : int, optional
        Output movie framerate, by default 10
    resolution : int, optional
        Output quicklook movie resolution, by default 1024

    Returns
    -------
    Flow
        Scheduled flow
    """
    flow_type = "quicklook"
    state = "planned"

    creation_time = datetime.now()
    out_path = os.path.join(str(task_item["level"]), task_item["code"], task_item["day"].strftime("%Y/%m/%d"))

    priority = pipeline_config["flows"][flow_type]["priority"]["initial"]
    call_data = json.dumps(
        {
            "file_list": [input_file.filename() for input_file in input_files],
            "product_code": product_code,
            "day": task_item["day"].isoformat(),
            "level": task_item["level"],
            "code": task_item["code"],
            "make_image": task_item["make_image"],
            "make_movie": task_item["make_movie"],
            "output_quicklook_dir": out_path,
            "framerate": framerate,
            "resolution": resolution,
            "ffmpeg_cmd": pipeline_config["flows"]["quicklook"]["options"].get("ffmpeg_cmd", "ffmpeg"),
        },
    )
    return Flow(
        flow_type=flow_type,
        state=state,
        flow_level="M",
        creation_time=creation_time,
        priority=priority,
        call_data=call_data,
    )


@flow
def quicklook_scheduler_flow(pipeline_config_path=None,
                             session=None,
                             reference_time: datetime | None = None,
                             framerate: int = 10,
                             resolution: int = 1024) -> None:
    """Schedules quicklook flow.

    Parameters
    ----------
    pipeline_config_path : str, optional
        Path to pipeline configuration parameters, by default None
    session : Session, optional
        Database session, by default None
    reference_time : datetime | None, optional
        Reference time up to which to create quicklook files, by default None
    framerate : int, optional
        Output movie framerate, by default 10
    resolution : int, optional
        Output quicklook movie resolution, by default 1024
    """
    if session is None:
        session = get_database_session()

    reference_time = reference_time or datetime.now(UTC)

    pipeline_config = load_pipeline_configuration(pipeline_config_path)

    file_lists, product_codes, tasks = visualize_query_ready_files(
        session, pipeline_config, reference_time,
    )

    for file_list, product_code, task in zip(file_lists, product_codes, tasks):
        flow = visualize_flow_info(file_list, product_code, pipeline_config, task,
                                   framerate=framerate, resolution=resolution)
        session.add(flow)

    session.commit()


def generate_quicklook_tbpb(cube: PUNCHCube,
                            file_list: list,
                            make_image: bool,
                            make_movie: bool,
                            output_quicklook_dir: str,
                            framerate: int,
                            ffmpeg_command: str,
                            n_threads: int) -> None:
    """Generates quicklook items for data containing total brightness (tB) and polarized brightness (pB)."""
    vmin_pb, vmax_pb = load_quicklook_scaling(level=cube.meta["LEVEL"].value, product=cube.meta["TYPECODE"].value, obscode=cube.meta["OBSCODE"].value)
    vmin_tb, vmax_tb = load_quicklook_scaling(level=cube.meta["LEVEL"].value, product=cube.meta["TYPECODE"].value.replace("P", "C", 1), obscode=cube.meta["OBSCODE"].value)

    title_prefix_tb = f"PUNCH {cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value} tB v{cube.meta["FILEVRSN"].value}"
    title_prefix_pb = f"PUNCH {cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value} pB v{cube.meta["FILEVRSN"].value}"

    if make_image:
        path_image_tb = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.jpg")
        path_image_pb = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.jpg")
        os.makedirs(os.path.dirname(path_image_tb), exist_ok=True)
        plot_punch(cube, save_path=path_image_tb, vmin=vmin_tb, vmax=vmax_tb, layer=0, title_prefix=title_prefix_tb)
        plot_punch(cube, save_path=path_image_pb, vmin=vmin_pb, vmax=vmax_pb, layer=1, title_prefix=title_prefix_pb)
        plot_punch(cube, save_path="_thumbnail".join(os.path.splitext(path_image_tb)), vmin=vmin_tb, vmax=vmax_tb, layer=0, title_prefix=title_prefix_tb, dpi=100)
        plot_punch(cube, save_path="_thumbnail".join(os.path.splitext(path_image_pb)), vmin=vmin_pb, vmax=vmax_pb, layer=1, title_prefix=title_prefix_pb, dpi=100)

    if make_movie:
        path_movie_tb = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.mp4")
        path_movie_pb = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_pB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.mp4")
        os.makedirs(os.path.dirname(path_movie_tb), exist_ok=True)
        os.makedirs(os.path.dirname(path_movie_pb), exist_ok=True)
        cubes = load_many_cubes(file_list)
        animate_punch(cubes, layer=0, output_path=path_movie_tb, fps=framerate, n_jobs=n_threads, vmin=vmin_tb, vmax=vmax_tb, title_prefix=title_prefix_tb, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads)
        animate_punch(cubes, layer=1, output_path=path_movie_pb, fps=framerate, n_jobs=n_threads, vmin=vmin_pb, vmax=vmax_pb, title_prefix=title_prefix_pb, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads)
        animate_punch(cubes, layer=0, output_path="_thumbnail".join(os.path.splitext(path_movie_tb)),
                      fps=framerate, n_jobs=n_threads, vmin=vmin_tb, vmax=vmax_tb, title_prefix=title_prefix_tb, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads, dpi=100)
        animate_punch(cubes, layer=1, output_path="_thumbnail".join(os.path.splitext(path_movie_pb)),
                      fps=framerate, n_jobs=n_threads, vmin=vmin_pb, vmax=vmax_pb, title_prefix=title_prefix_pb, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads, dpi=100)


def generate_quicklook_mzp(cube: PUNCHCube,
                           file_list: list,
                           make_image: bool,
                           make_movie: bool,
                           output_quicklook_dir: str,
                           framerate: int,
                           ffmpeg_command: str,
                           n_threads: int) -> None:
    """Generates quicklook items for data containing polarized data with minus, zero, and plus polarizer angles (MZP)."""
    vmin, vmax = load_quicklook_scaling(level=cube.meta["LEVEL"].value, product=cube.meta["TYPECODE"].value, obscode=cube.meta["OBSCODE"].value)

    for layer, polarizer in enumerate(["M", "Z", "P"]):
        title_prefix = f"PUNCH {cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value} {polarizer} v{cube.meta["FILEVRSN"].value}"

        if make_image:
            path_image = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_{polarizer}_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.jpg")
            os.makedirs(os.path.dirname(path_image), exist_ok=True)
            plot_punch(cube, save_path=path_image, vmin=vmin, vmax=vmax, layer=layer, title_prefix=title_prefix)
            plot_punch(cube, save_path="_thumbnail".join(os.path.splitext(path_image)), vmin=vmin, vmax=vmax, layer=layer, title_prefix=title_prefix, dpi=100)

        if make_movie:
            path_movie = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_{polarizer}_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.mp4")
            os.makedirs(os.path.dirname(path_movie), exist_ok=True)
            cubes = load_many_cubes(file_list)
            animate_punch(cubes, layer=layer, output_path=path_movie, fps=framerate, n_jobs=n_threads, vmin=vmin, vmax=vmax, title_prefix=title_prefix, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads)
            animate_punch(cubes, layer=layer, output_path="_thumbnail".join(os.path.splitext(path_movie)),
                          fps=framerate, n_jobs=n_threads, vmin=vmin, vmax=vmax, title_prefix=title_prefix, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads, dpi=100)


def generate_quicklook_unpolarized(cube: PUNCHCube,
                                   file_list: list,
                                   make_image: bool,
                                   make_movie: bool,
                                   output_quicklook_dir: str,
                                   framerate: int,
                                   ffmpeg_command: str,
                                   n_threads: int) -> None:
    """Generates quicklook items for unpolarized data."""
    vmin, vmax = load_quicklook_scaling(level=cube.meta["LEVEL"].value, product=cube.meta["TYPECODE"].value, obscode=cube.meta["OBSCODE"].value)

    title_prefix = f"PUNCH {cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value} tB v{cube.meta["FILEVRSN"].value}"

    if make_image:
        path_image = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.jpg")

        os.makedirs(os.path.dirname(path_image), exist_ok=True)
        plot_punch(cube, save_path=path_image, vmin=vmin, vmax=vmax, title_prefix=title_prefix)
        plot_punch(cube, save_path="_thumbnail".join(os.path.splitext(path_image)), vmin=vmin, vmax=vmax, layer=0, title_prefix=title_prefix, dpi=100)

    if make_movie:
        path_movie = os.path.join(output_quicklook_dir, f"PUNCH_{cube.meta["TYPECODE"].value}{cube.meta["OBSCODE"].value}_tB_{cube.meta.datetime.strftime("%Y%m%d")}_v{cube.meta["FILEVRSN"].value}.mp4")
        cubes = load_many_cubes(file_list)
        animate_punch(cubes, output_path=path_movie, fps=framerate, n_jobs=n_threads, vmin=vmin, vmax=vmax, title_prefix=title_prefix, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads)
        animate_punch(cubes, output_path="_thumbnail".join(os.path.splitext(path_movie)),
                      fps=framerate, n_jobs=n_threads, vmin=vmin, vmax=vmax, title_prefix=title_prefix, ffmpeg_path=ffmpeg_command, ffmpeg_threads=n_threads, dpi=100)


@flow()
def quicklook_core_flow(file_list: list,
                        output_quicklook_dir: str,
                        make_image: bool,
                        make_movie: bool,
                        framerate: int = 10,
                        ffmpeg_command: str = "ffmpeg",
                        n_threads: int = 4) -> None:
    """Performs primary quicklook file generation.

    Parameters
    ----------
    file_list : list
        List of input files
    output_quicklook_dir : str
        Path to output quicklook products
    make_image : bool
        Toggle to create quicklook image
    make_movie : bool
        Toggle to create quicklook movie
    framerate : int, optional
        Output movie framerate, by default 10
    n_threads : int, optional
        Specified thread limit for animation tasks, by default 4
    """
    cube = load_ndcube_from_fits(file_list[0])

    # We used to put `Polar_BpB` in files and changed to `Polar_tBpB`. Keep both for backwards compatibility.
    if cube.meta["OBS-MODE"].value in ["Polar_tBpB", "Polar_BpB"]:
        generate_quicklook_tbpb(cube=cube, file_list=file_list, make_image=make_image, make_movie=make_movie,
                                output_quicklook_dir=output_quicklook_dir, framerate=framerate,
                                ffmpeg_command=ffmpeg_command, n_threads=n_threads)
    elif cube.meta["OBS-MODE"].value == "Polar_MZP":
        generate_quicklook_mzp(cube=cube, file_list=file_list, make_image=make_image, make_movie=make_movie,
                               output_quicklook_dir=output_quicklook_dir, framerate=framerate,
                               ffmpeg_command=ffmpeg_command, n_threads=n_threads)
    elif cube.meta["OBS-MODE"].value == "Unpolarized":
        generate_quicklook_unpolarized(cube=cube, file_list=file_list, make_image=make_image, make_movie=make_movie,
                                       output_quicklook_dir=output_quicklook_dir, framerate=framerate,
                                       ffmpeg_command=ffmpeg_command, n_threads=n_threads)
    else:
        raise ValueError(f"Undefined quicklook OBS-MODE: {cube.meta['OBS-MODE'].value}")


@flow
def quicklook_process_flow(flow_id: int, pipeline_config_path=None, session=None) -> None:
    """Loads flow parameters and calls core flow.

    Parameters
    ----------
    flow_id : int
        Flow ID number
    pipeline_config_path : str, optional
        Path to pipeline configuration parameters, by default None
    session : Session, optional
        Database session, by default None
    """
    if session is None:
        session = get_database_session()
    pipeline_config = load_pipeline_configuration(pipeline_config_path)
    logger = get_logger()

    # fetch the appropriate flow db entry
    flow_db_entry = session.query(Flow).where(Flow.flow_id == flow_id).one()
    logger.info(f"Running on flow db entry with id={flow_db_entry.flow_id}.")

    # update the processing flow name with the flow run name from Prefect
    flow_run_context = get_run_context()
    flow_db_entry.flow_run_name = flow_run_context.flow_run.name
    flow_db_entry.flow_run_id = flow_run_context.flow_run.id
    flow_db_entry.state = "running"
    flow_db_entry.start_time = datetime.now()
    session.commit()

    # load the call data and launch the core flow
    flow_call_data = json.loads(flow_db_entry.call_data)

    day = datetime.fromisoformat(flow_call_data.pop("day"))
    level = flow_call_data["level"]
    code = flow_call_data["code"]

    nfiles = len(flow_call_data["file_list"])
    make_image = flow_call_data["make_image"]
    make_movie = flow_call_data["make_movie"]

    flow_call_data["file_list"] = file_name_to_full_path(flow_call_data["file_list"], pipeline_config["root"])
    flow_call_data["output_quicklook_dir"] = os.path.join(pipeline_config["ql_root"], flow_call_data["output_quicklook_dir"])

    n_threads = pipeline_config["flows"]["quicklook"]["n_threads"]

    logger.info(f"Quicklooking L{level}_{code} : {day.date()} : movie {make_movie} : image {make_image}")

    try:
        quicklook_core_flow(file_list=flow_call_data["file_list"],
                            output_quicklook_dir=flow_call_data["output_quicklook_dir"],
                            make_image=make_image,
                            make_movie=make_movie,
                            framerate=flow_call_data["framerate"],
                            ffmpeg_command=flow_call_data["ffmpeg_cmd"],
                            n_threads=n_threads)
    except Exception as e:
        flow_db_entry.state = "failed"
        flow_db_entry.end_time = datetime.now()
        session.commit()
        raise e
    else:
        flow_db_entry.state = "completed"
        flow_db_entry.end_time = datetime.now()

       # Check that there isn't already an entry in the database for a partial processing
        quicklook_results = (session.query(Quicklook)
                           .filter(Quicklook.day==day)
                           .filter(Quicklook.level==level)
                           .filter(Quicklook.code==code).all())

        if quicklook_results:
            quicklook_entry = quicklook_results[0]
        else:
            quicklook_entry = Quicklook(day=day, level=level, code=code,
                                        image_made=False, movie_made=False)

        if make_image:
            quicklook_entry.image_made = True

        if make_movie:
            quicklook_entry.movie_made = True
            quicklook_entry.movie_nfile = nfiles

       # Add the entry to the database if the results were empty because we haven't seen this date
        if len(quicklook_results) == 0:
            session.add(quicklook_entry)

        session.commit()
