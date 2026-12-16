import os
import argparse
from datetime import datetime

from dateutil.parser import parse

from punchbowl.auto.control.util import get_database_session
from punchbowl.auto.flows.level0 import generate_replay_requests


def run_generate_replay_requests_from_cli():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-s', '--start',
        type=parse,
        required=True,
        help='Input start date of last_attempt query in YYYY-MM-DD or YYYY-MM-DD HH:MM:SS format.'
    )
    parser.add_argument(
        '-e', '--end',
        type=parse,
        default=datetime.today(),
        help='Input end date of last_attempt query in YYYY-MM-DD or YYYY-MM-DD HH:MM:SS format. Defaults to today.'
    )
    args = parser.parse_args()

    output_directory = os.getcwd()
    session = get_database_session()

    generate_replay_requests(
        start_date=args.start,
        end_date=args.end,
        output_directory=output_directory,
        session=session
    )

    session.close()

if __name__ == "__main__":
    run_generate_replay_requests_from_cli()
