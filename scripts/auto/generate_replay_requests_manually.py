import os
import argparse
from datetime import datetime

from dateutil.parser import parse

from punchbowl.auto.control.util import get_database_session
from punchbowl.auto.flows.level0 import generate_replay_requests


def run_generate_replay_requests_from_cli():

    """
    Wrap the generate_replay_requests function defined in level0 to
    allow a user to manually create replay request .txt files in
    the current working directory via cli. The wrapper allows a user input of
    start and end dates which specify the start and end of the last_attempt
    timestamp that is queried in the punchpipe db. The wrapper creates a
    db session.

    Command Line Arguments
    ----------
        -s, --start : str
            Beginning of the database last_attempt query time range.
        -e, --end : str, optional
            End of the database last_attempt query time range. Defaults to
            current date and time.

    Returns
    -------
        None: Writes UTC-timestamped replay request text files to
        the current working directory

    """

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
