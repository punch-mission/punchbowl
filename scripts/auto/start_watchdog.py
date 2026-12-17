import itertools
from datetime import datetime, timedelta

from prefect import flow, runtime
from prefect.schedules import Cron

from punchbowl.auto.control.db import File
from punchbowl.auto.control.util import get_database_session, load_pipeline_configuration
from punchbowl.prefect import detect_if_running_in_prefect, get_logger

DEFAULT_MAXIMUM_STALENESS = timedelta(seconds=1)
DEFAULT_MONITORED_PRODUCTS = [
    (3, "PAM"),
    (3, "CAM"),
    (3, "PTM"),
    (3, "CTM"),
    (3, "PIM"),
    (3, "CIM")
]

def get_most_recent_creation_date(level, product_code, session=None):
    return (session.query(File.date_created)
     .where(File.level == level)
     .where(File.file_type == product_code[:2])
     .where(File.observatory == product_code[2])
     .order_by(File.date_created.desc())
     .limit(1).one())[0]

@flow
def check_product_counts_watchdog():
    session = get_database_session(credential_name="mariadb-creds")
    logger = get_logger()

    now = datetime.now()

    configuration = load_pipeline_configuration()
    monitored_products = configuration.get("monitored_products", DEFAULT_MONITORED_PRODUCTS)
    maximum_staleness = configuration.get("maximum_staleness", DEFAULT_MAXIMUM_STALENESS)
    logger.info(f"Running for {monitored_products}")
    logger.info(f"Maximum allowed staleness: {maximum_staleness}")

    error_product_codes = []
    for level, monitored_product in monitored_products:
        most_recent_date = get_most_recent_creation_date(level, monitored_product, session)
        staleness = now - most_recent_date
        logger.info(f"L{level}_{monitored_product} last made on {most_recent_date} is {staleness} stale")
        if staleness > maximum_staleness:
            error_product_codes.append((monitored_product, most_recent_date))

    if error_product_codes:
        message_header = "These products are overly stale:\n"
        message_body = "\n".join([f"{product_code} last made on {date}" for product_code, date in error_product_codes])
        raise RuntimeError(message_header + message_body)

if __name__ == "__main__":
    check_product_counts_watchdog.serve("watchdog", schedule=Cron("0 7 * * *", timezone="America/Denver"))
