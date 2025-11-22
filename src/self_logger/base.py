import logging
import os
from rich.logging import RichHandler 
from rich.console import Console
from rich.theme import Theme

rank = int(os.environ.get('RANK', 0))
local_rank = int(os.environ.get('LOCAL_RANK', 0))

def is_main_process(do_print=False):
    flag = rank == 0 and local_rank == 0
    dist_url = "tcp://{}:{}".format(os.environ.get("MASTER_ADDR", -1), os.environ.get("MASTER_PORT", -1))
    if do_print:
        print("********| distributed init (rank {}) : {}, gpu {}, flag {}".format(rank, dist_url, local_rank, flag))
    return flag

if is_main_process(do_print=True):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s.%(msecs)d|pid(%(process)d)|%(threadName)s|%(filename)s:%(lineno)d|%(levelname)s|%(message)s',
    )
    custom_theme = Theme({
    "logging.level.debug": "green",
    "logging.level.info": "green",
    "logging.level.warning": "red",
    "logging.level.error": "red",
    "logging.level.critical": "red"
    })
    custom_console = Console(theme=custom_theme)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    logger = logging.getLogger("ProfMafija")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    rich_handler = RichHandler(rich_tracebacks=True, console=custom_console)  # `rich_tracebacks=True` enables rich error tracebacks
    logger.addHandler(rich_handler)
else:
    logger = logging.getLogger("DrugiLog")
    logger.setLevel(logging.ERROR)


def init_logger(svr_name, log_path: str=None, log_level=logging.INFO, svr_number=None):
    os.makedirs(log_path, exist_ok=True)
    global logger
    if is_main_process():
        if log_path is not None and rank == 0:
            logger.setLevel(log_level)
            file_handler = logging.FileHandler(f"{log_path}/{svr_name}.log")
            logger.addHandler(file_handler)
    else:
        logger.setLevel(logging.ERROR)
        logger.handlers.clear()


    