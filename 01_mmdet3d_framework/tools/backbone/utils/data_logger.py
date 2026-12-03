from mmengine import ManagerMixin
import logging
import sys


class DataLogger(ManagerMixin):
    def __init__(self, name, log_file=None, level=logging.INFO, **kwargs):
        super().__init__(name, **kwargs)
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # create console stream
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s", datefmt="%m/%d %H:%M:%S"
        )
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # create file stream
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def log(self, msg, level: str):
        if level.upper() == 'ERROR':
            self.logger.error(msg)
        elif level.upper() == 'WARN':
            self.logger.warning(msg)
        else:
            self.logger.info(msg)


def print_log(msg, level='INFO', log_file=None):
    logger = "data_pipeline"
    if DataLogger.check_instance_created(logger):
        logger_instance = DataLogger.get_instance(logger)
    else:
        logger_instance = DataLogger.get_instance(name=logger, log_file=log_file)
    logger_instance.log(msg, level)
