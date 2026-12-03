import mmengine
import argparse
from data_operators.base_interface import DATA_OPERATORS
from utils.data_logger import print_log
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="pipeline config of making dataset")
    return p.parse_args()


class DataPipeline:
    def __init__(self, conf):
        self.conf = conf
        self.data_root = conf.pop("data_root")
        assert self.data_root is not None
        os.makedirs(self.data_root, exist_ok=True)

        timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
        log_filename = conf.pop('log_filename')
        print_log(
            f'data_root: {self.data_root}',
            log_file=os.path.join(self.data_root, f'{log_filename}_{timestamp}.log'),
        )

    def run(self):
        """run steps"""
        assert 'run_steps' in self.conf
        run_steps = self.conf.pop("run_steps")
        for step in run_steps:
            assert step in self.conf, "not found step conf: {}".format(step)
            print_log(f"running: {step}")
            step_conf = self.conf.get(step)
            default_args = {'data_root': self.data_root}
            operator = DATA_OPERATORS.build(step_conf, default_args=default_args)
            operator.process()


if __name__ == "__main__":
    args = parse_args()
    config_file = args.config
    assert os.path.exists(config_file), f"config error: {config_file}"
    conf = mmengine.Config().fromfile(config_file)

    conf['log_filename'] = os.path.splitext(os.path.basename(config_file))[0]
    pipeline = DataPipeline(conf)
    pipeline.run()
