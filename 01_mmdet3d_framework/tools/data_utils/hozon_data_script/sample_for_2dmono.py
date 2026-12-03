from ast import arg
from pathlib  import Path
import argparse
import shutil
import os

from scipy.fft import dst
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--root_path', help='train config file path')
    parser.add_argument('--date_folder', help='the dir to save logs and models')
    parser.add_argument('--choose_sensor_type', help='choose which sensor to get')
    parser.add_argument('--dst_path', help='dst path')
    parser.add_argument('--dst_folder', help='dst path')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    root_dir=args.root_path
    date_folder=args.date_folder
    choose_sensor_type=args.choose_sensor_type
    seq_folders = sorted(list(Path(root_dir,date_folder).iterdir()))
    dst_path = os.path.join(args.dst_path, args.dst_folder)
    print(dst_path)
    Path(dst_path).mkdir(parents=True, exist_ok=True)
    for seq_folder in seq_folders:
        for frame in sorted(seq_folder.iterdir()):
            for filename in sorted(frame.iterdir()):
                sensor_type = str(filename).split('/')[-1].rsplit('_',3)[0]
                # print(sensor_type, choose_sensor_type)
                if choose_sensor_type == sensor_type:
                    print('copy')
                    shutil.copy(filename, dst_path)
