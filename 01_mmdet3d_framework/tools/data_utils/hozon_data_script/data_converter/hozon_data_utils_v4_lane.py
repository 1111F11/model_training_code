from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonData
from tqdm import tqdm
import glob
import numpy as np
import os
class HozonDataLane(HozonData):
    """
    class HozonDataV4: combine V2 and V3 to a new class

    Parameters
    ----------
    path : str
        Path to the dataset
    
    """     
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',use_preprocess=True):
        super().__init__(root_path, date_folder, filter_folder, is_test, 
                        filter_mode, param_type, param_name, data_folder, 
                        intrinsic_scale, nviews, anno_folder_seq, obtain_suffix, use_preprocess)
        self.gt_lines = []
        for foldername in tqdm(self.folder_names):
            frame = os.path.join(self.image_folder,foldername)
            line_txt = glob.glob(frame + '/*.txt')[0]
            with open(line_txt) as f:
                str = [x.split() for x in f.read().strip().splitlines()]
                gt_line = [np.array(s, dtype=np.float32).reshape((-1,2)) for s in str]
                # gt_line = [np.array(s, dtype=np.float32).reshape((-1,2)) for s in str]
                self.gt_lines.append(gt_line)

    def get_gt_lanes(self, index):
        return self.gt_lines[index]