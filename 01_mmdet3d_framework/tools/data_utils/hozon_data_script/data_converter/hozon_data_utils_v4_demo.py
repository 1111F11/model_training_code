
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4
class HozonDataV4Demo(HozonDataV4):
    def __init__(self, root_path, date_folder=None, filter_folder=None, is_test=False, 
                filter_mode='None', param_type='SensorCalibration', param_name=None, data_folder='data', 
                intrinsic_scale=None, nviews=7, anno_folder_seq=None,obtain_suffix='resize',use_preprocess=False):
        super().__init__(root_path, date_folder, filter_folder, is_test, 
                        filter_mode, param_type, param_name, data_folder, 
                        intrinsic_scale, nviews, anno_folder_seq, obtain_suffix, use_preprocess)