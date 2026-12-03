# from mmdet.datasets import DATASETS
from mmdet3d.datasets.builder import DATASETS
from projects.mmdet3d_plugin.datasets.hozon_dataset import HozonDataset
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils_v4 import HozonDataV4 as HozonData
@DATASETS.register_module()
class HozonDatasetV4(HozonDataset):
    r"""HozonDataset Dataset."""
    CLASSES = HozonData.CLASSES
    def __init__(self,
                 ann_file,
                 pipeline=None,
                 data_root=None,
                 classes=None,
                 load_interval=1,
                 with_velocity=True,
                 modality=None,
                 box_type_3d='LiDAR',
                 filter_empty_gt=True,
                 test_mode=False,
                 eval_version='detection_cvpr_2019',
                 use_valid_flag=False,
                 config_file='projects/mmdet3d_plugin/datasets/config/detection_hozon.json',
                 return_gt_info=False,
                 data_batch_type='class',
                 no_heading_class=["cone", "trafficbarrier"]):
        self.load_interval = load_interval
        self.use_valid_flag = use_valid_flag
        
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            config_file=config_file,
            return_gt_info=return_gt_info,
            data_batch_type=data_batch_type,
            no_heading_class=no_heading_class)
    