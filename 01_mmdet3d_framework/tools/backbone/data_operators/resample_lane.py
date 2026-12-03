import os
import mmengine 
import numpy as np  
from utils.data_logger import print_log
from .base_interface import BaseOperator, DATA_OPERATORS

@DATA_OPERATORS.register_module()
class LaneDatasetResampler(BaseOperator):
    def __init__(self, data_root, filepath, output, resample_factor):
        if not self.is_path(output):
            output = os.path.join(data_root, output)
        self.save_path = output
        self.filepath = filepath
        self.resample_factor = resample_factor
    
    def process(self):
        pkl = mmengine.load(self.filepath)
        data_list = pkl['data_list']
        orignal_lane_num_samples = len(data_list)
        print_log(f'length of original samples: {orignal_lane_num_samples}')

        resample_index = []
        # 根据token对样本去重
        token_map = {}
        for idx, data in enumerate(data_list):
            token_map[data['token']] = idx
        resample_index += [idx for token, idx in token_map.items()]
        print_log(f'length after removing duplicates: {len(resample_index)}')

        # 随机采样
        sample_index = list(range(orignal_lane_num_samples))
        assert 0 <= self.resample_factor <=1.0
        if self.resample_factor > 0:
            resample_length = int(self.resample_factor * orignal_lane_num_samples)
            resample_index += np.random.choice(sample_index, resample_length, replace=False).tolist()
        print_log(f'length after resampling: {len(resample_index)}')
        # shuffle
        for i in range(2):
            np.random.shuffle(resample_index)
        
        new_pkl = {'metainfo': pkl['metainfo'], 'data_list': []}
        for idx in resample_index:
            data_list[idx]['instances'] = []  # drop object instances
            new_pkl['data_list'].append(data_list[idx])
        if self.save_path:
            mmengine.dump(new_pkl, self.save_path)
            print_log(f'saved to: {self.save_path}')

