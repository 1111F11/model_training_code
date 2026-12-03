import os
import mmengine 
import numpy as np  
from utils.data_logger import print_log
import random 
from .base_interface import BaseOperator, DATA_OPERATORS

@DATA_OPERATORS.register_module() 
class OccDatasetResampler:
    def __init__(self, data_root, filepath, output, resample_factor):
        if not self.is_path(output):
            output = os.path.join(data_root, output)
        self.save_path = output
        self.filepath = filepath
        self.resample_factor = resample_factor

    def process(self):
        pkl = mmengine.load(self.filepath)
        data_list = pkl['data_list']
        sample_index = list(range(len(data_list)))
        print_log(f'original length: {len(sample_index)}')

        # resample 
        resample_length = int(len(sample_index) * self.resample_factor)
        scale = resample_length // len(sample_index)
        remainder = resample_length % len(sample_index)
        resample_index = scale * sample_index
        if remainder:
            resample_index += random.sample(sample_index, k=remainder)
        assert len(resample_index) == resample_length
        print_log(f'resample length: {resample_length}')

        new_pkl = {'metainfo': pkl['metainfo'], 'data_list': []}
        for idx in resample_index:
            pkl['data_list'][idx]['instances'] = []
            new_pkl['data_list'].append(pkl['data_list'][idx])
        if self.save_path:
            mmengine.dump(new_pkl, self.save_path)
            print_log(f'saved to: {self.save_path}')
        