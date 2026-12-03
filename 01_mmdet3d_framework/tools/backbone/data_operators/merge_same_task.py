import mmengine
import numpy as np 
import json 
import os
import bisect
from utils.data_logger import print_log
from .base_interface import BaseOperator, DATA_OPERATORS

class Dataset:
    def __init__(self, dataset_id, path):
        self.id = dataset_id
        self.path = path
        assert os.path.exists(path), 'path not exists: {}'.format(path)
        self.pkl = mmengine.load(path)
        self.length = len(self.pkl['data_list'])
        self.metainfo = self.pkl['metainfo']

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return self.pkl['data_list'][idx]
    
class ConcatDataset:
    def __init__(self, filepaths) -> None:
        self.datasets = [Dataset(i, p) for i, p in enumerate(filepaths)]
        self.cumulative_sizes = self.cumsum(self.datasets)
            
    @staticmethod
    def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r
    
    def __len__(self):
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx):
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        assert dataset_idx == self.datasets[dataset_idx].id
        return self.datasets[dataset_idx][sample_idx]

    def metainfo(self):
        return self.datasets[0].metainfo
    
    def get_indices(self, dataset_id):
        if dataset_id == 0:
            return list(range(self.cumulative_sizes[0]))
        else:
            return list(range(self.cumulative_sizes[dataset_id-1], self.cumulative_sizes[dataset_id]))
    
@DATA_OPERATORS.register_module()
class MergeSameTaskDataset(BaseOperator):
    def __init__(self, data_root, filepaths, task, output, resample_factor=None):
        if not self.is_path(output):
            output = os.path.join(data_root, output)
        self.save_path = output
        self.filepaths = filepaths
        self.task = task 
        if not resample_factor:
            resample_factor = [1.0 for _ in self.filepaths]
        assert isinstance(resample_factor, list) and len(filepaths) == len(resample_factor) 
        self.resample_factor = resample_factor

        self.dataset = ConcatDataset(self.filepaths)

    def process(self):
        # when resample 
        length_list = []
        resample_length_list = []
        print_log(f'task: {self.task}')
        for i, fp in enumerate(self.filepaths):
            print_log(f'merge: {fp}')
            length = len(self.dataset.datasets[i])
            re_length = int(length * self.resample_factor[i])
            print_log(f'length: {length}, resample_length: {re_length}')
            length_list.append(length)
            resample_length_list.append(re_length)
        print_log(f'total_resample_length: {sum(resample_length_list)}')
        
        global_indices = []
        for i, (length, re_length) in enumerate(zip(length_list, resample_length_list)):
            indices = self.dataset.get_indices(i)
            np.random.shuffle(indices)
            indices = (indices * int(re_length / length + 1))[:re_length]
            global_indices += indices
        
        # shuffle
        np.random.shuffle(global_indices)
        
        new_pkl = {'metainfo': self.dataset.metainfo(), 'data_list': []}
        for idx in global_indices:
            new_pkl['data_list'].append(self.dataset[idx])

        if self.save_path:
            mmengine.dump(new_pkl, self.save_path)
        print_log(f'saved to: {self.save_path}')
