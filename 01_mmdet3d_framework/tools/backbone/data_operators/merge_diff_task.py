rom typing import List
import mmengine
import numpy as np 
import json 
import os
import bisect
import math
from data_logger import print_log

class Dataset:
    def __init__(self, path, type):
        self.path = path
        assert os.path.exists(path), 'path not exists: {}'.format(path)
        self.type = type
        self.pkl = mmengine.load(path)
        self.length = len(self.pkl['data_list'])

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        assert 0 <= idx < self.length
        return self.pkl['data_list'][idx]

class ConcatDataset:
    @staticmethod
    def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r
    
    def __init__(self, datasets):
        assert len(datasets) > 0
        self.datasets = list(datasets)
        self.cumulative_sizes = self.cumsum(self.datasets)
        self.pkl = {}
        self.type = 'mixed'
        if isinstance(datasets[0], Dataset):
            self.type = datasets[0].type
        self.info = {}
        self.sample_index = None
        self.sample_repeat_index = None
        self.repeat_length = 0
    
    def __len__(self):
        return self.cumulative_sizes[-1]
    
    def __getitem__(self, idx):
        idx = self.sample_repeat_index[idx]
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx]

    def concat_same_type(self):
        self.info['type'] = self.type
        for data in self.datasets:
            assert data.type == self.type, "data.type={}".format(data.type)
            if not self.pkl:
                self.pkl['metainfo'] = data.pkl['metainfo']
                self.pkl['data_list'] = data.pkl['data_list']
                self.info['length'] = [len(data)]
                self.info['pkl_list'] = [data.path]
                self.info['metainfo'] = self.pkl['metainfo']
                continue
            self.pkl['data_list'] += data.pkl['data_list']
            self.info['length'].append(len(data))
            self.info['pkl_list'].append(data.path)
        self.info['total_length'] = len(self)

    def repeat(self, max_len):
        self.repeat_length = max_len
        self.sample_index = list(range(len(self)))
        scale = max_len // len(self)
        self.sample_repeat_index = self.sample_index * scale
        remainder = max_len % len(self)
        remainder_index = np.random.choice(self.sample_index, remainder, replace=False)
        self.sample_repeat_index += remainder_index.tolist()
        np.random.shuffle(self.sample_repeat_index)
    
    def concat_diff_type(self):
        assert self.type == 'mixed'
        self.pkl['metainfo'] = self.datasets[0].datasets[0].pkl['metainfo']
        self.pkl['data_list'] = []
        self.info['metainfo'] = self.pkl['metainfo']
        max_repeat_length = max([type_data.repeat_length for type_data in self.datasets])
        for idx in range(max_repeat_length):
            for type_data in self.datasets:
                if idx >= type_data.repeat_length:
                    continue
                self.pkl['data_list'].append(type_data[idx])
        for type_data in self.datasets:
            self.info[type_data.type] = {}
            paths = []
            for same_data in type_data.datasets:
                paths.append({'path': same_data.path, 'length': len(same_data)})
            self.info[type_data.type]['paths'] = paths
            self.info[type_data.type]['total_sample'] = len(type_data)
            self.info[type_data.type]['repeat_length'] = type_data.repeat_length

        self.info['combined_total_samples'] = len(self.pkl['data_list'])

    def dump(self, save_path):
        filepath = os.path.splitext(save_path)[0]
        with open(filepath + '.json', 'w') as f:
            json.dump(self.info, f, indent=2)
        mmengine.dump(self.pkl, save_path)
        print_log('concatenate successfully, check json file to get details')
    
    @staticmethod
    def process(dataset_conf):
        save_path = dataset_conf.pop('save_path')
        resample_ratio = dataset_conf.pop('resample_ratio', None)
        resample_number = dataset_conf.pop('resample_number', None)
        type_datasets = []
        for type, path_list in dataset_conf.items():
            if not path_list:
                continue
            type_data = ConcatDataset([Dataset(p, type) for p in path_list])
            type_datasets.append(type_data)
        # based on length of datasets 
        length_list = [len(d) for d in type_datasets]
    
        # ethier resample_ratio or resample_number cab be used
        assert not all([resample_ratio is None, resample_number is None])
        assert not all([resample_ratio is not None, resample_number is not None])
        if resample_ratio:
            resample_number = [math.ceil(r * l) for r, l in zip(resample_ratio, length_list)]

        for data, repeat_len in zip(type_datasets, resample_number):
            data.repeat(repeat_len)
        final_data = ConcatDataset(type_datasets)
        final_data.concat_diff_type()
        final_data.dump(save_path)
    







