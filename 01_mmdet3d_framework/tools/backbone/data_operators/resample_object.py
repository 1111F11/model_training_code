import mmengine 
from collections import defaultdict
import random 
import numpy as np
from functools import reduce
from functools import cmp_to_key
import os 
from utils.data_logger import print_log
from .base_interface import BaseOperator, DATA_OPERATORS

class ObjectSample:
    def __init__(self, idx, num_instance) -> None:
        self.idx = idx
        self.num_instance = num_instance
        
    def __lt__(self, other):
        return self.num_instance < other.num_instance

@DATA_OPERATORS.register_module()
class ObjectDatasetResampler(BaseOperator):
    def __init__(self, 
                 data_root, 
                 filepath,
                 output=None, 
                 resample_conf=None, 
                 balance_conf=None):
        self.filepath = filepath
        if not self.is_path(output):
            output = os.path.join(data_root, output)
        self.save_path = output
        self.resample_conf = resample_conf or {}
        self.balance_conf = balance_conf or {}
        assert all([key in self.resample_conf for key in self.balance_conf]), "The balance category must belong to the resample category"
    
    def get_data_collection(self, pkl):
        categories_map = pkl['metainfo']['categories']
        categories_map_inv = {value: key for key, value in categories_map.items()}
        data_collection = {}
        for category in categories_map:
            data_collection[category] = {"samples": [], "length": 0}
            
        for idx, data in enumerate(pkl['data_list']):
            label_count = defaultdict(int)
            for inst in data['instances']:
                inst_label = categories_map_inv[inst['bbox_label']]
                label_count[inst_label]+= 1
            for label, count in label_count.items():
                data_collection[label]['samples'].append(ObjectSample(idx, count))
                data_collection[label]['length'] += 1
            
        # sorted by instance number 
        for category, collection in data_collection.items():
            assert collection['length'] == len(collection['samples'])
            collection['samples'] = sorted(collection['samples'], reverse=True)
            collection['instance_num'] = sum([s.num_instance for s in collection['samples']])
        return data_collection
       
    def vis_dataset(self, pkl, data_collection=None, msg=''):
        # 没有 data_collection 时，重新从pkl中获取
        if not data_collection:
            data_collection = self.get_data_collection(pkl)
        vis_string = f'---- {msg} ----\n'
        vis_string += f"n_sample_frames: {len(pkl['data_list'])}\n"
        for category, collection in data_collection.items():
            vis_string += f"{category} {collection['length']} {collection['instance_num']}\n"
        print_log(vis_string)
        return data_collection

    def resample_and_balance(self, pkl, data_collection):
        """augument, merge and reduce """
        categories_map = pkl['metainfo']['categories']
      
        data_idx_list = []
        data_idx_set = set()
        resample_msg = '---- resample ----\n'
        for category in categories_map:
            if category not in self.resample_conf:
                # 移除不需要采样的类别
                data_collection.pop(category) 
            else:
                resample_length = int(self.resample_conf[category])
                if resample_length < data_collection[category]['length']:
                    samples = data_collection[category]['samples']
                    data_collection[category]['samples'] = random.sample(samples, k=resample_length)
                    data_collection[category]['length'] = len(data_collection[category]['samples'])
                resample_msg += 'resample: {} {}\n'.format(category, data_collection[category]['length'])
                if category not in self.balance_conf:
                    data_idx_set = data_idx_set | set([s.idx for s in data_collection[category]['samples']])
        print_log(resample_msg)
        
        balance_msg = '---- baclance ----\n'
        for category, collection in data_collection.items():
            if category not in self.balance_conf:
                balance_msg += f'drop: {category}\n'
                continue 
            balance_length = int(self.balance_conf[category])
            if balance_length == collection['length']:
                balance_msg += f"keep: {category} {collection['length']}\n"
            elif balance_length < collection['length']:
                collection['samples'] = random.sample(collection['samples'], k=balance_length)
                collection['length'] = len(collection['samples'])
                balance_msg += f"baclance: {category} {collection['length']}\n"
            elif balance_length > collection['length']:
                sample_index = list(range(collection['length']))
                scale = int(balance_length // collection['length'])
                remainder = int(balance_length % collection['length'])
                resample_index = sample_index * (scale - 1)  # alreay one orignal samples
                resample_index += sample_index[:remainder]
                for r_i in resample_index:
                    collection['samples'].append(collection['samples'][r_i])    
                collection['length'] = len(collection['samples'])
                balance_msg += f"baclance: {category} {collection['length']}\n"
            data_idx_list += [s.idx for s in collection['samples']]
        print_log(balance_msg)
        
        # shuffle 2 times
        data_idx_list += list(data_idx_set)
        for i in range(2):
            np.random.shuffle(data_idx_list)
            
        new_pkl = {'metainfo': pkl['metainfo'], 'data_list': []}
        for idx in data_idx_list:
            new_pkl['data_list'].append(pkl['data_list'][idx])
        if self.save_path:
            mmengine.dump(new_pkl, self.save_path)
            print_log(f'saved to: {self.save_path}')
        return new_pkl
    
    def process(self):
        assert os.path.exists(self.filepath)
        pkl = mmengine.load(self.filepath)
        data_collection = self.vis_dataset(pkl, msg="original distribution")
        new_pkl = self.resample_and_balance(pkl, data_collection)
        self.vis_dataset(new_pkl, msg="new distribution after resampling")

    