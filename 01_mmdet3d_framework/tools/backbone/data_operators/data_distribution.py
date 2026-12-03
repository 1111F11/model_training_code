from .base_interface import BaseDataDistribution, DATA_DISTRIBUTION
from .base_interface import BaseOperator, DATA_OPERATORS
import mmengine
import os 
from utils.data_logger import print_log
from collections import defaultdict

@DATA_DISTRIBUTION.register_module()
class ObjectDistribution(BaseDataDistribution):
    def __init__(self, metainfo, **kwargs):
        categories_map = metainfo['categories']
        self.categories_map_inv = {value: key for key, value in categories_map.items()}
        self.distribution = defaultdict(list)

    def update(self, idx, data):
        label_count = defaultdict(int)
        for inst in data['instances']:
            inst_label = self.categories_map_inv[inst['bbox_label']]
            label_count[inst_label] += 1
        for label, count in label_count.items():
            assert count > 0
            self.distribution[label].append(idx)
    
    def get(self):
        return self.distribution
    
    
@DATA_OPERATORS.register_module()
class GetDatasetDistribution(BaseOperator):
    def __init__(self, data_root, filepath, data_distribution):
        assert os.path.exists(filepath)
        pkl = mmengine.load(filepath)
        self.data_list = pkl['data_list']
        
        assert isinstance(data_distribution, dict)
        data_distribution['metainfo'] = pkl['metainfo']
        self._data_distribution = DATA_DISTRIBUTION.build(data_distribution)

    def process(self):
        for i, data in enumerate(self.data_list):
            self._data_distribution.update(i, data)
        distribution = self._data_distribution.get()
        for key, value in distribution.items():
            print(key, len(value))