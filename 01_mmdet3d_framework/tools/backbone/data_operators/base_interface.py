from mmengine.registry import Registry
from abc import ABCMeta, abstractmethod

DATA_OPERATORS = Registry('data_pipeline_operators')
DATA_DISTRIBUTION = Registry('data_distribution')

class BaseOperator(metaclass=ABCMeta):
    @abstractmethod
    def process(self):
        raise NotImplementedError 

    def is_path(self, path: str):
        return len(path.split('/')) > 1

class BaseDataDistribution(metaclass=ABCMeta):
    @abstractmethod
    def update(self, idx, data):
        raise NotImplementedError
    
    @abstractmethod
    def get(self):
        """return distribution"""
        raise NotImplementedError