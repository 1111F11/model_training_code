import random

import numpy as np
from mmengine.registry import DATA_SAMPLERS
from mmengine.dataset import DefaultSampler
from typing import Iterator, Optional, Sized
import torch
import math
from torch.utils.data import Sampler, DataLoader

from mmengine.dist import get_dist_info, sync_random_seed

class SingleTaskSampler:
    def __init__(self, data_length, world_size, rank, seed):
        self.world_size = world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.reset_times = 0
        self.iter_head = 0
        self.rank_indices = None

        self.data_length = data_length
        
    def set_epoch(self, epoch):
        self.epoch = epoch
        
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.iter_head >= len(self.rank_indices):
            self.reset()
        result = self.rank_indices[self.iter_head]
        self.iter_head += 1
        return result

    def reset(self):
        total_size = math.ceil(self.data_length / self.world_size) * self.world_size
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch + self.reset_times)
        indices = torch.randperm(self.data_length, generator=g).tolist()
        # add extra samples to make it evenly divisible
        indices = (indices * int(total_size / len(indices) + 1))[:total_size]
        # subsample
        self.rank_indices = indices[self.rank: total_size: self.world_size]
        self.iter_head = 0
        self.reset_times += 1

@DATA_SAMPLERS.register_module()
class SliceDefaultSampler(Sampler):

    def __init__(self,
                 dataset: Sized,
                 shuffle: bool = True,
                 seed: Optional[int] = None,
                 round_up: bool = True) -> None:
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size

        self.dataset = dataset
        self.shuffle = shuffle
        if seed is None:
            seed = sync_random_seed()
        self.seed = seed
        self.epoch = 0
        self.round_up = round_up

        self.task_sequence = dataset.task_sequence
        self.batch_size = dataset.batch_size
        self.task_data_length = {k: len(v) for k, v in dataset.data_collection.items()}

        self.base_length = dataset.base_length
        base_num_samples = math.ceil(self.base_length / world_size)
        self.rank_num_samples = (base_num_samples // self.batch_size) * self.batch_size

        self.task_samplers = {}
        for task, data_length in self.task_data_length.items():
            self.task_samplers[task] = SingleTaskSampler(data_length, world_size, rank, seed)
            self.task_samplers[task].reset()
            
    def set_epoch(self, epoch: int):
        self.epoch = epoch
        for task, sampler in self.task_samplers.items():
            sampler.set_epoch(epoch)

    def __len__(self) -> int:
        """The number of samples in this rank."""
        return self.rank_num_samples
    
    def __iter__(self):
        sampleid_list = []
        for slice_idx in range(self.rank_num_samples):
            rank_batch_index = slice_idx // self.batch_size
            task = self.task_sequence[rank_batch_index % len(self.task_sequence)]
            idx = next(self.task_samplers[task])
            sampleid = f'{task}-{idx}'
            sampleid_list.append(sampleid)
        
        assert len(sampleid_list) == self.rank_num_samples
        return iter(sampleid_list)
    
 
    
