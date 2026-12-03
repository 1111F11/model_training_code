import mmengine
from torch import multiprocessing
import math
import torch
from tqdm import tqdm
import os
import bisect
from multiprocessing.managers import BaseManager
from utils.data_logger import print_log
from .base_interface import BaseOperator, DATA_OPERATORS, DATA_DISTRIBUTION

class SingleDataset:
    def __init__(self, filepath, id):
        self.filepath = filepath
        self.id = id

        pkl = mmengine.load(filepath)
        self.data_list = pkl['data_list']
        self.metainfo = pkl['metainfo']
        if 'resample_index' in pkl:
            self.resample_index = pkl['resample_index']
        else:
            self.resample_index = list(range(len(self.data_list)))

    def __len__(self):
        return len(self.resample_index)

    def original_data_length(self):
        """original data length, not length after resampling"""
        return len(self.data_list)

    def get_sample_id(self, idx):
        """sample_id = 'dataset_idx-sample_index'"""
        return '{}-{}'.format(self.id, self.resample_index[idx])

    def get_sample(self, sample_id):
        dataset_id, sample_index = [int(x) for x in sample_id.split('-')]
        assert dataset_id == self.id
        return self.data_list[sample_index]

    def __getitem__(self, idx):
        return self.get_sample(self.get_sample_id(idx))


class MixedDataset:
    def __init__(self, filepaths):
        self.datasets = [SingleDataset(path, id) for id, path in enumerate(filepaths)]
        self.cumulative_sizes = self.cumsum(self.datasets)

    @staticmethod
    def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

    def length(self):
        return self.cumulative_sizes[-1]

    def original_data_length(self):
        return sum([d.original_data_length() for d in self.datasets])

    def get_sample_id(self, idx):
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            resample_index_idx = idx
        else:
            resample_index_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        assert dataset_idx == self.datasets[dataset_idx].id
        return self.datasets[dataset_idx].get_sample_id(resample_index_idx)

    def get_sample(self, sample_id):
        dataset_idx = int(sample_id.split('-')[0])
        return self.datasets[dataset_idx].get_sample(sample_id)

    def metainfo(self):
        return self.datasets[0].metainfo


class MixedDatasetManager(BaseManager):
    pass


@DATA_OPERATORS.register_module()
class RankSpliter(BaseOperator):
    def __init__(self, data_root, filepaths, task, num_workers=4, samples_per_bucket=20000, 
                 slice_dir=None, anno_file=None, data_distribution=None):
        self.data_root = data_root
        assert task in ['object', 'lane', 'occ']
        self.task = task
        MixedDatasetManager.register('MixedDataset', MixedDataset)
        self.manager = MixedDatasetManager()
        self.manager.start()
        self.mixed_data = self.manager.MixedDataset(filepaths)

        self.num_workers = num_workers
        assert samples_per_bucket > 0
        self.samples_per_bucket = samples_per_bucket
        self.slice_dir = slice_dir or f'{task}_split'
        self.anno_file = anno_file or f'{task}_anno_file.pkl'
            
        self.data_distribution = data_distribution
        if data_distribution is not None:
            assert isinstance(data_distribution, dict)
            data_distribution['metainfo'] = self.mixed_data.metainfo()
            self.data_distribution = DATA_DISTRIBUTION.build(data_distribution)

    def process(self):
        original_length = self.mixed_data.original_data_length()
        total_size = self.mixed_data.length()
        num_buckets = int((original_length - 1) / self.samples_per_bucket) + 1
        print_log(
            f'original_data: {original_length}, total_size: {total_size}, num_buckets: {num_buckets}, samples_per_bucket: {self.samples_per_bucket}'
        )

        # generate global index and shuffle
        global_indices = torch.randperm(total_size).tolist()
        sample_id_list = [self.mixed_data.get_sample_id(gi) for gi in global_indices]
        sample_id_set = list(set(sample_id_list))  # remove duplicates
        assert len(sample_id_set) == original_length

        mp_pool = multiprocessing.Pool(self.num_workers)
        lut_manager = multiprocessing.Manager()
        slice_luts = [lut_manager.dict() for _ in range(self.num_workers)]

        for k in range(num_buckets):
            sampleids = sample_id_set[k : original_length : num_buckets]
            workerid = k % self.num_workers
            mp_pool.apply_async(
                RankSpliter.worker_func,
                args=(workerid, k, sampleids, self.mixed_data, self.data_root, self.task,
                    self.slice_dir, slice_luts[workerid]),
            )
        mp_pool.close()
        mp_pool.join()
        # merge slice_luts 
        slice_lut_merged = {}
        for lut in slice_luts:
            slice_lut_merged.update(lut)
        
        print_log(f'finished to split slice, begin to generate {self.anno_file}')
        
        # generate anno_file.pkl
        slice_paths = []
        for k, sid in enumerate(sample_id_list):
            spath = slice_lut_merged.get(sid, None)
            if spath:
                slice_paths.append(spath)
                if self.data_distribution is not None:
                    data = self.mixed_data.get_sample(sid)
                    self.data_distribution.update(k, data)
            else:
                print_log(f'{sid} not found path in lut', level='ERROR')

        anno_file_pkl = {
            'data_list': slice_paths,
            'metainfo': self.mixed_data.metainfo(),
            'distribution': {} if self.data_distribution is None else self.data_distribution.get()
        }
        anno_file_path = os.path.join(self.data_root, self.anno_file)
        mmengine.dump(anno_file_pkl, anno_file_path)
        print_log(f"saving to: {anno_file_path}")

    @staticmethod
    def worker_func(workerid, bucket, sampleids, mixed_data, data_root, 
                    task, slice_dir, slice_lut):
        bucket_root = os.path.join(data_root, slice_dir, str(bucket))
        os.makedirs(bucket_root, exist_ok=True)

        progress_bar = tqdm(total=len(sampleids), position=0, desc=f'bucket/worker ({bucket}/{workerid})')
        update_interval = 1000
        for i, sid in enumerate(sampleids):
            if i % update_interval == 0:
                progress_bar.update(update_interval)
            sample_data = mixed_data.get_sample(sid)
            relative_path = os.path.join(slice_dir, str(bucket), '{}.pkl'.format(i))
            dump_path = os.path.join(data_root, relative_path)
            slice_lut[sid] = relative_path
            if task != 'object':
                sample_data['instances'] = []  # drop object instances
            mmengine.dump({'data': sample_data}, dump_path)
