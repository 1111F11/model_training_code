import argparse
import mmengine
from collections import defaultdict

config = dict(
    task='occ',
    object_compare=dict(
        base_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/modelzoo/obj.backbone_class16_20240520.txt',
        new_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/modelzoo/obj.iter_11000_swa.txt'
    ),
    lane_compare=dict(
        base_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/modelzoo/lane.backbone_class16_20240520.txt',
        new_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/lane.iter_11000_swa.txt'
    ),
    occ_compare=dict(
        base_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/modelzoo/occ.backbone_class16_20240520.txt',
        new_log='eval_log/lidar_centerhead_lanehead_occhead_lidar_camera_0119/occ.iter_11000_swa.txt'
    )
)

class ObjectLogfileVisualizer:
    def __init__(self, base_log, new_log):
        self.base_log = base_log
        self.new_log = new_log
        
    def get_metrics(self, logfile):
        with open(logfile, 'r') as f:
            lines = f.readlines()
        metrics = defaultdict(list)
        start_idx = None
        for idx, l in enumerate(lines):
            if 'mAP:' in l:
                metrics['mAP'].append(float(l.split()[-1]))
            if 'Object Class   	AP   	ATE' in l:
                start_idx = idx + 1
                break
        assert start_idx is not None, 'log file error'
        lines = lines[start_idx: -1]
        metrics['class'] =  [l.split()[0] for l in lines]  
        metrics['AP'] =  [float(l.split()[1]) for l in lines]  
        return metrics  
    
    def compare(self):
        base_metrics = self.get_metrics(self.base_log)
        new_metrics = self.get_metrics(self.new_log)
        print('Object AP compare')
        
        absolute_err = new_metrics['mAP'][0] - base_metrics['mAP'][0]
        relative_err = absolute_err / (base_metrics['mAP'][0])
        print(f'mAP: {absolute_err:.4f}')
    
        for cls, base, new in zip(base_metrics['class'], base_metrics['AP'], new_metrics['AP']):
            absolute_err = new - base
            relative_err = absolute_err / (base + 1e-6)
            sign = '+' if absolute_err >= 0 else '-'
            print(f'{cls:<17} {absolute_err: .4f}')
    
    
class LaneLogfileVisualizer:
    def __init__(self, base_log, new_log):
        self.base_log = base_log
        self.new_log = new_log
        
    def get_metrics(self, logfile):
        with open(logfile, 'r') as f:
            lines = f.readlines()
        metrics = defaultdict(list)
        start_idx = None
        for idx, l in enumerate(lines):
            if 'gts   dets Recall Precision     AP' in l:
                start_idx = idx + 1
                break
        assert start_idx is not None, 'log file error'
        lines = lines[start_idx: -1]
        metrics['AP'] =  [float(l.split()[-1]) for l in lines]  
        for l in lines:
            l_split = l.split()
            if len(l_split) == 7:
                cls_prefix = l_split[0]
                cls = cls_prefix + ' ' + l_split[1]
            else:
                cls = cls_prefix + ' ' + l_split[0]
            metrics['class'].append(cls)

        return metrics  
            
    def compare(self):
        base_metrics = self.get_metrics(self.base_log)
        new_metrics = self.get_metrics(self.new_log)
        
        print('Lane AP compare')
        for cls, base, new in zip(base_metrics['class'], base_metrics['AP'], new_metrics['AP']):
            absolute_err = new - base
            relative_err = absolute_err / (base + 1e-6)
            sign = '+' if absolute_err >= 0 else '-'
            print(f'{absolute_err: .4f}  {cls}')
    

class OccLogfileVisualizer:
    def __init__(self, base_log, new_log):
        self.base_log = base_log
        self.new_log = new_log
        
    def get_metrics(self, logfile):
        with open(logfile, 'r') as f:
            lines = f.readlines()
        metrics = defaultdict(list)
        start_idx = None
        for idx, l in enumerate(lines):
            if 'distance: -64-152' in l:
                start_idx = idx + 2
                break
        assert start_idx is not None, 'log file error'
        lines = lines[start_idx: start_idx + 12]
        metrics['class'] =  [l.split()[0] for l in lines]  
        metrics['Recall'] =  [float(l.split()[1]) for l in lines]  
        metrics['Precision'] =  [float(l.split()[2]) for l in lines]  
        return metrics  
    
    def compare(self):
        base_metrics = self.get_metrics(self.base_log)
        new_metrics = self.get_metrics(self.new_log)
        print('Occ compare')

        print('--------Recall---')
        for cls, base, new in zip(base_metrics['class'], base_metrics['Recall'], new_metrics['Recall']):
            absolute_err = new - base
            print(f'{cls:<17} {absolute_err: .4f}')  
            
        print('-------- Precision--------')
        for cls, base, new in zip(base_metrics['class'], base_metrics['Precision'], new_metrics['Precision']):
            absolute_err = new - base
            print(f'{cls:<17} {absolute_err: .4f}')  

def main():
    cfg = mmengine.Config(config)
    logfile_visualizer = {
        'object': ObjectLogfileVisualizer,
        'lane': LaneLogfileVisualizer,
        'occ': OccLogfileVisualizer
    }
    
    task = cfg.pop('task')
    task_compare = cfg.pop(f'{task}_compare')
    logfile_visualizer[task](**task_compare).compare()
    
if __name__ == '__main__':
    main()