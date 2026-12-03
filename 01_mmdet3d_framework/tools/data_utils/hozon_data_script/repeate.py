import mmcv
file='/home/lengjing/Documents/dl_framework/data/bevlane/trainval_pkl/train_batch01245_7v_range/train_normal_48801_road_edge_25941_fishbone_7112_split_diversion_119_merge_diversion_69.pkl'
dst_file='/home/lengjing/Documents/dl_framework/data/bevlane/trainval_pkl/train_batch01245_7v_range/20xtrain_normal_48801_road_edge_25941_fishbone_7112_split_diversion_119_merge_diversion_69.pkl'
data= mmcv.load(file, 'pkl')
data2 = data['infos']*20
data['infos'] = data2
mmcv.dump(data, dst_file)