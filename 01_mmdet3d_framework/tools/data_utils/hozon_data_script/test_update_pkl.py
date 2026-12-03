'''
Description: Test update
version: 
Author: lengjing
Date: 2023-11-03 15:12:48
LastEditors: lengjing
LastEditTime: 2023-11-08 09:59:50
FilePath: /dl_framework_bevfusion/tools/data_utils/hozon_data_script/test_update_pkl.py
'''
# from tools.dataset_converters.update_infos_to_v3 import update_pkl_infos
from tools.dataset_converters.update_infos_to_v4 import update_pkl_infos
# info_train_path='train_0828_0820_0818_0807_0806_0724_n25_7v.pkl'
# info_train_path='hozon_infos_train_cam.pkl'
# out_dir='data/pickle/lidar_pkl'
# update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir+'/'+info_train_path)
# out_dir='data/bevlane/trainval_pkl/train_batch0828_2v_range_bezier_c10'
# info_train_path='train_0828_0820_0818_0807_0806_0724_n25_7v_box.pkl'
# out_dir='data/multimodal_data/pkl/pkl_bevlane_arrow_split/2023-08-28_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# out_dir='data/multimodal_data/pkl/pkl_bevlane_arrow_split_test/2023-08-23_arrow_cross_slow_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# info_train_path='val_normal_8_stop_line_2.pkl'
# out_dir='data/multimodal_data/pkl/pkl_bevlane_arrow_split_test/2023-08-23_ignore_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit/'
# info_train_path='val_normal_3.pkl'
# out_dir='data/multimodal_data/pkl/pkl_bevlane_arrow_split_test/2023-08-23_combineid_data_4d_occlude_7v_resize_HozonDataLaneArrowSplit'
# info_train_path='val_fishbone_5_normal_3.pkl'
# out_dir='data/multimodal_data/pkl/pkl_hdmap_arrow_split_v102_roadedge/20230807_batch20_data_hdmap_occlude_7v_resize_HozonDataLaneArrowSplit'
# info_train_path='train_normal_15802_fishbone_1921.pkl'

out_dir = 'data/multimodal_data/test_data/pickle/2023-09-13-arrow_test_data/data_occlude_7v_resize_HozonDataLaneArrowSplit'
info_train_path='val_fishbone_4.pkl'
update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir+'/'+info_train_path)

# from tools.dataset_converters.update_infos_to_obj import update_pkl_infos
# out_dir='data/hozon_dataset/trainval_pkl_class9/dzf_train_20231101_data_occlude_7v_resize_v1_v2_v3_wfix_class9_alldata'
# info_train_path='train_smallvehicle_4214299_cone_2406288_pedestrian_951702_bigvehicle_809414_bicyclist_807191.pkl'
# update_pkl_infos('hozon', out_dir=out_dir, pkl_path=out_dir+'/'+info_train_path)