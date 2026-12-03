data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/liangcp/slice_data'

run_steps = [
    # 'split_occ_dataset',
    'split_object_dataset',
    # 'split_lane_dataset',    
]

split_occ_dataset = dict(
    type='RankSpliter',
    task='occ',
    num_workers=32,
    samples_per_bucket=30000,
    slice_dir='occ',
    anno_file='occ_anno_file.pkl',
    filepaths=[
        'data/occ_data/train_pkl/train_obj_0530/balance_combine/train_smallvehicle_2093436_cone_788278_bigvehicle_572028_bicycle_277043_bicyclist_273547_787540.pkl',
    ],
)

split_object_dataset = dict(
    type='RankSpliter',
    task='object',
    num_workers=96,
    samples_per_bucket=30000,
    slice_dir='object',
    anno_file='object_anno_file.pkl',
    data_distribution=dict(type='ObjectDistribution'),
    filepaths=[
        # 'data/merged_lane_occ_objclass16/train_0506/object_resample.pkl',
        '/vepfs_for_algorithm_from_nas/nas_fsd2/bevfusion_subcategories/bevfusion_merge_subcategories/hozon_merge_20240608_subcategories/trainval_pkl_obj/bevfusion_merge_20240608_subcategories/train_smallvehicle_23311509_cone_10138182_emotorbicyclist_4802485_pedestrian_3368243_middletruck_2892840.pkl',
    ]
)

split_lane_dataset = dict(
    type='RankSpliter',
    task='lane',
    num_workers=96,
    samples_per_bucket=30000,
    slice_dir='lane',
    anno_file='lane_anno_file.pkl',
    filepaths=[
        '/nas_fsd4/bevfusion-data/data/hozon/trainval_pkl/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414_add_0421_add_0423_add_0427_add_0501_add_huixi_add_update_add_0526_add_0529.pkl'
    ],
)