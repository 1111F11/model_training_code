import os.path as osp

data_root = "data/merged_lane_occ_objclass16/train_0506"

run_steps = [
    # 'resample_object_onlycamera',
    # 'resample_object_bevfusion',
    'merge_object',
]

# resample_object_onlycamera = dict(
#     type="ObjectDatasetResampler",
#     filepath="data/hozon_data/trainval_pkl_obj/bevfusion_onlycamera_7v_datr3d_data_alldata_subcategories_v1/train_smallvehicle_5564336_cone_3377418_pedestrian_1275969_emotorbicyclist_1257540_minibus_668934.pkl",
#     output='object_onlycamera_resample.pkl',
#     resample_conf={
#         "smallvehicle": 614127 * 0.5,
#         "minibus": 346735 * 0.5,
#         "middletruck": 324947 * 0.5,
#         "emotorbicyclist": 314170 * 0.5,
#         "cone": 305525,
#         "pedestrian": 229524,
#         "bigtruck": 225256,
#         "emotorbicycle": 140049,
#         "tricyclist": 139544,
#         "minitruck": 108346,
#         "bigbus": 81195,
#         "cyclist": 70621,
#         "crashbarrels": 65638,
#         "bicycle": 62186,
#         "waterhorse": 59258,
#         "middlebus": 48522,
#     },
#     balance_conf={
#         "minitruck": 225256,
#         "middlebus": 225256,
#         "bicycle": 225256,
#         "cyclist": 225256,
#         "waterhorse": 225256
#     },
# )

# resample_object_bevfusion = dict(
#     type="ObjectDatasetResampler",
#     filepath="data/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/trainval_pkl_obj/train_20240329_data_bevfusion_7v_resize_v5_subcategories/train_smallvehicle_1518752_cone_520639_emotorbicyclist_266398_middletruck_196759_minibus_191038.pkl",
#     output='object_bevfusion_resample.pkl',
#     resample_conf={
#         "smallvehicle": 198511,
#         "minibus": 95336,
#         "middletruck": 94846,
#         "bigtruck": 73604,
#         "emotorbicyclist": 72769,
#         "cone": 68415,
#         "pedestrian": 55992,
#         "emotorbicycle": 34905,
#         "tricyclist": 33836,
#         "bigbus": 14770,
#         "cyclist": 14422,
#         "minitruck": 12918,
#         "crashbarrels": 9147,
#         "bicycle": 7643,
#         "middlebus": 6085,
#         "waterhorse": 5740,
#     },
#     balance_conf={
#         "crashbarrels": 14422,
#         "cyclist": 68415,
#         "minitruck": 68415,
#         "bicycle": 33836,
#         "middlebus": 68415,
#         "waterhorse": 14422,
#     },
# )

merge_object = dict(
    type="MergeSameTaskDataset",
    task="object",
    filepaths=[
        'data/hozon_data/trainval_pkl_obj/bevfusion_onlycamera_7v_datr3d_data_alldata_subcategories_v1/train_smallvehicle_5564336_cone_3377418_pedestrian_1275969_emotorbicyclist_1257540_minibus_668934.pkl',
        '/vepfs_for_algorithm_from_nas/nas_fsd2/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/pkl/20240606_rain_special_data_occlude_7v_resize_HozonDataObj/train_smallvehicle_12000_bigtruck_2268_minibus_2100_middletruck_1972_bigbus_316.pkl',  # rainy
        '/vepfs_for_algorithm_from_nas/nas_fsd2/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/trainval_pkl_obj/train_20240607_data_bevfusion_7v_resize_v5_subcategories/train_smallvehicle_1678097_cone_606738_emotorbicyclist_270486_middletruck_214698_bigtruck_214528.pkl'
    ],
    resample_factor = [1.0, 6.0, 3.0],
    output='object_resample.pkl'
)