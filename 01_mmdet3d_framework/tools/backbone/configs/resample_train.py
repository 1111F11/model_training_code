import os.path as osp

data_root = "data/lane_occ_objclass16_merged/train_0420"

run_steps = [
    'resample_lane',
    'resample_occ',
    'resample_object_onlycamera',
    'resample_object_bevfusion',
    'concatenate_object',
    'merge_object_lane_occ',
]

run_steps = [
    'resample_lane',
    'merge_object_lane_occ',
]

resample_lane = dict(
    filepath="/root/huangbin/workspace/dl_framework_bevfusion-hb-v6-dev/data/hozon/trainval_pkl/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414/sync/trainval_pkl_bevlane_hdmap_lidar_v103_arrowsplit_roadedge_v3_1212_fix_20240414_rpc_obst_miss_obst_occulsion_filter_remapping_noempty_add_hdmap_add_lidar_norepeat.pkl",
    output="lane_resample.pkl",
    resample_factor=0.3,
)

resample_occ = dict(
    filepath='/nas_fsd/lengjing/code/dl_framework_bevfusion/data/occ_data/trainval_pkl_occ/train_20240412/train_smallvehicle_491025_cone_143829_bigvehicle_129454_bicyclist_76561_bicycle_48265.pkl',
    output='occ_resample.pkl',
    resample_factor = 1.5,
)

resample_object_onlycamera = dict(
    step_type="resample_object",
    filepath="data/bevfusion_subcategories/bevfusion_dataset_onlycamera_subcategories/hozon_data/trainval_pkl_obj/bevfusion_onlycamera_7v_datr3d_data_alldata_subcategories_v1/train_smallvehicle_5564336_cone_3377418_pedestrian_1275969_emotorbicyclist_1257540_minibus_668934.pkl",
    output='object_onlycamera_resample.pkl',
    resample_conf={
        "smallvehicle": 614127 * 0.2,
        "minibus": 346735 * 0.2,
        "middletruck": 324947 * 0.2,
        "emotorbicyclist": 314170 * 0.2,
        "cone": 305525 *0.8,
        "pedestrian": 229524,
        "bigtruck": 225256,
        "emotorbicycle": 140049,
        "tricyclist": 139544,
        "minitruck": 108346,
        "bigbus": 81195,
        "cyclist": 70621,
        "crashbarrels": 65638,
        "bicycle": 62186,
        "waterhorse": 59258,
        "middlebus": 48522,
    },
    balance_conf={
        # "middlebus": 81195,
    },
)

resample_object_bevfusion = dict(
    step_type="resample_object",
    filepath="data/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/trainval_pkl_obj/train_20240329_data_bevfusion_7v_resize_v5_subcategories/train_smallvehicle_1518752_cone_520639_emotorbicyclist_266398_middletruck_196759_minibus_191038.pkl",
    output='object_bevfusion_resample.pkl',
    resample_conf={
        "smallvehicle": 198511 * 0.5,
        "minibus": 95336 * 0.8,
        "middletruck": 94846 * 0.8,
        "bigtruck": 73604 * 0.8,
        "emotorbicyclist": 72769 * 0.8,
        "cone": 68415 * 0.8,
        "pedestrian": 55992,
        "emotorbicycle": 34905,
        "tricyclist": 33836,
        "bigbus": 14770,
        "cyclist": 14422,
        "minitruck": 12918,
        "crashbarrels": 9147,
        "bicycle": 7643,
        "middlebus": 6085,
        "waterhorse": 5740,
    },
    balance_conf={
        "crashbarrels": 14422,
        "cyclist": 68415,
        "minitruck": 68415,
        "bicycle": 33836,
        "middlebus": 68415,
        "waterhorse": 14422,
    },
)

concatenate_object = dict(
    step_type="concatenate",
    data_type="object",
    filepaths=[
        osp.join(data_root, "object_onlycamera_resample.pkl"),
        osp.join(data_root, "object_bevfusion_resample.pkl"),
    ],
    output='object_concated.pkl'
)

merge_object_lane_occ = dict(
    # object_path=osp.join(data_root, "object_concated.pkl"),
    object_path='data/lane_occ_objclass16_merged/0409_lane_obj/object_concated.pkl',
    lane_path=osp.join(data_root, "lane_resample.pkl"),
    # occ_path=osp.join(data_root, "occ_resample.pkl"),
    occ_path='data/lane_occ_objclass16_merged/0409_lane_obj/occ_resample.pkl',
    resample_ratio=[1.0, 1.0, 1.0],
    output="final_merged.pkl",
)
