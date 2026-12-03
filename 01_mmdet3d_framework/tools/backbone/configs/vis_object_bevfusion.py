data_root = "data/lane_occ_objclass16_merged/20240331_1723"

run_steps = [
    'resample_object_bevfusion'
]


resample_object_bevfusion = dict(
    step_type="resample_object",
    filepath="/nas_fsd/lengjing/code/dl_framework_bevfusion/data/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/trainval_pkl_obj/train_20240329_data_bevfusion_7v_resize_v5_subcategories/train_smallvehicle_1518752_cone_520639_emotorbicyclist_266398_middletruck_196759_minibus_191038.pkl",
    output="object_bevfusion_resample.pkl",
    resample_conf={
        "pedestrian": 593669,
        "emotorbicycle": 384082,
        "tricyclist": 374408,
        "minitruck": 200073,
        "bigbus": 187059,
        "cyclist": 163047,
        "crashbarrels": 163047,
        "bicycle": 163047,
        "waterhorse": 163047,
        "middlebus": 163047,
    },
    balance_conf={
        "cyclist": 163047,
        "crashbarrels": 163047,
        "bicycle": 163047,
        "waterhorse": 163047,
        "middlebus": 163047,
    },
)

