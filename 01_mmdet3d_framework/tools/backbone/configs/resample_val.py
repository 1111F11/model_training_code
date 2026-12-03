import os.path as osp

data_root = "data/lane_occ_objclass16_merged/val_data"

run_steps = [
    'merge_object_lane_occ',
]

merge_object_lane_occ = dict(
    object_path='data/lane_occ_objclass16_merged/0409_lane_obj/object_bevfusion_resample.pkl',
    lane_path='data/lane_occ_objclass16_merged/0409_lane_obj/lane_resample.pkl',
    occ_path='data/lane_occ_objclass16_merged/0409_lane_obj/occ_resample.pkl',
    resample_number=[3000, 3000, 3000],
    output="lane_obj_occ_val.pkl",
)
