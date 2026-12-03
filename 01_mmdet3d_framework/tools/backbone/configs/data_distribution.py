data_root = 'data/lane_occ_objclass16_merged/train_0429'

run_steps = [
    'get_object_distribution'
]

get_object_distribution = dict(
    type='GetDatasetDistribution',
    filepath='data/bevfusion_subcategories/bevfusion_dataset2_subcategories/hozon/trainval_pkl_obj/train_20240329_data_bevfusion_7v_resize_v5_subcategories/train_smallvehicle_1518752_cone_520639_emotorbicyclist_266398_middletruck_196759_minibus_191038.pkl',
    data_distribution=dict(type='ObjectDistribution')
)