json_file='train_data_bevfusion_7v_resize_v0_0205.json'

# python tools_pnx/create_data_pnx.py "pnx_obj" \
#     --root-path ./data/pnx_obj_demo \
#     --json-file ${json_file} \
#     --dbinfos_type None

python tools_pnx/data_utils/pnx_data_script/combine_pkl_obj.py \
    --root-path ./data/pnx_obj_demo \
    --json-file ${json_file}




            
