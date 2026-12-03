set -x
export PYTHONPATH=`pwd`:$PYTHONPATH


# ########################################### hozon ############################

json_file='bevfusion_merge_20240204_subcategories.json'
# python -u tools/create_data.py hozon_obj \
#             --root-path ./data/hozon \
#             --json-file ${json_file} \
#             --dbinfos_type None

python tools/data_utils/hozon_data_script/combine_pkl_obj.py \
            --root-path ./data/hozon_merge_20240204_subcategories \
            --json-file ${json_file}




            
