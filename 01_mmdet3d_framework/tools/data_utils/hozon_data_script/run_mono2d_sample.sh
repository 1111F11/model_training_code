root_path=/media/lengjing/data/bag_data_process/sample_data
dst_path=/media/lengjing/data/2d_mono/hozon_mono_2d/test
folder_name=2022_0621_for_obstacle
sensor_type=front_narraw
python sample_for_2dmono.py \
    --root_path ${root_path} \
    --date_folder ${folder_name} \
    --choose_sensor_type ${sensor_type} \
    --dst_path ${dst_path} \
    --dst_folder ${folder_name}_${sensor_type}
