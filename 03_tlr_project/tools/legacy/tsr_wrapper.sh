config_file=/root/wsy/workspace/TSR/dl-framework-2d/projects_2d/configs/Tsr_Pole/yolo_base_tsr_hozon.py
json_out_folder=/root/wsy/workspace/TSR/dl-framework-2d/wrapper_output
exper_name2=exercise
checkpoint=/root/wsy/workspace/TSR/dl-framework-2d/work_dirs/TSR#5.29#TSR_CLEAN_CROP73@2023-5-29-18-49_finetune/latest.pth
# #######################
show_score_thr=0.4
# 无可视化结果
python3 /root/wsy/workspace/TSR/dl-framework-2d/tools/test_2d.py ${config_file} ${checkpoint} --format-only --eval-options jsonfile_prefix=${json_out_folder} show_score_thr=${show_score_thr}

# python3 /hozon/parsing_json.py

echo "Upload camera output finished."