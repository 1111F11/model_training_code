import os
import glob
import random

occ_data_path = "data/occ_data/anno_occ_withoutobj_1440x512_25d"
bag_list = glob.glob(os.path.join(occ_data_path, "**", '*.mcap'), recursive=True)
print("bag num: ", len(bag_list))

select_png_list = []
for bag_path in bag_list:
    label_file_path = os.path.join(bag_path, "label_file")
    png_list = glob.glob(label_file_path + "/*.png")
    if len(png_list) == 0:
        print(label_file_path)
        continue
    random_path = random.choice(png_list)
    select_png_list.append(random_path)

print(len(select_png_list))
save_path = "select_jpg"

for i, png_path in enumerate(select_png_list):
    file_name = png_path.split("/")[-3] + "_" + png_path.split("/")[-1]
    dst_path = save_path + "/" + file_name
    cmd_str = "cp {} {}".format(png_path, dst_path)
    print("{}/{}".format(i, len(select_png_list)))
    os.system(cmd_str)