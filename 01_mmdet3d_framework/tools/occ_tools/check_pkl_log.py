import mmengine
import mmcv
from mmengine.fileio import get
import os
import sys

pkl_path = "data/occ_data/trainval_pkl_occ/train_20240309/"
# pkl_file = pkl_path + "train_smallvehicle_686862_cone_193865_bicyclist_144990_bigvehicle_143670_bicycle_91395.pkl"
# pkl_file = pkl_path + "val_smallvehicle_33735_cone_11602_bigvehicle_7504_bicyclist_7433_bicycle_3446.pkl"
pkl_file = "/vePFS_test/vepfs_fsd/huwenbo/dl_framework_mmdetection3d_Orin/data/occ_data/trainval_pkl_obj/train_20240309/train_smallvehicle_686862_cone_193865_bicyclist_144990_bigvehicle_143670_bicycle_91395.pkl"
# pkl_file = "/vePFS_test/vepfs_fsd/huwenbo/dl_framework_mmdetection3d_Orin/data/occ_data/trainval_pkl_obj/train_20240309/val_smallvehicle_33735_cone_11602_bigvehicle_7504_bicyclist_7433_bicycle_3446.pkl"

def check_pkl(path, start, end):
    data = mmengine.load(path)
    print(len(data['data_list']))
    data_use = []
    path, filename = os.path.split(pkl_file)
    filename = "{}_{}_{}_new.pkl".format(filename.split(".")[0], start, end)
    save_path = path + "/" + filename
    fp = open("log_{}_{}.txt".format(start, end), 'w')
    # print(save_path)
    for i, item in enumerate(data['data_list'][start:end]):
        is_use=True
        if i % 100 == 0:
            print("{}/{}, {}_{}".format(i + start, len(data['data_list']), start, end))
            fp.writelines("{}/{}, {}_{}\n".format(i + start, len(data['data_list']), start, end))
        for img_name, img_content in item['images'].items():
            img_path = str(img_content['img_path'])
            img_byte = get(img_path, backend_args=None)
            try:
                img_data = mmcv.imfrombytes(img_byte, flag='color', backend='pillow', channel_order='rgb')
            except:
                print("error: ", img_path)
                fp.writelines("error: {}\n".format(img_path))
                is_use = False
                break
        if is_use:
            data_use.append(item)

    print("use: {}/{}".format(len(data['data_list'][start:end]), len(data_use)))
    fp.close()
    #converted_data_info = dict(metainfo=data['metainfo'], data_list=data_use)
    #mmengine.dump(converted_data_info, save_path, 'pkl')

if len(sys.argv) != 3:
    print("usage python {} start end".format(sys.argv[0]))
    sys.exit(0)

start = int(sys.argv[1])
end = int(sys.argv[2])
# start = 0
# end = 2000
#149529 149526
# 7647
print(start, end)
check_pkl(pkl_file, start, end)