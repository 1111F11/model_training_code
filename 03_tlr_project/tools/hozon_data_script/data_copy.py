from pathlib import Path
import shutil
import os
from json_utils import get_anno
image_folder = 'data/bad_case/bad_case_1152x544'

def copyfile(image_folder, src_json_file, dst_json_file):
    filenames=[]
    for img_path in list(Path(image_folder).iterdir()):
        filename=str(img_path).split('/')[-1].split('w',1)[1]
        # shutil.copyfile(src_path, dst_folder+'/'+img_path.name)
        filenames.append(filename)
    get_anno(src_json_file, filenames, dst_json_file)

if __name__ == '__main__':
    root_dir = 'data/hozon_mono_2d/images'
    src_josn_file = 'data/hozon_mono_2d/annotations/driving/2022_08_22_7v_3w/val_2022_08_22_7v_3w.json'
    image_folder = 'data/hozon_mono_2d/bad_case/pick/bad_case_import'
    dst_json_file = 'data/hozon_mono_2d/bad_case/pick/annotations'
    copyfile(image_folder, src_josn_file, dst_json_file+'/bad_case_import.json')