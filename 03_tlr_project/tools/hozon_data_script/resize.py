from pathlib import Path
import mmcv
root_path = '/home/lengjing/Documents/code/dl-framework-2d/data/2d_dataset/test/class_detection'
date_folder='HZ042_20221206'
src_path = root_path + '/images/' + date_folder
dst_path = root_path + '/images_resize/' + date_folder
Path(dst_path).mkdir(exist_ok=True, parents=True)
for folder in Path(src_path).iterdir():
    for subfolder in Path(folder).iterdir():
        for img_file in Path(subfolder).iterdir():
            print(str(img_file))
            img = mmcv.imread(str(img_file))
            scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
            dst_folder = Path(dst_path, folder.name, subfolder.name)
            print(str(dst_folder))
            dst_folder.mkdir(exist_ok=True, parents=True)
            
            mmcv.imwrite(scaled_img, subfolder.stem + '/' + img_file.stem +'.jpg')