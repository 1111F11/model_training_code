import json
from pathlib import Path
from projects.mmdet3d_plugin.utils.hozon_data_script.data_converter.hozon_data_utils import parse_args
import os
def txt_to_json(file_txt, result_dir):
    if Path(file_txt).stem == '.DS_Store':
        return
    with open(file_txt, 'r') as f:
        content = f.read()
    
    results = content.split('\n')[1:]
    # print(results)

    for result in results:
        if len(result.split("\t", 2)) != 3:
            continue
        dict = json.loads(result.split("\t", 2)[2])
        timestamp = result.split("\t", 2)[1].strip(".zip")
        dict["url"] = timestamp

        Path(result_dir).mkdir(parents=True, exist_ok=True)

        json_txt = result_dir + '/' + timestamp + '.json'
        with open(json_txt, 'w') as f:
            f.write(json.dumps(dict, indent=2))

if __name__ == '__main__':
    args = parse_args()
    # root_dir = '/media/hozon/cyp_hard_disk/data_hozon/training_data/anno_txt/data_0218' # txt folder
    # dst_dir = '/media/hozon/cyp_hard_disk/data_hozon/training_data/anno/data_0218' # json folder
    # root_dir = './data/hozon_dataset/anno_txt/2022_0302_road_baidu1'
    # dst_dir = './data/hozon_dataset/anno/2022_0302_road_baidu1'
    root_path = args.root_path
    date_folder = args.date_folder
    src_dir = os.path.join(root_path, 'anno_txt', date_folder)
    dst_dir = os.path.join(root_path, 'anno', date_folder)
    for filename in list(Path(src_dir).iterdir()):
        txt_to_json(str(filename), dst_dir)