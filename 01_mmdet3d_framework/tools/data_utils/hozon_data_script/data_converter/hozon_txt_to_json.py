import json
from pathlib import Path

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
    root_dir = '/media/lengjing/data/hozon/data/data_0218/anno_txt' # txt folder
    dst_dir = '/media/lengjing/data/hozon/data/data_0218/anno' # json folder
    for filename in list(Path(root_dir).iterdir()):
        txt_to_json(str(filename), dst_dir)