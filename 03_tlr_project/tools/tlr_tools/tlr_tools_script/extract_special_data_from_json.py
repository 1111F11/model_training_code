import os
import json
import cv2
from multiprocessing import Process, Manager, cpu_count

def process_data(json_infos, data_folder, save_folder, process_id, start_index, end_index, result):
    for index in range(start_index, end_index):
        train_info = json_infos[index]
        json_name = train_info[1]
        folder_name = train_info[0]
        if 'clear' not in folder_name:
            continue
        save_folder_child = os.path.join(save_folder, folder_name)
        os.makedirs(save_folder_child, exist_ok=True)


        json_path = os.path.join(data_folder, folder_name, json_name)
        with open(json_path, 'r') as f:
            label_infos = json.load(f)
            for label_index, label_info in enumerate(label_infos):
                if label_index % 10 !=0:
                    continue
                label_values = list(label_info.items())[0][1]
                seqlabels = label_info['label_info']
                if seqlabels[0]== 'ignore' and seqlabels[1]== 'ignore' and seqlabels[2]== 'ignore':
                    continue
                elif seqlabels[0]== 'ignore' or seqlabels[1]== 'ignore' or seqlabels[2]== 'ignore':
                    for label_value in label_values:
                        image_71 = label_value['image_71']
                        image_73 = label_value['image_73']
                        print("image drop, name is: ", json_path)
                        image_71_path = os.path.join(data_folder, folder_name, 'camera-71', image_71)
                        image_73_path = os.path.join(data_folder, folder_name, 'camera-73', image_73)
                        img_71 = cv2.imread(image_71_path)
                        img_73 = cv2.imread(image_73_path)

                        concat_image = cv2.hconcat([img_71, img_73])  
                        label_info = " , ".join(seqlabels)
                        cv2.putText(concat_image, label_info, (100, 1500 ), cv2.FONT_HERSHEY_SIMPLEX, 5, (255,255,0), 5)

                        # 保存拼接后的图像  
                        output_path = os.path.join(save_folder_child, image_71)
                        cv2.imwrite(output_path, concat_image)  
                       
                    # 这里可以添加你的处理逻辑
        print(train_info, "检查完成")         
    result.append(process_id)

def main():
    label_data_root = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/label_data_tlr_orin/combine_mdc&orin&case&special_5.23.json'
    data_folder = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/data/Hozon_Dataset/'
    save_folder = '/vepfs_for_algorithm_from_nas/nas_fsd/vePFS_test/vepfs_fsd/nas_fsd3/wsy/code/Tlr_Sequence/model_inference_result/vis_special_image'
    os.makedirs(save_folder, exist_ok=True)

    with open(label_data_root, 'r') as fjson:
        json_infos = json.load(fjson)
    
    train_jsons = json_infos["train_mdoel"]
    test_jsons = json_infos["eval_mdoel"]

    # 自定义进程数
    num_processes = 1  # 你可以根据需要设置进程数
    manager = Manager()
    result = manager.list()
    processes = []
    # 创建多个进程
    for i in range(num_processes):
        start_index = i * len(train_jsons) // num_processes
        end_index = (i + 1) * len(train_jsons) // num_processes
        p = Process(target=process_data, args=(train_jsons, data_folder, save_folder, i, start_index, end_index, result))
        processes.append(p)
        p.start()

    # 等待所有进程结束
    for p in processes:
        p.join()

    # 打印处理完成的进程id
    print(result)

  
if __name__ == "__main__":
    main()

