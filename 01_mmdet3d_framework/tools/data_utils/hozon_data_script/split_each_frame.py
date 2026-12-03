from pathlib import Path
import shutil

camera_names = [
    'fisheye_front','front', 'left_back', 'left_front', 'point_cloud_128',
    'rear', 'right_back', 'right_front'
]


def get_each_frame_id(date_folder):
    frame_folder=[]
    folder_list = sorted(list(Path(date_folder).iterdir()))
    for foldername in folder_list:
        if 'point_cloud_128' in str(foldername):
            frame_folder.append(str(foldername).split('/')[-1].replace('point_cloud_128_frame_','').split('.')[0])
    # print(frame_folder)
    return frame_folder

def folder_split_to_each_frame(date_folder, frame_folder):
    filenames = sorted(list(Path(date_folder).iterdir()))
    frame_folder_list = []
    for frame_name in frame_folder:
        frame_folder_one = []
        frame_id = frame_name.split('_')[0]

        for camera_name in camera_names:
            camera_file = '{}_frame_{}_'.format(camera_name,frame_id)
            for filename in filenames:
                if camera_file in str(filename):
                    frame_folder_one.append(str(filename))
                    filenames.remove(filename)
        print(frame_folder_one)
        frame_folder_list.append(frame_folder_one)
    return frame_folder_list

def copy_new_folder(dst_root, date_folder, frame_folder_list, frame_folder):
    
    for frame_folder_one, dst_frame_folder_ in zip(frame_folder_list, frame_folder):
        dst_path = Path(dst_root, date_folder, dst_frame_folder_)
        dst_path.mkdir(parents=True, exist_ok=True)
        for frame in frame_folder_one:
            shutil.copy(frame, dst_path)
    


if __name__ == '__main__':
    date_folder='/media/lengjing/hozon_data/hozon_dataset_origin/data_hozon/data_0617_static_org/data_1'
    frame_folder = get_each_frame_id(date_folder)

    frame_folder_list = folder_split_to_each_frame(date_folder,frame_folder)
    dst_root='/media/lengjing/hozon_data/hozon_dataset_origin/data_hozon/data_test'
    date_folder='data_1'
    copy_new_folder(dst_root, date_folder,frame_folder_list, frame_folder)