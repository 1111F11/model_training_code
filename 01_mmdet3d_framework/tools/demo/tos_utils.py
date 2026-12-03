import os
import time
from tqdm import tqdm
from datetime import datetime
import tos
import cv2
import json
import random
import numpy as np
import mmcv
from io import BytesIO
import open3d as o3d
import tempfile
import struct
import argparse
from multiprocessing import Pool

class TosDataHandler:
    def __init__(self):
        # TOS client setup
        ak = 'REDACTED_VOLC_AK'
        sk = 'REDACTED_VOLC_SK'
        endpoint = 'tos-vpc.autodriving.volcengine.com'
        region = 'cn-shanghai-selfdriving'
        client = tos.TosClientV2(ak, sk, endpoint, region)
        self.tos_client = client
    
    def get_bucket_name(self, tos_path):
        # for example: tos-auto://bevfusion-data/occ_data/
        return tos_path.split(':', 1)[1].lstrip('/').split("/", 1)[0]
    
    def get_object_key(self, tos_path):
        # for example: tos-auto://bevfusion-data/occ_data/
        return tos_path.split(':', 1)[1].lstrip('/').split("/", 1)[1]

    def read_file(self, tos_path):
        bucket_name = self.get_bucket_name(tos_path)
        object_key = self.get_object_key(tos_path)
        try_times = 0
        while True:
            try:
                try_times += 1
                resp = self.tos_client.get_object(bucket=bucket_name, key=object_key)
                assert resp.status_code == 200, resp.status_code
                return resp.read()
            except:
                print(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - read error, try after 10s: {tos_path}, try times: {try_times}')
                time.sleep(10)

        return resp.read()
    
    def put_file(self, tos_path, content):
        bucket_name = self.get_bucket_name(tos_path)
        object_key = self.get_object_key(tos_path)
        try_times = 0
        while True:
            try:
                try_times += 1
                resp = self.tos_client.put_object(bucket=bucket_name, key=object_key, content=content)
                assert resp.status_code == 200, resp.status_code
                return True
            except:
                print(f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} - put error, try after 10s: {tos_path}, try times: {try_times}')
                time.sleep(10)
        return True

    # PCD processing functions
    def read_pcd(self, tos_path):
        pts_bytes = self.read_file(tos_path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pcd") as tmp:
            tmp.write(pts_bytes)
            pcd_file = tmp.name # Get the path of the temporary file
        pcd = o3d.t.io.read_point_cloud(pcd_file)
        os.remove(pcd_file)
        
        return pcd
    
    def put_pcd(self, tos_path, pcd):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pcd") as tmp:
            pcd_file = tmp.name # Get the path of the temporary file
            o3d.t.io.write_point_cloud(pcd_file, pcd)
            
        with open(pcd_file, 'rb') as f:
            content = f.read()
        
        os.remove(pcd_file)
        
        return self.put_file(tos_path, content)

    def read_pcd_bin(self, tos_path, dim=4):
        pts_bytes = self.read_file(tos_path)
        pcd_arr = np.frombuffer(pts_bytes, dtype=np.float32).reshape((-1, dim))

        return pcd_arr

    def put_pcd_bin(self, tos_path, pcd):
        data_bytes = pcd.reshape(-1).tobytes()
        
        return self.put_file(tos_path, data_bytes)

    def process_pcd(self, pcd):
        point_xyz = pcd.point['positions'].numpy()
        point_intensity = pcd.point['intensity'].numpy()
        if (point_intensity.max() > 1):
            point_intensity = point_intensity / 255.
        points = np.concatenate((point_xyz, point_intensity), axis=1)
        points = points.reshape(-1, 4).astype(np.float32)
        
        return points

    # Image processing functions
    def read_img(self, tos_path):
        img_byte = self.read_file(tos_path)
        img = mmcv.imfrombytes(
            img_byte,
            flag='color',
            backend='cv2',
            channel_order='bgr')
        return img

    # Convert the img to byte stream using OpenCV's imencode function
    def put_img(self, tos_path, img):
        is_success, buffer = cv2.imencode('.' + tos_path.split('.')[-1], img)
        content = BytesIO(buffer).getvalue() # Get the byte stream from BytesIO object
        
        return self.put_file(tos_path, content)

    def cp_file(self, src, tgt):
        bucket_name = self.get_bucket_name(tgt)
        object_key = self.get_object_key(tgt)
        bucket_name_src = self.get_bucket_name(src)
        object_key_src = self.get_object_key(src)
        resp = self.tos_client.copy_object(bucket=bucket_name, key=object_key, src_bucket=bucket_name_src, src_key=object_key_src)
        assert resp.status_code == 200, resp.status_code
        
        return True

    def read_txt(self, tos_path):
        return self.read_file(tos_path).decode("utf-8")
    
    def read_json(self, tos_path):
        return json.loads(self.read_file(tos_path).decode('utf-8'))
    
    def put_json(self, tos_path, data):
        content = json.dumps(data).encode('utf-8')
        
        return  self.put_file(tos_path, content)
        
    def put_txt(self, tos_path, text):
        text_bytes = text.encode('utf-8')
        
        return self.put_file(tos_path, text_bytes)

    def get_object_to_file(self, tos_path, file_path):
        bucket_name = self.get_bucket_name(tos_path)
        object_key = self.get_object_key(tos_path)
        try_times = 0
        while True:
            try:
                resp = self.tos_client.get_object_to_file(bucket=bucket_name, key=object_key, file_path=file_path)
                assert resp.status_code == 200, resp.status_code
                return True
            except:
                try_times += 1
                if try_times >= 2:
                    raise RuntimeError('failed to load from tos')
                print(f'error, try again: {object_key}')
        
    def put_object_from_file(self, tos_path, file_path):
        bucket_name = self.get_bucket_name(tos_path)
        object_key = self.get_object_key(tos_path)

        try_times = 0
        while True:
            try:
                resp = self.tos_client.put_object_from_file(bucket=bucket_name, key=object_key, file_path=file_path)
                assert resp.status_code == 200, resp.status_code
                return True
            except:
                try_times += 1
                if try_times >= 2:
                    raise RuntimeError('failed to load from tos')
                print(f'error, try again: {object_key}')

    def put_npy(self, tos_path, arr):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as tmp:
            npy_file = tmp.name # Get the path of the temporary file
            np.save(npy_file, arr)
        with open(npy_file, 'rb') as f:
            content = f.read()
        os.remove(npy_file)
        
        return self.put_file(tos_path, content)
    
    def read_npy(self, tos_path):
        npy_bytes = self.read_file(tos_path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".npy") as tmp:
            tmp.write(npy_bytes)
            npy_file = tmp.name # Get the path of the temporary file
        data = np.load(npy_file)
        os.remove(npy_file)
        
        return data

    def lsd_cmd(self, name):
        cmd = f"rclone lsd {name}"
        response = os.popen(cmd).read().strip()
        if response == '':
            return []
        else:
            return [os.path.join(name, e.split()[4]) for e in response.split('\n')]

    def ls_cmd(self, name, suffixes=[]):
        cmd = f"rclone ls {name}" + (f" | grep {' '.join([f'-e {s}' for s in suffixes])}" if len(suffixes) > 0 else "")
        response = os.popen(cmd).read().strip()
        if response == '':
            return []
        else:
            return [os.path.join(name, e.split()[1]) for e in response.split('\n')]

    def ls(self, tos_path, suffixes=[]):
        tos_name = tos_path.split(':')[0]
        bucket_name = self.get_bucket_name(tos_path)
        object_key = self.get_object_key(tos_path)
        resp = self.tos_client.list_objects(bucket=bucket_name, prefix=object_key)
        assert resp.status_code == 200, resp.status_code
        total_list = [os.path.join(tos_name + '://' + bucket_name, e.key) for e in resp.contents]
        ret_list = []
        for e in total_list:
            flag = True
            for suffix in suffixes:
                if suffix not in e:
                    flag = False
            if flag:
                ret_list.append(e)
        return ret_list

    def exist(self, tos_path):
        cmd = f"rclone lsf {tos_path} | wc -l "
        return os.popen(cmd).read().strip() != '0'

def is_exist_tos_file(tos_path):
    cmd = f"rclone lsf {tos_path} | wc -l "
    return os.popen(cmd).read().strip() != '0'
    
def process_img(img):
    scaled_img = mmcv.imrescale(img, 0.5, interpolation='bilinear')
    return scaled_img

def custom_draw_geometry(pc_arr):
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(pc_arr[:,:3])
    if pc_arr.shape[1] == 4:
        labels = np.squeeze(pc_arr[:, 3:4]).astype(int)
        # point_cloud.colors=o3d.utility.Vector3dVector(gt_colors_v2_4[labels, :3] / 255)
    elif pc_arr.shape[1] == 6:
        point_cloud.colors=o3d.utility.Vector3dVector(pc_arr[:, 3:6] / 255)

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(point_cloud)
    render_option = vis.get_render_option()
    render_option.point_size = 4
    render_option.background_color = np.asarray([0, 0, 0])
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    tos_data_handler = TosDataHandler()
    # name = 'tos-auto:bevfusion-data/data/multimodal_data/data_10hz/ORIN_v2305053714/produce_20240125/urban_data_20231101/EP41-ORIN-0S09-00G_20240125_000000/EP41-ORIN-0S09-00G_EP41_ORIN_02.09.05_1121_20231101-003407_19.mcap/label_file/1698798848200802816/hesai-lidar-1698798848.200778961.pcd'
    # pcd = tos_data_handler.read_pcd(name)
    # name = 'tos-auto:bevfusion-data/occ_data/test/hesai-lidar-1698798848.200778961.pcd'
    # tos_data_handler.put_pcd(name, pcd)
    # processed_pcd = tos_data_handler.process_pcd(pcd)
    # custom_draw_geometry(processed_pcd)


    # name = 'tos-auto:bevfusion-data/occ_data/test/hesai-lidar-1698798848.200778961.bin'
    # pcd_arr = tos_data_handler.read_pcd_bin(name)
    # custom_draw_geometry(pcd_arr)
    # name = 'tos-auto:bevfusion-data/occ_data/test/hesai-lidar-1698798848.200778961_copy.bin'
    # tos_data_handler.put_pcd_bin(name, pcd_arr)


    # name = 'tos-auto:bevfusion-data/data/multimodal_data/data_10hz/ORIN_v2305053714/produce_20240125/urban_data_20231101/EP41-ORIN-0S09-00G_20240125_000000/EP41-ORIN-0S09-00G_EP41_ORIN_02.09.05_1121_20231101-003407_19.mcap/label_file/1698798848200802816/camera-71-1698798848.166945934.jpg'
    # img = tos_data_handler.read_img(name)
    # name = 'tos-auto:bevfusion-data/occ_data/test/camera-71-1698798848.166945934.jpg'
    # tos_data_handler.put_img(name, img)

    # src = 'tos-auto:bevfusion-data/occ_data/test/hesai-lidar-1698798848.200778961.pcd'
    # tgt = 'tos-auto:bevfusion-data/occ_data/test/hesai-lidar-1698798848.200778961_copy2.pcd'
    # tos_data_handler.cp_file(src, tgt)

    # name = 'tos-auto:bevfusion-data/data/multimodal_data/data_10hz/ORIN_v2305053714/produce_20240125/urban_data_20231101/EP41-ORIN-0S09-00G_20240125_000000/EP41-ORIN-0S09-00G_EP41_ORIN_02.09.05_1121_20231101-003407_19.mcap/global_imu_pose.txt'
    # content = tos_data_handler.read_file(name)
    # name = 'tos-auto:bevfusion-data/occ_data/test/global_imu_pose.txt'
    # tos_data_handler.put_file(name, content)

    # name = 'tos-auto:bevfusion-data/occ_data/test/st-lidar_mc-1698799212.300212992.bin'
    # content = tos_data_handler.read_file(name)
    # name = 'tos-auto:bevfusion-data/occ_data/test/st-lidar_mc-1698799212.300212992_copy.bin'
    # tos_data_handler.put_file(name, content)

    # name = 'tos-auto:bevfusion-data/occ_data/test/val_smallvehicle_11949_cone_4025_bigvehicle_3692_waterhorse_1261_bicyclist_832.pkl'
    # path = 'data/occ_data/pkl/pkl_occ/combine_occ_edge_val/anno_edge_25d_with_obj/val_smallvehicle_11949_cone_4025_bigvehicle_3692_waterhorse_1261_bicyclist_832.pkl'
    # tos_data_handler.put_object_from_file(name, file_path=path)
    # name = 'tos-auto:bevfusion-data/occ_data/test/val_smallvehicle_11949_cone_4025_bigvehicle_3692_waterhorse_1261_bicyclist_832.pkl'
    # path = 'data/test/val_smallvehicle_11949_cone_4025_bigvehicle_3692_waterhorse_1261_bicyclist_832.pkl'
    # tos_data_handler.get_object_to_file(name, file_path=path)

    # name = 'tos-auto:bevfusion-data/data/multimodal_data/data_10hz/ORIN_v2305053714/produce_20240125/urban_data_20231101/EP41-ORIN-0S09-00G_20240125_000000/EP41-ORIN-0S09-00G_EP41_ORIN_02.09.05_1121_20231101-003407_19.mcap/label_file/1698798848200802816/'
    # content = tos_data_handler.ls(name)
    # print(content)

    name = 'tos-auto:bevfusion-data/occ_data/test/'
    content = tos_data_handler.lsd_cmd(name)
    print(content)

    # name = 'tos-auto:bevfusion-data/data/multimodal_data/data_10hz/ORIN_v2305053714/produce_20240125/urban_data_20231101/EP41-ORIN-0S09-00G_20240125_000000/EP41-ORIN-0S09-00G_EP41_ORIN_02.09.05_1121_20231101-003407_19.mcap/label_file/1698798848200802816/camera-71-1698798848.166945934qq.jpg'
    # content = tos_data_handler.exist(name)
    # print(content)

    # name = 'tos-auto:unlabeled-data/end_to_end/ORIN_v2311459866/produce_20240712/ROC_100_data_20240604/EP41-ORIN-0S14-00G_20240604_091936/EP41-ORIN-0S14-00G_FULL_MCAP_02.22.03_20240422-214805_40.mcap/label_file/1713822541941474676/1713822541941474676_occ25d.npy'
    # arr = tos_data_handler.read_npy(name)
    # name = 'tos-auto:bevfusion-data/occ_data/test/1713822541941474676_occ25d.npy'
    # tos_data_handler.put_npy(name, arr)