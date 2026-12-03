import psutil
import cv2
import random
import os

def check_cache_ram(img_file, all_data_num, safety_margin=0.1):
    # Check image caching requirements vs available memory
    b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
    n = min(all_data_num, 100)  # extrapolate from 30 random images
    for _ in range(n):
        im = cv2.imread(random.choice(im_files))  # sample image
        ratio = 1  # max(h, w)  # ratio
        b += im.nbytes * ratio ** 2
    mem_required = b * all_data_num / n  # GB required to cache dataset into RAM
    mem = psutil.virtual_memory()
    cache = mem_required * (1 + safety_margin) < mem.available  # to cache or not to cache, that is the question
    print("mem.available : ", mem.available)
    print("mem_required", mem_required)
    print("cache", cache)
    cache_num = mem.available / (b / n)
    print("cache_num", cache_num)

    return cache

if __name__ == "__main__":
    image_data = '/nas_fsd3/wsy/code/Tlr_Sequence/bag_data/EP40-0S-39_EP40_MDC_0430_0918_2023-09-20-06-41-39_73/camera_venc_encoded_mbuf_73'
    image_lists = os.listdir(image_data)
    all_data_num = len(image_lists)
    im_files = []
    for image_name in image_lists:
        im_files.append(os.path.join(image_data, image_name))
    check_cache_ram(im_files, all_data_num)
    