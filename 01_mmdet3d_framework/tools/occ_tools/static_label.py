import os
import glob
import random
import numpy as np
from collections import defaultdict
import sys

occ_data_path = "data/occ_data/anno_occ_25d_without_obj"
bag_list = glob.glob(os.path.join(occ_data_path, "**", '*.bag'), recursive=True)
mcap_list = glob.glob(os.path.join(occ_data_path, "**", '*.mcap'), recursive=True)
print("bag num: ", len(bag_list))

select_npy_list = []
for bag_path in bag_list:
    label_file_path = os.path.join(bag_path, "label_file")
    npy_list = glob.glob(label_file_path + "/*.npy")
    if len(npy_list) == 0:
        print(label_file_path)
        continue
    random_path = random.choice(npy_list)
    select_npy_list.append(random_path)

print(len(select_npy_list))

num_dict = defaultdict(int)
select_npy_list = random.sample(select_npy_list, 2000)
for i, npy_path in enumerate(select_npy_list):
    data = np.load(npy_path)
    occ_label = data[:,:,0].astype(np.int32).reshape(-1)
    min_l = occ_label.min()
    max_l = occ_label.max()
    for l in range(min_l, max_l + 1):
        nums = (occ_label == l).sum()
        num_dict[l] += nums

num_dict_nonzero = {}
print("original kev,val: ")
for key, val in num_dict.items():
    print(key, val)
    if val != 0:
        num_dict_nonzero[key] = val

print()
print("nonzero kev,val: ")
min_val = 100.
for key, val in num_dict_nonzero.items():
    print(key, val)
    num_dict_nonzero[key] = 1. / val
    min_val = min_val if min_val < num_dict_nonzero[key] else num_dict_nonzero[key]

for key, val in num_dict_nonzero.items():
    num_dict_nonzero[key] /= min_val

print()
print("weights: ")
for key, val in num_dict.items():
    if val == 0:
        print(key, val)
    else:
        print(key, num_dict_nonzero[key])
