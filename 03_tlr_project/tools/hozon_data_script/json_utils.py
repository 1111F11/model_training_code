import mmcv
import os
import numpy as np
from pathlib import Path
image_shape = (1920, 1080)
def concate_json(json_image, json_annotation):
    '''
    combine two json file
    '''
    image_dict = mmcv.load(json_image,file_format='json')
    anno_dict = mmcv.load(json_annotation, file_format='json')
    image_dict['annotations']=anno_dict
    mmcv.dump(image_dict, json_annotation,file_format='json')

def change_json_intent_800w(json_file, folder_name, new_json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_new = dict()
    anno_images = anno['images']
    anno_annos = anno['annotations']
    for i in range(len(anno_images)):
        anno_images[i]['file_name'] = anno_images[i]['file_name'].replace('800w','200w')
        anno_images[i]['height'] = 1080
        anno_images[i]['width'] = 1920
        anno_images[i]['id'] = folder_name + anno_images[i]['id']
    anno_new['images'] = anno_images

    for i in range(len(anno_annos)):
        anno_annos[i]['image_id'] = folder_name + '_' + anno_annos[i]['image_id']
        anno_annos[i]['bbox'] = [item*0.5 for item in anno_annos[i]['bbox']]
        anno_annos[i]['area'] = anno_annos[i]['area'] * 0.5
        anno_annos[i]['id'] = folder_name + '_800_' + str(anno_annos[i]['id'])

    anno_new['annotations'] = anno_annos
    anno_new['categories'] = anno['categories']
    mmcv.dump(anno_new, new_json_file,file_format='json')

def clip_box(input_box, image_shape):
    '''
    input_box: [x_left, y_left, w, h]
    image_shape: [width, height]
    '''
    box = input_box.copy()
    box[0] = np.clip(box[0], 0, image_shape[0]-1)
    box[1] = np.clip(box[1], 0, image_shape[1]-1)
    right = box[0] + box[2]
    if right > (image_shape[0]-1):
        box[2] = image_shape[0] - 1 - box[0]
    bottom = box[1] + box[3]
    if bottom > (image_shape[1]-1):
        box[3] = image_shape[1] - 1 - box[1]
    return box

def change_json_intent_800w_oldversion(json_file, folder_name, new_json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_new = dict()
    anno_images = anno['images']
    anno_annos = anno['annotations']
    
    for i in range(len(anno_images)):
        anno_images[i]['file_name'] = os.path.join(folder_name, '200w', anno_images[i]['file_name'].split('/')[-1])
        anno_images[i]['height'] = 1080
        anno_images[i]['width'] = 1920
        anno_images[i]['id'] = folder_name + '_' + anno_images[i]['id']
    anno_new['images'] = anno_images

    for i in range(len(anno_annos)):
        anno_annos[i]['image_id'] = folder_name + '_' + anno_annos[i]['image_id']
        anno_annos[i]['bbox'] = [item*0.5 for item in anno_annos[i]['bbox']]
        anno_annos[i]['bbox'] = clip_box(anno_annos[i]['bbox'], image_shape)
        anno_annos[i]['area'] = anno_annos[i]['bbox'][2] * anno_annos[i]['bbox'][3]
        anno_annos[i]['id'] = int(anno_annos[i]['id'])
        # anno_annos[i]["category_id"] = anno_annos[i]["category_id"] -1 # (change id for older version)
        if 'iscrowd' not in anno_annos[i]:
            anno_annos[i]['iscrowd'] = 0
        if 'isocclude' not in anno_annos[i]:
            anno_annos[i]['isocclude'] = 0

    anno_new['annotations'] = anno_annos
    anno_new['categories'] = anno['categories'].copy()
    # for i in range(len(anno['categories'])):
    #     anno_new['categories'][i]['id'] = anno['categories'][i]['id'] -1
    mmcv.dump(anno_new, new_json_file,file_format='json')

def change_json_intent_200w_oldversion(json_file, folder_name, new_json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_new = dict()
    anno_images = anno['images']
    anno_annos = anno['annotations']
    for i in range(len(anno_images)):
        anno_images[i]['file_name'] = os.path.join(folder_name, '200w', anno_images[i]['file_name'].split('/')[-1])
        anno_images[i]['id'] = folder_name + '_' + anno_images[i]['id']
        anno_images[i]['width'] = 1920
        anno_images[i]['height'] = 1080
    anno_new['images'] = anno_images

    for i in range(len(anno_annos)):
        anno_annos[i]['image_id'] = folder_name + '_' + anno_annos[i]['image_id']
        anno_annos[i]['id'] = int(anno_annos[i]['id'])
        anno_annos[i]['bbox'] = clip_box(anno_annos[i]['bbox'], image_shape)
        anno_annos[i]['area'] = anno_annos[i]['bbox'][2] * anno_annos[i]['bbox'][3]
        # anno_annos[i]["category_id"] = anno_annos[i]["category_id"] -1 # (change id for older version)
        if 'iscrowd' not in anno_annos[i]:
            anno_annos[i]['iscrowd'] = 0
        if 'isocclude' not in anno_annos[i]:
            anno_annos[i]['isocclude'] = 0

    anno_new['annotations'] = anno_annos
    anno_new['categories'] = anno['categories'].copy()
    # for i in range(len(anno['categories'])):
    #     anno_new['categories'][i]['id'] = anno['categories'][i]['id'] -1
    mmcv.dump(anno_new, new_json_file,file_format='json')

def change_json_intent_fisheye(json_file, folder_name, new_json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_new = dict()
    anno_images = anno['images']
    anno_annos = anno['annotations'].copy()
    for i in range(len(anno_images)):
        anno_images[i]['file_name'] = os.path.join(folder_name, anno_images[i]['file_name'].split('/')[-1])
        anno_images[i]['id'] = folder_name + '_' + str(anno_images[i]['id'])
    anno_new['images'] = anno_images

    for i in range(len(anno_annos)):
        anno_annos[i]['image_id'] = folder_name + '_' + str(anno_annos[i]['image_id'])
        anno_annos[i]['id'] = int(anno_annos[i]['id'])
        # anno_annos[i]["category_id"] = anno_annos[i]["category_id"] -1 # (change id for older version)
        if 'iscrowd' not in anno_annos[i]:
            anno_annos[i]['iscrowd'] = 0
        if 'isocclude' not in anno_annos[i]:
            anno_annos[i]['isocclude'] = 0


    anno_new['annotations'] = anno_annos
    anno_new['categories'] = anno['categories'].copy()
    # for i in range(len(anno['categories'])):
    #     anno_new['categories'][i]['id'] = anno['categories'][i]['id'] -1
    mmcv.dump(anno_new, new_json_file,file_format='json')

def change_name(old_name):
    if 'front_wide' in old_name:
        new_file_name = str(Path(old_name).parent) + '/' + Path(old_name).stem.split('.')[0] + '.resize.jpg'
    elif 'front_narrow' in old_name:
        new_file_name = str(Path(old_name).parent) + '/' + Path(old_name).stem.split('.')[0] + '.bev.jpg'
    else:
        new_file_name = old_name
    return new_file_name

def change_json_intent_class_det(json_file, folder_name, new_json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_new = dict()
    anno_images = anno['images']
    anno_annos = anno['annotations']
    
    for i in range(len(anno_images)):
        old_name = anno_images[i]['file_name']
        new_file_name = change_name(old_name)
        anno_images[i]['file_name'] = new_file_name
        anno_images[i]['id'] = new_file_name
        anno_images[i]['height'] = 1080
        anno_images[i]['width'] = 1920

    anno_new['images'] = anno_images

    for i in range(len(anno_annos)):
        if 'front_narrow' in anno_annos[i]['image_id'] or 'front_wide' in anno_annos[i]['image_id']:
            anno_annos[i]['bbox'] = [item*0.5 for item in anno_annos[i]['bbox']]
            anno_annos[i]['bbox'] = clip_box(anno_annos[i]['bbox'], image_shape)
            anno_annos[i]['area'] = anno_annos[i]['bbox'][2] * anno_annos[i]['bbox'][3]
            anno_annos[i]['image_id'] = change_name(anno_annos[i]['image_id'])
            
        if 'iscrowd' not in anno_annos[i]:
            anno_annos[i]['iscrowd'] = 0
        if 'isocclude' not in anno_annos[i]:
            anno_annos[i]['isocclude'] = 0
            

    anno_new['annotations'] = anno_annos
    anno_new['categories'] = anno['categories'].copy()
    mmcv.dump(anno_new, new_json_file,file_format='json')

def get_json_anno_size(json_file):
    anno = mmcv.load(json_file,file_format='json')
    anno_annos = anno['annotations']
    return len(anno_annos)

def check_box_id_unique(anno):
    id_list = []
    for i in range(len(anno['annotations'])):
        id_list.append(anno['annotations'][i]['id'])
    assert len(set(id_list)) == len(id_list)

def check_category_equal(category_list):
    name_id_mapping = {}
    for categorys in category_list:
        for category in categorys:
            if category['name'] not in name_id_mapping:
                name_id_mapping[category['name']] = [category['id']]
            else:
                name_id_mapping[category['name']].append(category['id'])
    for key, value in name_id_mapping.items():
        assert len(set(value)) == 1



def combine_json_list(json_file_list, dst_file):
    combine_anno = dict(
        images=list(),
        annotations=list()
    )
    start_id = 0
    category_list = []
    for json_file in json_file_list:
        print(json_file)
        anno1 = mmcv.load(json_file,file_format='json')
        combine_anno['images'] += anno1['images']
        for i in range(len(anno1['annotations'])):
            anno1['annotations'][i]['id'] = start_id + i
        combine_anno['annotations'] += anno1['annotations']
        start_id += len(anno1['annotations'])
        category_list.append(anno1['categories'])
    check_category_equal(category_list)
    combine_anno['categories'] = anno1['categories']
    check_box_id_unique(combine_anno)
    mmcv.dump(combine_anno, dst_file,file_format='json')

def get_anno(json_file, filenames, dst_file):
    '''
    get annotations accoding filenames from one json_file
    '''
    anno = mmcv.load(json_file,file_format='json')
    new_anno = dict(
        images=[],
        annotations=[],
        categories=[]
    )
    new_anno['categories'] = anno['categories']
    for filename in filenames:
        for anno_image in anno['images']:
            if filename in anno_image['file_name']:
                new_anno['images'].append(anno_image)
                image_id = anno_image['id']
                for anno_anno in anno['annotations']:
                    if anno_anno['image_id'] == image_id:
                        new_anno['annotations'].append(anno_anno)
    mmcv.dump(new_anno, dst_file,file_format='json')

if __name__ == '__main__':
    # pass
    change_json_intent_800w()