import mmcv
import numpy as np

from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import LoadAnnotations
import random
import cv2

@PIPELINES.register_module()
class HozonElementLoadAnnotations(LoadAnnotations):
    def __init__(self, with_bum_cir_tri_rec_corners = False, with_arrow_corners =False, with_pole_corners = False,**kwargs):
        self.with_bum_cir_tri_rec_corners = with_bum_cir_tri_rec_corners
        self.with_arrow_corners = with_arrow_corners
        self.with_pole_corners = with_pole_corners

        super().__init__(**kwargs)

    def _load_bum_cir_tri_rec_corners(self, results):
        results['gt_ctrb_corners'] = results['ann_info']['bum_cir_tri_rec_corners'].copy()
        return results

    def _load_arrow_corners(self, results):
        results['gt_arrow_corners'] = results['ann_info']['arrow_corners'].copy()
        return results
    
    def _load_pole_corners(self, results):
        results['gt_pole_corners'] = results['ann_info']['pole_corners'].copy()
        return results


    def __call__(self, results):
        super().__call__(results)

        if self.with_bum_cir_tri_rec_corners:
            results = self._load_bum_cir_tri_rec_corners(results)

        if self.with_arrow_corners:
            results = self._load_arrow_corners(results)
        
        if self.with_pole_corners:
            results = self._load_pole_corners(results)

        return results

    def __repr__(self):
        repr_str = super().__repr__()
        repr_str += f'with_ctrb_corners={self.with_bum_cir_tri_rec_corners}, '
        repr_str += f'with_arrow_corners={self.with_arrow_corners}, '

        return repr_str


@PIPELINES.register_module()
class HozonTsrPoleLoadAnnotations(LoadAnnotations):
    def __init__(self, proh_directions = False, proh_objects =False, limit_speeds = False, roads = False,  pole_corners = False, attr_flags = False, **kwargs):
        self.with_proh_directions = proh_directions
        self.with_proh_objects = proh_objects
        self.with_limit_speeds = limit_speeds
        self.with_roads = roads
        self.with_pole_corners = pole_corners
        self.with_attr_flags = attr_flags

        super().__init__(**kwargs)

    def _load_proh_directions(self, results):
        results['gt_proh_directions'] = results['ann_info']['proh_directions'].copy()
        return results

    def _load_proh_objects(self, results):
        results['gt_proh_objects'] = results['ann_info']['proh_objects'].copy()
        return results

    def _load_limit_speeds(self, results):
        results['gt_limit_speeds'] = results['ann_info']['limit_speeds'].copy()
        return results

    def _load_roads(self, results):
        results['gt_roads'] = results['ann_info']['roads'].copy()
        return results

    def _load_pole_corners(self, results):
        results['gt_pole_corners'] = results['ann_info']['pole_corners'].copy()
        return results

    def _load_attr_flags(self, results):
        results['gt_attr_flags'] = results['ann_info']['attr_flags'].copy()
        return results

    def __call__(self, results):
        super().__call__(results)
        if self.with_proh_directions:
            results = self._load_proh_directions(results)
        if self.with_proh_objects:
            results = self._load_proh_objects(results)
        if self.with_limit_speeds:
            results = self._load_limit_speeds(results)
        if self.with_roads:
            results = self._load_roads(results)
        if self.with_pole_corners:
            results = self._load_pole_corners(results)
        if self.with_attr_flags:
            results = self._load_attr_flags(results)

        return results

    def __repr__(self):
        repr_str = super().__repr__()
        repr_str += f'with_proh_directions={self.with_proh_directions}, '
        repr_str += f'with_arrow_corners={self.with_arrow_corners}, '

        return repr_str
    
    


@PIPELINES.register_module()
class HozonIhbcLoadAnnotations(LoadAnnotations):
    def __init__(self, sences = False, **kwargs):
        self.with_sences = sences
        super().__init__(**kwargs)

    def _load_sences(self, results):
        results['gt_sences'] = results['ann_info']['sences'].copy()
        return results


    def __call__(self, results):
        super().__call__(results)
        if self.with_sences:
            results = self._load_sences(results)

        return results

    def __repr__(self):
        repr_str = super().__repr__()
        repr_str += f'with_proh_directions={self.with_proh_directions}, '
        repr_str += f'with_arrow_corners={self.with_arrow_corners}, '

        return repr_str
    
@PIPELINES.register_module()
class HozonE2eTlrLoadImageFromFile:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        
    def __call__(self, results):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T , N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        for i in range(T):
            img_paths = results['img_info']['seqimgs'][i]
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     

        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
        results['filename'] = results['img_info']['seqimgsname']
        results['ori_imgs'] = seqimgs
        results['img_shape'] = img.shape[1:]
        results['ori_shape'] = img.shape[1:]
        results['pad_shape'] = img.shape[1:]
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str

@PIPELINES.register_module()
class HozonE2eTlrLoadImageFromWebcam:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        
    def __call__(self, results):
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T , N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        for i in range(T):
            # try:
            img_paths = results['seqimgs'][i]
            # except:
                # print()
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     

        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
        results['filename'] = results['seqimgsname']
        results['ori_imgs'] = seqimgs
        results['img_shape'] = img.shape[1:]
        results['ori_shape'] = img.shape[1:]
        results['pad_shape'] = img.shape[1:]
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str


@PIPELINES.register_module()
class HozonE2eTlrLoadAnnotations():
    def __init__(self,  gt_labels=None):
        self.with_gt_labels = gt_labels
    
    def __call__(self, results):
        if self.with_gt_labels:
            results['gt_labels'] = results['ann_info']['gt_labels'].copy()

        return results

    def __repr__(self):
        repr_str = super().__repr__()
        repr_str += f'with_gt_labels={self.with_gt_labels}, '
        return repr_str
    

@PIPELINES.register_module()
class HozonE2eTlrLoadSequenceInfo:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 crop_size = None, 
                 img_scale = None, 
                 img_norm_cfg = None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        
        # crop  paramters
        self.crop_size = crop_size
        if len(crop_size) == 2:
            self.crop_mode = 'alone_crop'
        else:
            self.crop_mode = 'unify_crop'
        
        if self.crop_mode == 'alone_crop':
            self.front_crop_size = crop_size[0] # h1,h2,w1,w2
            self.fish_front_crop_size = crop_size[1] # h1,h2,w1,w2
        else:
            self.crop_size = crop_size # h1,h2,w1,w2

        # resize parameters
        self.img_scale = img_scale

        # normal paramters
        self.mean = np.array(img_norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(img_norm_cfg['std'], dtype=np.float32)
        self.to_rgb = img_norm_cfg['to_rgb']
        
    
    def crop_resize_data(self, ori_imgs):
        if self.crop_mode == 'alone_crop':
            cropped_images = []
            crop_71_images = ori_imgs[:, 0, self.front_crop_size[0]:self.front_crop_size[1], self.front_crop_size[2]:self.front_crop_size[3], ...]
            crop_73_images = ori_imgs[:, 1, self.fish_front_crop_size[0]:self.fish_front_crop_size[1], self.fish_front_crop_size[2]:self.fish_front_crop_size[3], ...]
            for crop_71_image, crop_73_image in zip(crop_71_images, crop_73_images):
                resize_71_img, w_scale, h_scale = mmcv.imresize(
                    crop_71_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                resize_73_img, w_scale, h_scale = mmcv.imresize(
                    crop_73_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                cropped_images.append(resize_71_img)
                cropped_images.append(resize_73_img)
            seq_crop_resize_imgs = np.stack(cropped_images, axis=0)
        return seq_crop_resize_imgs          
      
    def normalize(self, imgs, T, N):
        _, H,W,C = imgs.shape
        seq_normal_tmp_imgs = []
        for i in range(T*N):
            normal_img =  mmcv.imnormalize(imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(T, N, H, W, C)  
        return seq_normal_imgs
        
        
    def __call__(self, results):
        
        # load image 
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T, N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        for i in range(T):
            img_paths = results['img_info']['seqimgs'][i]
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     
        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
        
        # crop  resize image
        seq_crop_resize_imgs = self.crop_resize_data(seqimgs)
        
        # normalize
        seq_normal_imgs = self.normalize(seq_crop_resize_imgs, T, N)
       
        results['filename'] = results['img_info']['seqimgsname'][:-5]
        results['ori_imgs'] = seqimgs
        results['img'] = seq_normal_imgs
        results['gt_labels'] = results['ann_info']['gt_labels'].copy()
        results['img_shape'] = img.shape[1:]
        results['ori_shape'] = img.shape[1:]
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str
    
    
@PIPELINES.register_module()
class HozonE2eTlrLoadSequenceInfoTest:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 crop_size = None, 
                 img_scale = None, 
                 img_norm_cfg = None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        
        # crop  paramters
        self.crop_size = crop_size
        if len(crop_size) == 2:
            self.crop_mode = 'alone_crop'
        else:
            self.crop_mode = 'unify_crop'
        
        if self.crop_mode == 'alone_crop':
            self.front_crop_size = crop_size[0] # h1,h2,w1,w2
            self.fish_front_crop_size = crop_size[1] # h1,h2,w1,w2
        else:
            self.crop_size = crop_size # h1,h2,w1,w2
            
        
        # resize parameters
        self.img_scale = img_scale
        
        self.image_71_offset = [self.front_crop_size[2], self.front_crop_size[0], self.front_crop_size[2], self.front_crop_size[0]] # w h w h
        self.image_73_offset = [self.fish_front_crop_size[2], self.fish_front_crop_size[0], self.fish_front_crop_size[2], self.fish_front_crop_size[0]]
        self.image_71_scale = (self.img_scale[0] / (self.front_crop_size[3] - self.front_crop_size[2]), \
            self.img_scale[1] / (self.front_crop_size[1] - self.front_crop_size[0]),
            self.img_scale[0] / (self.front_crop_size[3] - self.front_crop_size[2]), 
            self.img_scale[1] / (self.front_crop_size[1] - self.front_crop_size[0])) # w h w h
        self.image_73_scale = (self.img_scale[0] / (self.fish_front_crop_size[3] - self.fish_front_crop_size[2]), 
            self.img_scale[1] / (self.fish_front_crop_size[1] - self.fish_front_crop_size[0]),
            self.img_scale[0] / (self.fish_front_crop_size[3] - self.fish_front_crop_size[2]), 
            self.img_scale[1] / (self.fish_front_crop_size[1] - self.fish_front_crop_size[0]))
        
        # normal paramters
        self.mean = np.array(img_norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(img_norm_cfg['std'], dtype=np.float32)
        self.to_rgb = img_norm_cfg['to_rgb']
        
    
    def crop_resize_data(self, ori_imgs):
        if self.crop_mode == 'alone_crop':
            cropped_images = []
            crop_71_images = ori_imgs[:, 0, self.front_crop_size[0]:self.front_crop_size[1], self.front_crop_size[2]:self.front_crop_size[3], ...]
            crop_73_images = ori_imgs[:, 1, self.fish_front_crop_size[0]:self.fish_front_crop_size[1], self.fish_front_crop_size[2]:self.fish_front_crop_size[3], ...]
            for crop_71_image, crop_73_image in zip(crop_71_images, crop_73_images):
                resize_71_img, w_scale, h_scale = mmcv.imresize(
                    crop_71_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                resize_73_img, w_scale, h_scale = mmcv.imresize(
                    crop_73_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                cropped_images.append(resize_71_img)
                cropped_images.append(resize_73_img)
            seq_crop_resize_imgs = np.stack(cropped_images, axis=0)        
        return seq_crop_resize_imgs          
      
    def normalize(self, imgs, T, N):
        _, H,W,C = imgs.shape
        seq_normal_tmp_imgs = []
        for i in range(T*N):
            normal_img =  mmcv.imnormalize(imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(T, N, H, W, C)  
        return seq_normal_imgs
        
        
    def __call__(self, results):
        
        # load image 
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T, N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        for i in range(T):
            img_paths = results['img_info']['seqimgs'][i]
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     
        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
        
        # crop  resize image
        seq_crop_resize_imgs = self.crop_resize_data(seqimgs)
        
        # normalize
        seq_normal_imgs = self.normalize(seq_crop_resize_imgs, T, N)
        
        offset_info = [[self.image_71_offset], [self.image_73_offset]] * T
        rescale_info = [[self.image_71_scale], [self.image_73_scale]] * T
       
        results['filename'] = results['img_info']['seqimgsname'][:-5]
        results['ori_imgs'] = seqimgs
        results['img'] = seq_normal_imgs
        results['img_shape'] = seq_normal_imgs.shape[2:]
        results['ori_shape'] = img.shape[1:]
        results['bbox_offset'] = offset_info
        results['scale_factor'] = rescale_info
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str
    

@PIPELINES.register_module()
class HozonE2eTlr2dLoadInfo:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        
    def __call__(self, results):
        # load image
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        filename = results['img_info']['filename']
        
        img_bytes = self.file_client.get(filename)
        img = mmcv.imfrombytes(
            img_bytes, flag=self.color_type, channel_order=self.channel_order)
        if self.to_float32:
            img = img.astype(np.float32)   
        results['filename'] = filename
        results['ori_filename'] = filename
        results['img'] = img
        results['img_shape'] = img.shape
        results['ori_shape'] = img.shape
        results['img_fields'] = ['img']
        results['bbox_fields'].append('gt_bboxes')
        
        # load label
        results['gt_bboxes'] = results['ann_info']['gt_bboxes'].copy()
        results['gt_labels'] = results['ann_info']['gt_labels'].copy()
        results['gt_colors'] = results['ann_info']['gt_colors'].copy()
        results['gt_shapes'] = results['ann_info']['gt_shapes'].copy()
        if 'gt_sub_flags' in results['ann_info']:
            results['gt_sub_flags'] = results['ann_info']['gt_sub_flags'].copy()
        return results

@PIPELINES.register_module()
class HozonTlr2dLoadSequenceInfo:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 crop_size = None, 
                 img_scale_info = None, 
                 img_norm_cfg = None,
                 pad_size=None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        self.pad_size = pad_size
        # crop  paramters
        self.crop_size = crop_size
       
        # resize parameters
        self.img_scale_info = img_scale_info
        self.tlr2d_img_scale_range = self.img_scale_info['tlr2d_img_scale_range']
        self.tlr2d_img_scale_ratio = self.img_scale_info['tlr2d_img_scale_ratio']
        self.tlr2d_prefered_scale = self.img_scale_info['tlr2d_prefered_scale']

        # normal paramters
        self.mean = np.array(img_norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(img_norm_cfg['std'], dtype=np.float32)
        self.to_rgb = img_norm_cfg['to_rgb']
        
    def crop_data(self, seqimgs, anno_infos, seqfilnames):
        keep_imgs = []
        for index, ann_info in enumerate(anno_infos):
            img = seqimgs[index,...]
            filename = seqfilnames[index]
            if 'camera-71' in filename:
                crop_postion = self.crop_size[0]
                # crop_postion = [0, 960, 480, 3360]
            else:
                crop_postion = self.crop_size[1]
            # crop_postion = [360, 1000, 960, 2880]
            h_top_offset = max(crop_postion[0] - 0, 0)   # 360
            w_left_offset = max(crop_postion[2] - 0, 0)  # 960
            h_bottom_offset = max(img.shape[0] - crop_postion[1], 0)  # 1160
            w_right_offset = max(img.shape[1] - crop_postion[3], 0)   #  960
            img = img[crop_postion[0]:crop_postion[1], crop_postion[2]:crop_postion[3], ...]
            keep_imgs.append(img)
            img_shape = img.shape
            bbox_offset = np.array([w_left_offset, h_top_offset, w_left_offset, h_top_offset],dtype=np.float32)
            gt_bboxes = ann_info['gt_bboxes']
            gt_labels = ann_info['gt_labels']
            gt_colors = ann_info['gt_colors']
            gt_shapes = ann_info['gt_shapes']
            new_bboxes = gt_bboxes - bbox_offset
            new_bboxes[:, 0::2] = np.clip(new_bboxes[:, 0::2], 0, img_shape[1]-1)
            new_bboxes[:, 1::2] = np.clip(new_bboxes[:, 1::2], 0, img_shape[0]-1)
            valid_inds  = (new_bboxes[:, 2]- new_bboxes[:, 0]) > 1 & (
                (new_bboxes[:, 3] - new_bboxes[:, 1])>1)
            new_valid_bboxes = new_bboxes[valid_inds, :]
            new_valid_lablels = gt_labels[valid_inds]
            new_valid_colors = gt_colors[valid_inds]
            new_valid_shapes = gt_shapes[valid_inds]
            if 'gt_sub_flags' in ann_info:
                gt_sub_flags = ann_info['gt_sub_flags']
                new_valid_sub_flags = gt_sub_flags[valid_inds]

            ann_info['gt_bboxes'] = new_valid_bboxes
            ann_info['gt_labels'] = new_valid_lablels
            ann_info['gt_colors'] = new_valid_colors
            ann_info['gt_shapes'] = new_valid_shapes
            ann_info['gt_sub_flags'] = new_valid_sub_flags
            ann_info['bbox_offset'] = bbox_offset
            ann_info['img_shape'] = img_shape
            anno_infos[index] = ann_info
        return keep_imgs, anno_infos

    def resize_data(self, seqimgs, anno_infos):
        img_shape = seqimgs[0].shape[:2]
        scale_factors = []
        keep_imgs = []
        if random.uniform(0, 1) < self.tlr2d_img_scale_ratio:
            for index, ori_img in enumerate(seqimgs):
                img, w_scale, h_scale = mmcv.imresize(
                        ori_img,
                        self.tlr2d_prefered_scale,
                        return_scale=True,
                        interpolation='bilinear',
                        backend='cv2')
                scale_factors.append(np.array([w_scale, h_scale, w_scale, h_scale],
                                        dtype=np.float32))
                keep_imgs.append(img)
                bboxes = anno_infos[index]['gt_bboxes'] * scale_factors[index]
                bboxes[:, 0::2] = np.clip(bboxes[:, 0::2], 0, img.shape[1])
                bboxes[:, 1::2] = np.clip(bboxes[:, 1::2], 0, img.shape[0])
                anno_infos[index]['gt_bboxes'] = bboxes
        else:
            img_scale_long = [max(s) for s in self.tlr2d_img_scale_range]
            img_scale_short = [min(s) for s in self.tlr2d_img_scale_range]
            long_edge = np.random.randint(
                min(img_scale_long),
                max(img_scale_long) + 1)
            short_edge = np.random.randint(
                min(img_scale_short),
                max(img_scale_short) + 1)
            img_scale = (long_edge, short_edge)
            for index, ori_img in enumerate(seqimgs):
                img, w_scale, h_scale = mmcv.imresize(
                        ori_img,
                        img_scale,
                        return_scale=True,
                        interpolation='bilinear',
                        backend='cv2')
                scale_factors.append(np.array([w_scale, h_scale, w_scale, h_scale],
                                        dtype=np.float32))
                keep_imgs.append(img)
                bboxes = anno_infos[index]['gt_bboxes'] * scale_factors[index]
                bboxes[:, 0::2] = np.clip(bboxes[:, 0::2], 0, img.shape[1])
                bboxes[:, 1::2] = np.clip(bboxes[:, 1::2], 0, img_shape[0])
                anno_infos[index]['gt_bboxes'] = bboxes
        return keep_imgs, scale_factors, anno_infos

    def crop_resize_data(self, seqimgs, anno_infos, seqfilnames):
        keep_imgs, anno_infos = self.crop_data(seqimgs, anno_infos, seqfilnames)
        resize_imgs, scale_factors, anno_infos = self.resize_data(keep_imgs, anno_infos)
        return resize_imgs, anno_infos, scale_factors

    def normalize(self, imgs):
        H,W,C = imgs[0].shape
        seq_normal_tmp_imgs = []
        for i in range(self.Frame_View_nums[0]*self.Frame_View_nums[1]):
            normal_img =  mmcv.imnormalize(imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(self.Frame_View_nums[0]*self.Frame_View_nums[1], H, W, C)  
        return seq_normal_imgs
    
    def pad(self, imgs):
        pad_shapes = []
        keep_imgs = []
        for index, img in enumerate(imgs):
            padded_img = mmcv.impad_to_multiple(
                    img, self.pad_size, pad_val=0)
            keep_imgs.append(padded_img)
            pad_shapes.append(padded_img.shape)
        return keep_imgs, pad_shapes

    def __call__(self, results):
        
        # load image 
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        N = self.Frame_View_nums[0] * self.Frame_View_nums[1]
        seqimgs = []
        seqfilnames = []
        for i in range(N):
            img_path = results['img_info'][i]['filename']
            seqfilnames.append(results['img_info'][i]['filename'])
            img = mmcv.imfrombytes(self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     
        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
        
        # crop resize image
        anno_infos = results['ann_info']
        crop_resized_imgs, anno_infos, scale_factors = self.crop_resize_data(seqimgs, anno_infos, seqfilnames)
        
        # pad 
        paded_img, paded_shapes = self.pad(crop_resized_imgs)

        # normalize
        seq_normal_imgs = self.normalize(paded_img)
        
        results['filename'] = []
        results['ori_imgs'] = seqimgs
        results['img'] = seq_normal_imgs
        results['gt_bboxes'] = []
        results['gt_labels'] = []
        results['gt_colors'] = []
        results['gt_shapes'] = []
        results['gt_sub_flags'] = []
        results['bbox_offset'] = []
        for index, anno_info in enumerate(anno_infos):
            results['gt_bboxes'].append(anno_info['gt_bboxes'])
            results['gt_labels'].append(anno_info['gt_labels'])
            results['gt_colors'].append(anno_info['gt_colors'])
            results['gt_shapes'].append(anno_info['gt_shapes'])
            if 'gt_sub_flags' in anno_info:
                results['gt_sub_flags'].append(anno_info['gt_sub_flags'])
            results['bbox_offset'].append(anno_info['bbox_offset'])
            results['filename'].append(results['img_info'][index]['filename'])
        results['scale_factor'] = scale_factors
        results['img_shape'] = paded_shapes[0]
        results['ori_shape'] = paded_shapes[0]
        results['pad_shape'] = paded_shapes[0]
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str

@PIPELINES.register_module()
class HozonLaneE2eTlrLoadSequenceInfo:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 crop_size = None, 
                 img_scale = None, 
                 img_norm_cfg = None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.Frame_View_nums = Frame_View_nums
        
        # crop paramters
        self.crop_size = crop_size
        if len(crop_size) == 2:
            self.crop_mode = 'alone_crop'
        else:
            self.crop_mode = 'unify_crop'
        
        if self.crop_mode == 'alone_crop':
            self.front_crop_size = crop_size[0] # h1,h2,w1,w2
            self.fish_front_crop_size = crop_size[1] # h1,h2,w1,w2
        else:
            self.crop_size = crop_size # h1,h2,w1,w2

        # resize parameters
        self.img_scale = img_scale

        # normal paramters
        self.mean = np.array(img_norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(img_norm_cfg['std'], dtype=np.float32)
        self.to_rgb = img_norm_cfg['to_rgb']
        
    def crop_resize_data(self, ori_imgs):
        ori_lane_imges = np.copy(ori_imgs) 
        ### process e2etlr ###
        if self.crop_mode == 'alone_crop':
            cropped_images = []
            crop_71_images = ori_imgs[:, 0, self.front_crop_size[0]:self.front_crop_size[1], self.front_crop_size[2]:self.front_crop_size[3], ...]
            crop_73_images = ori_imgs[:, 1, self.fish_front_crop_size[0]:self.fish_front_crop_size[1], self.fish_front_crop_size[2]:self.fish_front_crop_size[3], ...]
            for crop_71_image, crop_73_image in zip(crop_71_images, crop_73_images):
                resize_71_img, w_scale, h_scale = mmcv.imresize(
                    crop_71_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                resize_73_img, w_scale, h_scale = mmcv.imresize(
                    crop_73_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                cropped_images.append(resize_71_img)
                cropped_images.append(resize_73_img)
            seq_crop_resize_imgs = np.stack(cropped_images, axis=0)
        
        ### process e2etlr ###
        if self.crop_mode == 'alone_crop':
            cropped_images = []
            ori_lane_71_images = ori_lane_imges[:, 0, :, :, ...]
            ori_lane_73_images = ori_lane_imges[:, 1, :, :, ...]
            for ori_lane_71_image, ori_lane_73_image in zip(ori_lane_71_images, ori_lane_73_images):
                resize_lane_71_img, w_scale, h_scale = mmcv.imresize(
                    ori_lane_71_image,
                    # (960,544),
                    (800,480),
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                resize_lane_73_img, w_scale, h_scale = mmcv.imresize(
                    ori_lane_73_image,
                    (800,480),
                    # (960,544),
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                cropped_images.append(resize_lane_71_img)
                cropped_images.append(resize_lane_73_img)
            seq_resize_imgs = np.stack(cropped_images, axis=0)
        return seq_crop_resize_imgs, seq_resize_imgs
    
    def normalize(self, imgs, T, N):
        _, H,W,C = imgs.shape
        seq_normal_tmp_imgs = []
        for i in range(T*N):
            normal_img =  mmcv.imnormalize(imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(T, N, H, W, C)  
        return seq_normal_imgs
        
    def __call__(self, results):
        # load image 
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T, N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        img_path_list = []
        for i in range(T):
            img_paths = results['img_info']['seqimgs'][i]
            img_path_list.append(img_paths)
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            img = np.array([cv2.resize(image, (3840,2160)) for image in img])
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     
        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
                
        # crop resize image
        seq_crop_resize_imgs, seq_resize_imgs  = self.crop_resize_data(seqimgs)
        
        # normalize
        seq_normal_imgs = self.normalize(seq_crop_resize_imgs, T, N)
        seq_normal_lane_imgs = self.normalize(seq_resize_imgs, T, N)
        
        results['filename'] = results['img_info']['seqimgsname'][:-5]
        results['filepath'] = img_path_list
        results['ori_imgs'] = seqimgs
        results['lane_imgs'] = seq_normal_lane_imgs
        results['img'] = seq_normal_imgs
        results['gt_labels'] = results['ann_info']['gt_labels'].copy()
        results['gt_trafficlight_lane_topology'] = results['ann_info']['gt_trafficlight_lane_topology'].copy()
        results['img_shape'] = img.shape[1:]
        results['ori_shape'] = img.shape[1:]
        
        
        return results
        
    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'to_float32={self.to_float32}, '
                    f"color_type='{self.color_type}', "
                    f"channel_order='{self.channel_order}', "
                    f'file_client_args={self.file_client_args})')
        return repr_str


@PIPELINES.register_module()
class HozonE2e2dTlrLoadSequenceInfo:
    def __init__(self,
                 to_float32=False,
                 color_type='color',
                 channel_order='bgr',
                 Frame_View_nums=None,
                 crop_size=None,    # 共用
                 img_scale=None,
                 img_norm_cfg=None,    # 共用
                #  img_scale_info=None,
                #  pad_size=None,     # 2d
                 e2e_2d_tlr_flag = None,
                 file_client_args=dict(backend='disk')):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.channel_order = channel_order
        self.Frame_View_nums = Frame_View_nums
        self.file_client_args = file_client_args.copy()
        self.file_client = None
        self.e2e_2d_tlr_flag = e2e_2d_tlr_flag

        # 2d crop paramters
        self.crop_size = crop_size
        # e2e crop paramters
        if len(crop_size) == 2:
            self.crop_mode = 'alone_crop'
        else:
            self.crop_mode = 'unify_crop'

        if self.crop_mode == 'alone_crop':
            self.front_crop_size = crop_size[0]  # h1,h2,w1,w2
            self.fish_front_crop_size = crop_size[1]  # h1,h2,w1,w2
        else:
            self.crop_size = crop_size  # h1,h2,w1,w2

        # e2e resize parameters
        self.img_scale = img_scale

        # normal paramters
        self.mean = np.array(img_norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(img_norm_cfg['std'], dtype=np.float32)
        self.to_rgb = img_norm_cfg['to_rgb']

   # e2e resize
    def crop_resize_data(self, ori_imgs):
        if self.crop_mode == 'alone_crop':
            cropped_images = []
            crop_71_images = ori_imgs[:, 0, self.front_crop_size[0]:self.front_crop_size[1],
                             self.front_crop_size[2]:self.front_crop_size[3], ...]
            crop_73_images = ori_imgs[:, 1, self.fish_front_crop_size[0]:self.fish_front_crop_size[1],
                             self.fish_front_crop_size[2]:self.fish_front_crop_size[3], ...]
            for crop_71_image, crop_73_image in zip(crop_71_images, crop_73_images):
                resize_71_img, w_scale, h_scale = mmcv.imresize(
                    crop_71_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                resize_73_img, w_scale, h_scale = mmcv.imresize(
                    crop_73_image,
                    self.img_scale,
                    return_scale=True,
                    interpolation='bilinear',
                    backend='cv2')
                cropped_images.append(resize_71_img)
                cropped_images.append(resize_73_img)
            seq_crop_resize_imgs = np.stack(cropped_images, axis=0)
        return seq_crop_resize_imgs

    def normalize(self, imgs, T, N):
        _, H,W,C = imgs.shape
        seq_normal_tmp_imgs = []
        for i in range(T*N):
            normal_img =  mmcv.imnormalize(imgs[i], self.mean, self.std, self.to_rgb)
            seq_normal_tmp_imgs.append(normal_img)
        seq_normal_imgs = np.stack(seq_normal_tmp_imgs, axis=0).reshape(T, N, H, W, C)  
        return seq_normal_imgs

    # 2d resize
    def crop_data(self, seqimgs, anno_infos, seqfilnames):            
        for index, ann_info in enumerate(anno_infos):
            for LMultiView in range(len(seqfilnames[index])):
                img = seqimgs[index,...][LMultiView]
                filename = seqfilnames[index][LMultiView]
                if 'camera-71' in filename:
                    crop_postion = self.crop_size[0]
                else:
                    crop_postion = self.crop_size[1]
                h_top_offset = max(crop_postion[0] - 0, 0)   # 360
                w_left_offset = max(crop_postion[2] - 0, 0)  # 960
                h_bottom_offset = max(img.shape[0] - crop_postion[1], 0)  # 1160
                w_right_offset = max(img.shape[1] - crop_postion[3], 0)   #  960

                img_shape = img.shape
                bbox_offset = np.array([w_left_offset, h_top_offset, w_left_offset, h_top_offset],dtype=np.float32)
                gt_bboxes = ann_info[LMultiView]['gt_bboxes']
                gt_labels_2d = ann_info[LMultiView]['gt_labels_2d']
                gt_colors = ann_info[LMultiView]['gt_colors']
                gt_shapes = ann_info[LMultiView]['gt_shapes']
                gt_sub_flags = ann_info[LMultiView]['gt_sub_flags']                

                new_bboxes = gt_bboxes - bbox_offset
                new_bboxes[:, 0::2] = np.clip(new_bboxes[:, 0::2], 0, img_shape[1]-1)
                new_bboxes[:, 1::2] = np.clip(new_bboxes[:, 1::2], 0, img_shape[0]-1)
                valid_inds  = (new_bboxes[:, 2]- new_bboxes[:, 0]) > 1 & (
                    (new_bboxes[:, 3] - new_bboxes[:, 1])>1)
                new_valid_bboxes = new_bboxes[valid_inds, :]
                new_valid_lablels_2d = gt_labels_2d[valid_inds]
                new_valid_colors = gt_colors[valid_inds]
                new_valid_shapes = gt_shapes[valid_inds]
                new_valid_sub_flags = gt_sub_flags[valid_inds]
                
                ann_info[LMultiView]['gt_sub_flags'] = new_valid_sub_flags
                ann_info[LMultiView]['gt_bboxes'] = new_valid_bboxes
                ann_info[LMultiView]['gt_labels_2d'] = new_valid_lablels_2d
                ann_info[LMultiView]['gt_colors'] = new_valid_colors
                ann_info[LMultiView]['gt_shapes'] = new_valid_shapes
                ann_info[LMultiView]['bbox_offset'] = bbox_offset
                ann_info[LMultiView]['img_shape'] = img_shape
                anno_infos[index][LMultiView] = ann_info[LMultiView].copy()

        return anno_infos

    def __call__(self, results):
        
        # load image 
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)

        T, N = self.Frame_View_nums[0], self.Frame_View_nums[1]
        seqimgs = []
        for i in range(T):
            img_paths = results['img_info']['seqimgs'][i]
            img = np.stack(
                [mmcv.imfrombytes(
                    self.file_client.get(img_path), flag=self.color_type, channel_order=self.channel_order) for img_path in img_paths], axis=0)
            seqimgs.append(img)
        seqimgs = np.stack(seqimgs, axis=0)     
        if self.to_float32:
            seqimgs = seqimgs.astype(np.float32)
          
        # crop  resize image
        seq_crop_resize_imgs = self.crop_resize_data(seqimgs)
        # normalize
        seq_normal_imgs = self.normalize(seq_crop_resize_imgs, T, N)
    
        results['filename'] = results['img_info']['seqimgsname'][:-5]
        results['ori_imgs'] = seqimgs
        results['img'] = seq_normal_imgs
        results['gt_labels'] = results['ann_info']['gt_labels'].copy()
        results['img_shape'] = img.shape[1:]
        results['ori_shape'] = img.shape[1:]
        
        if not self.e2e_2d_tlr_flag:
            return results
        
        else:  
            # add 2d crop data
            anno_infos = results['ann_info']['gt_labels_2d'].copy()
            seqfilnames = results['img_info']['seqimgs']
            anno_infos_new = self.crop_data(seqimgs, anno_infos, seqfilnames)

            results['gt_bboxes'] = []
            results['gt_labels_2d'] = []
            results['gt_colors'] = []
            results['gt_shapes'] = []
            results['gt_sub_flags'] = []
            results['gt_flags'] = []
            results['bbox_offset'] = []
            for index, anno_info in enumerate(anno_infos_new):
                for LMultiView in range(N):
                    results['gt_bboxes'].append(anno_info[LMultiView]['gt_bboxes'])
                    results['gt_labels_2d'].append(anno_info[LMultiView]['gt_labels_2d'])
                    results['gt_colors'].append(anno_info[LMultiView]['gt_colors'])
                    results['gt_shapes'].append(anno_info[LMultiView]['gt_shapes'])
                    results['gt_sub_flags'].append(anno_info[LMultiView]['gt_sub_flags'])
                    results['bbox_offset'].append(anno_info[LMultiView]['bbox_offset'])
                    results['gt_flags'].append(anno_info[LMultiView]['gt_flags'])
                    
            return results

