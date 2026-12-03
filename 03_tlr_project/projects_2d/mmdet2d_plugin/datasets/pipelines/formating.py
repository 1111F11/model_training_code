from mmcv.parallel import DataContainer as DC
from mmdet.datasets.pipelines.formating import Collect, DefaultFormatBundle, to_tensor
from mmdet.datasets.builder import PIPELINES


@PIPELINES.register_module()
class HozonElementFormatBundle(DefaultFormatBundle):
    def __call__(self, results):
        results = super().__call__(results)
        for key in ['gt_arrow_corners', 'gt_ctrb_corners', 'gt_pole_corners']:
            if key not in results:
                continue
            results[key] = DC(to_tensor(results[key]))
        return results

@PIPELINES.register_module()
class HozonTsrPoleFormatBundle(DefaultFormatBundle):
    def __call__(self, results):
        results = super().__call__(results)
        for key in ['gt_proh_directions', 'gt_proh_objects', 'gt_limit_speeds', 'gt_roads',  'gt_pole_corners', 'gt_attr_flags', 'gt_sences']:
            if key not in results:
                continue
            results[key] = DC(to_tensor(results[key]))
        return results


@PIPELINES.register_module()
class HozonE2eTlrFormatBundle(DefaultFormatBundle):
    def __call__(self, results):
        if 'img' in results:
            seqimgs = results['img']
            seqimgs = seqimgs.transpose(0, 1, 4, 2, 3)
            results['img'] = DC(to_tensor(seqimgs), stack=True)

        for key in ['gt_labels']:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = DC([to_tensor(res) for res in results[key]])
            else:
                results[key] = DC(to_tensor(results[key]))
                
        return results

@PIPELINES.register_module()
class HozonE2e2dTlrFormatBundle(DefaultFormatBundle):
    def __init__(self, keys):
        self.keys = keys
    
    def __call__(self, results):
        if 'img' in results:
            seqimgs = results['img']
            seqimgs = seqimgs.transpose(0, 1, 4, 2, 3)
            results['img'] = DC(to_tensor(seqimgs), stack=True)

        for key in self.keys:
            if key not in results:
                continue
            if key == 'gt_labels':
                if isinstance(results[key], list):
                    results[key] = DC([to_tensor(res) for res in results[key]])
                else:
                    results[key] = DC(to_tensor(results[key]))
            else:
                if isinstance(results[key], list):
                    results[key] = DC([to_tensor(res) for res in results[key]])
                else:
                    results[key] = DC(to_tensor(results[key]))
                
        return results


@PIPELINES.register_module()
class HozonE2eTlrImageToTensor:
    """Convert image to :obj:`torch.Tensor` by given keys.

    The dimension order of input image is (H, W, C). The pipeline will convert
    it to (C, H, W). If only 2 dimension (H, W) is given, the output would be
    (1, H, W).

    Args:
        keys (Sequence[str]): Key of images to be converted to Tensor.
    """

    def __init__(self, keys):
        self.keys = keys

    def __call__(self, results):
        """Call function to convert image in results to :obj:`torch.Tensor` and
        transpose the channel order.

        Args:
            results (dict): Result dict contains the image data to convert.

        Returns:
            dict: The result dict contains the image converted
                to :obj:`torch.Tensor` and transposed to (C, H, W) order.
        """
        for key in self.keys:
            img = results[key]
            results[key] = (to_tensor(img.transpose(0, 1, 4, 2, 3))).contiguous()
        return results
    
@PIPELINES.register_module()
class HozonE2eTlr2dFormatBundle(DefaultFormatBundle):    
    def __call__(self, results):
        if 'img' in results:
            seqimgs = results['img']
            seqimgs = seqimgs.transpose(2, 0, 1)
            results['img'] = DC(to_tensor(seqimgs), stack=True)

        for key in ['gt_labels', 'gt_colors', 'gt_shapes', 'gt_bboxes', 'gt_sub_flags']:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = DC([to_tensor(res) for res in results[key]])
            else:
                results[key] = DC(to_tensor(results[key]))
        return results

@PIPELINES.register_module()
class HozonE2eTlr2dImageToTensor:
    def __init__(self, keys):
        self.keys = keys

    def __call__(self, results):
        for key in self.keys:
            img = results[key]
            results[key] = (to_tensor(img.transpose(2, 0, 1))).contiguous()
        return results

@PIPELINES.register_module()
class HozonE2eTlr2dSequenceFormatBundle(DefaultFormatBundle):    
    def __call__(self, results):
        if 'img' in results:
            seqimgs = results['img']
            seqimgs = seqimgs.transpose(0, 3, 1, 2)
            results['img'] = DC(to_tensor(seqimgs), stack=True)

        for key in ['gt_labels', 'gt_colors', 'gt_shapes', 'gt_bboxes', 'gt_sub_flags']:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = DC([to_tensor(res) for res in results[key]])
            else:
                results[key] = DC(to_tensor(results[key]))
        return results


@PIPELINES.register_module()
class HozonLaneE2eTlrFormatBundle(DefaultFormatBundle):
    def __call__(self, results):
        if 'img' in results:
            seqimgs = results['img']
            seqimgs = seqimgs.transpose(0, 1, 4, 2, 3)
            results['img'] = DC(to_tensor(seqimgs), stack=True)

        if 'lane_imgs' in results:
            seqimgs = results['lane_imgs']
            seqimgs = seqimgs.transpose(0, 1, 4, 2, 3)
            results['lane_imgs'] = DC(to_tensor(seqimgs), stack=True)

        for key in ['gt_labels', 'gt_trafficlight_lane_topology']:
            if key not in results:
                continue
            if isinstance(results[key], list):
                results[key] = DC([to_tensor(res) for res in results[key]])
            else:
                results[key] = DC(to_tensor(results[key]))
        return results