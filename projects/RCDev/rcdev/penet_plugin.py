import warnings
from typing import Optional, Union, Tuple, Iterable, Sequence, List, Dict

import torch
import numpy as np
import mmengine
import mmengine.fileio as fileio
from mmengine.structures import BaseDataElement, PixelData
import mmcv
from mmcv.transforms.base import BaseTransform
from mmcv.transforms.utils import cache_randomness
from mmdet3d.datasets.transforms.formating import to_tensor
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadDepthFromFile(BaseTransform):
    def __init__(self,
                 imdecode_backend: str = 'cv2',
                 file_client_args: Optional[dict] = None,
                 ignore_empty: bool = False,
                 *,
                 backend_args: Optional[dict] = None) -> None:
        self.ignore_empty = ignore_empty
        self.imdecode_backend = imdecode_backend

        self.file_client_args: Optional[dict] = None
        self.backend_args: Optional[dict] = None
        if file_client_args is not None:
            warnings.warn(
                '"file_client_args" will be deprecated in future. '
                'Please use "backend_args" instead', DeprecationWarning)
            if backend_args is not None:
                raise ValueError(
                    '"file_client_args" and "backend_args" cannot be set '
                    'at the same time.')

            self.file_client_args = file_client_args.copy()
        if backend_args is not None:
            self.backend_args = backend_args.copy()

    def transform(self, results: dict) -> Optional[dict]:
        filename = results['depth_path']
        try:
            if self.file_client_args is not None:
                file_client = fileio.FileClient.infer_client(
                    self.file_client_args, filename)
                depth_bytes = file_client.get(filename)
            else:
                depth_bytes = fileio.get(
                    filename, backend_args=self.backend_args)
            depth = mmcv.imfrombytes(
                depth_bytes, flag='unchanged', backend=self.imdecode_backend)
        except Exception as e:
            if self.ignore_empty:
                return None
            else:
                raise e
        depth = depth.astype(np.float32)  # unit: mm

        results['depth'] = depth
        return results

    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'ignore_empty={self.ignore_empty}, '
                    f"imdecode_backend='{self.imdecode_backend}', ")

        if self.file_client_args is not None:
            repr_str += f'file_client_args={self.file_client_args})'
        else:
            repr_str += f'backend_args={self.backend_args})'

        return repr_str


@TRANSFORMS.register_module()
class LoadAnnotationWithDepth(BaseTransform):
    def __init__(
            self,
            with_depth: bool = True,
            imdecode_backend: str = 'cv2',
            file_client_args: Optional[dict] = None,
            *,
            backend_args: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.with_depth = with_depth
        self.imdecode_backend = imdecode_backend

        self.file_client_args: Optional[dict] = None
        self.backend_args: Optional[dict] = None
        if file_client_args is not None:
            warnings.warn(
                '"file_client_args" will be deprecated in future. '
                'Please use "backend_args" instead', DeprecationWarning)
            if backend_args is not None:
                raise ValueError(
                    '"file_client_args" and "backend_args" cannot be set '
                    'at the same time.')

            self.file_client_args = file_client_args.copy()
        if backend_args is not None:
            self.backend_args = backend_args.copy()

    def _load_depth(self, results: dict) -> None:
        """Private function to load depth annotations.

        Args:
            results (dict): Result dict from
                :class:`mmengine.dataset.BaseDataset`.

        Returns:
            dict: The dict contains loaded depth annotations.
        """
        if self.file_client_args is not None:
            file_client = fileio.FileClient.infer_client(
                self.file_client_args, results['gt_depth_path'])
            img_bytes = file_client.get(results['gt_depth_path'])
        else:
            img_bytes = fileio.get(
                results['gt_depth_path'], backend_args=self.backend_args)

        gt_detph = mmcv.imfrombytes(
            img_bytes, flag='unchanged', backend=self.imdecode_backend)
        gt_detph = gt_detph.astype(np.float32)  # unit: mm
        results['gt_depth'] = gt_detph

    def transform(self, results: dict) -> dict:
        """Function to load multiple types annotations.

        Args:
            results (dict): Result dict from
                :class:`mmengine.dataset.BaseDataset`.

        Returns:
            dict: The dict contains loaded bounding box, label and
            semantic segmentation and keypoints annotations.
        """

        if self.with_depth:
            self._load_depth(results)
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(with_depth={self.with_depth}, '
        repr_str += f"imdecode_backend='{self.imdecode_backend}', "

        if self.file_client_args is not None:
            repr_str += f'file_client_args={self.file_client_args})'
        else:
            repr_str += f'backend_args={self.backend_args})'

        return repr_str


@TRANSFORMS.register_module()
class CenterCropImageWithDepth(BaseTransform):
    def __init__(self,
                 crop_size: Union[int, Tuple[int, int]]) -> None:
        super().__init__()
        assert isinstance(crop_size, int) or (
                isinstance(crop_size, tuple) and len(crop_size) == 2
        ), 'The expected crop_size is an integer, or a tuple containing two '
        'intergers'

        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        assert crop_size[0] > 0 and crop_size[1] > 0
        self.crop_size = crop_size

    def transform(self, results: dict) -> dict:
        """Apply center crop on results.

        Args:
            results (dict): Result dict contains the data to transform.

        Returns:
            dict: Results with CenterCropped image and semantic segmentation
            map.
        """
        crop_height, crop_width = self.crop_size[0], self.crop_size[1]

        assert 'img' in results, '`img` is not found in results'
        img = results['img']
        img_height, img_width = img.shape[:2]

        assert crop_height <= img_height and crop_width <= img_width, \
            f'Crop size {self.crop_size} is larger than image size '

        y1 = max(0, int(round((img_height - crop_height) / 2.)))
        x1 = max(0, int(round((img_width - crop_width) / 2.)))
        y2 = min(img_height, y1 + crop_height) - 1
        x2 = min(img_width, x1 + crop_width) - 1
        bboxes = np.array([x1, y1, x2, y2])

        # crop the image
        img = mmcv.imcrop(results['img'], bboxes=bboxes)
        img_shape = img.shape[:2]  # type: ignore
        results['img'] = img
        results['img_shape'] = img_shape
        results['crop_bboxes'] = (x1, y1, x2, y2)

        # crop the depth
        results['depth'] = mmcv.imcrop(results['depth'], bboxes=bboxes)

        # crop the cam2img
        cam2img = results['cam2img']
        cam2img[0, 2] -= x1
        cam2img[1, 2] -= y1
        results['cam2img'] = cam2img

        # crop the gt_depth
        results['gt_depth'] = mmcv.imcrop(results['gt_depth'], bboxes=bboxes)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size = {self.crop_size}'
        return repr_str


@TRANSFORMS.register_module()
class RandomCropImageWithDepth(BaseTransform):
    def __init__(self,
                 crop_size: Union[int, Tuple[int, int]],
                 thred: int = 0.5) -> None:
        super().__init__()
        assert isinstance(crop_size, int) or (
                isinstance(crop_size, tuple) and len(crop_size) == 2
        ), 'The expected crop_size is an integer, or a tuple containing two '
        'intergers'

        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        assert crop_size[0] > 0 and crop_size[1] > 0
        self.crop_size = crop_size

        self.thred = thred

    def transform(self, results: dict) -> dict:
        crop_height, crop_width = self.crop_size[0], self.crop_size[1]

        assert 'img' in results, '`img` is not found in results'
        img = results['img']
        img_height, img_width = img.shape[:2]

        assert crop_height <= img_height and crop_width <= img_width, \
            f'Crop size {self.crop_size} is larger than image size '

        assert 'gt_depth' in results, '`gt_depth` is not found in results'
        num_pts = (results['gt_depth'] > 0).sum()

        while True:
            x1 = np.random.randint(0, img_width - crop_width)
            y1 = np.random.randint(0, img_height - crop_height)
            x2 = x1 + crop_width - 1
            y2 = y1 + crop_height - 1
            bboxes = np.array([x1, y1, x2, y2])
            # check if the cropped gt_depth has enough points
            num_pts_in_crop = (mmcv.imcrop(results['gt_depth'], bboxes=bboxes) > 0).sum()
            rate_pts = num_pts_in_crop / num_pts
            if rate_pts >= self.thred:
                break

        # crop the image
        img = mmcv.imcrop(results['img'], bboxes=bboxes)
        img_shape = img.shape[:2]
        results['img'] = img
        results['img_shape'] = img_shape
        results['crop_bboxes'] = (x1, y1, x2, y2)

        # crop the depth
        results['depth'] = mmcv.imcrop(results['depth'], bboxes=bboxes)

        # crop the cam2img
        cam2img = results['cam2img']
        cam2img[0, 2] -= x1
        cam2img[1, 2] -= y1
        results['cam2img'] = cam2img

        # crop the gt_depth
        results['gt_depth'] = mmcv.imcrop(results['gt_depth'], bboxes=bboxes)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size = {self.crop_size}, '
        repr_str += f'thred = {self.thred}, '
        repr_str += f'patience = {self.patience})'
        return repr_str


@TRANSFORMS.register_module()
class BottomCropImageWithDepth(BaseTransform):
    def __init__(self,
                 crop_size: Union[int, Tuple[int, int]]) -> None:
        super().__init__()
        assert isinstance(crop_size, int) or (
                isinstance(crop_size, tuple) and len(crop_size) == 2
        ), 'The expected crop_size is an integer, or a tuple containing two '
        'intergers'

        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        assert crop_size[0] > 0 and crop_size[1] > 0
        self.crop_size = crop_size

    def transform(self, results: dict) -> dict:
        """Apply center crop on results.

        Args:
            results (dict): Result dict contains the data to transform.

        Returns:
            dict: Results with CenterCropped image and semantic segmentation
            map.
        """
        crop_height, crop_width = self.crop_size[0], self.crop_size[1]

        assert 'img' in results, '`img` is not found in results'
        img = results['img']
        img_height, img_width = img.shape[:2]

        assert crop_height <= img_height and crop_width <= img_width, \
            f'Crop size {self.crop_size} is larger than image size '

        y1 = max(0, int(round((img_height - crop_height))))
        x1 = max(0, int(round((img_width - crop_width) / 2.)))
        y2 = min(img_height, y1 + crop_height) - 1
        x2 = min(img_width, x1 + crop_width) - 1
        bboxes = np.array([x1, y1, x2, y2])

        # crop the image
        img = mmcv.imcrop(results['img'], bboxes=bboxes)
        img_shape = img.shape[:2]  # type: ignore
        results['img'] = img
        results['img_shape'] = img_shape
        results['crop_bboxes'] = (x1, y1, x2, y2)

        # crop the depth
        results['depth'] = mmcv.imcrop(results['depth'], bboxes=bboxes)

        # crop the cam2img
        cam2img = results['cam2img']
        cam2img[0, 2] -= x1
        cam2img[1, 2] -= y1
        results['cam2img'] = cam2img

        # crop the gt_depth
        results['gt_depth'] = mmcv.imcrop(results['gt_depth'], bboxes=bboxes)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(crop_size = {self.crop_size})'
        return repr_str


@TRANSFORMS.register_module()
class ResizeImageWithDepth(BaseTransform):
    def __init__(self,
                 resize_size: Union[int, Tuple[int, int]],
                 backend: str = 'cv2',
                 interpolation='bilinear',
                 interpolation_depth='nearest') -> None:
        assert isinstance(resize_size, int) or (
                isinstance(resize_size, tuple) and len(resize_size) == 2
        ), 'The expected resize_size is an integer, or a tuple containing two intergers'

        if isinstance(resize_size, int):
            resize_size = (resize_size, resize_size)
        assert resize_size[0] > 0 and resize_size[1] > 0
        self.resize_size = resize_size  # (height, width)

        self.backend = backend
        self.interpolation = interpolation
        self.interpolation_depth = interpolation_depth

    def transform(self, results: dict) -> dict:
        img, w_scale, h_scale = mmcv.imresize(
            results['img'],
            size=(self.resize_size[1], self.resize_size[0]),  # (width, height)
            interpolation=self.interpolation,
            return_scale=True,
            backend=self.backend)
        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['resize_size'] = self.resize_size

        depth = mmcv.imresize(
            results['depth'],
            size=(self.resize_size[1], self.resize_size[0]),  # (width, height)
            interpolation=self.interpolation_depth,
            backend=self.backend)
        results['depth'] = depth

        cam2img = results['cam2img']
        cam2img[0, :] *= w_scale
        cam2img[1, :] *= h_scale
        results['cam2img'] = cam2img

        gt_depth = mmcv.imresize(
            results['gt_depth'],
            size=(self.resize_size[1], self.resize_size[0]),  # (width, height)
            interpolation=self.interpolation_depth,
            backend=self.backend)
        results['gt_depth'] = gt_depth

        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(resize_size={self.resize_size}, '
        repr_str += f'backend={self.backend}, '
        repr_str += f'interpolation={self.interpolation}, '
        repr_str += f'interpolation_depth={self.interpolation_depth})'
        return repr_str


@TRANSFORMS.register_module()
class PadImageWithDepth(BaseTransform):
    def __init__(self,
                 size_divisor: int = 32,
                 pad_val: Union[int, float] = 0) -> None:
        super().__init__()
        self.size_divisor = size_divisor
        self.pad_val = pad_val

    def transform(self, results: dict) -> dict:
        img = results['img']
        img_height, img_width = img.shape[:2]

        pad_left, pad_top, pad_right, pad_bottom = 0, 0, 0, 0
        if img_width % self.size_divisor != 0:
            pad_left = (self.size_divisor - img_width % self.size_divisor) // 2
            pad_right = self.size_divisor - img_width % self.size_divisor - pad_left
        if img_height % self.size_divisor != 0:
            pad_top = (self.size_divisor - img_height % self.size_divisor) // 2
            pad_bottom = self.size_divisor - img_height % self.size_divisor - pad_top
        padding = (pad_left, pad_top, pad_right, pad_bottom)

        results['padding'] = padding
        if sum(padding) > 0:
            img = mmcv.impad(img, padding=padding, pad_val=self.pad_val)
            img_shape = img.shape[:2]
            results['img'] = img
            results['img_shape'] = img_shape

            # pad the depth
            results['depth'] = mmcv.impad(results['depth'], padding=padding, pad_val=self.pad_val)

            # pad the cam2img
            cam2img = results['cam2img']
            cam2img[0, 2] += pad_left
            cam2img[1, 2] += pad_top
            results['cam2img'] = cam2img

            # pad the gt_depth
            results['gt_depth'] = mmcv.impad(results['gt_depth'], padding=padding, pad_val=self.pad_val)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@TRANSFORMS.register_module()
class RandomFlipImageWithDepth(BaseTransform):
    def __init__(self,
                 prob: Optional[Union[float, Iterable[float]]] = None,
                 direction: Union[str, Sequence[Optional[str]]] = 'horizontal') -> None:
        if isinstance(prob, list):
            assert mmengine.is_list_of(prob, float)
            assert 0 <= sum(prob) <= 1
        elif isinstance(prob, float):
            assert 0 <= prob <= 1
        else:
            raise ValueError(f'probs must be float or list of float, but \
                              got `{type(prob)}`.')
        self.prob = prob

        valid_directions = ['horizontal', 'vertical', 'diagonal']
        if isinstance(direction, str):
            assert direction in valid_directions
        elif isinstance(direction, list):
            assert mmengine.is_list_of(direction, str)
            assert set(direction).issubset(set(valid_directions))
        else:
            raise ValueError(f'direction must be either str or list of str, \
                               but got `{type(direction)}`.')
        self.direction = direction

        if isinstance(prob, list):
            assert len(prob) == len(self.direction)

    @cache_randomness
    def _choose_direction(self) -> str:
        """Choose the flip direction according to `prob` and `direction`"""
        if isinstance(self.direction,
                      Sequence) and not isinstance(self.direction, str):
            # None means non-flip
            direction_list: list = list(self.direction) + [None]
        elif isinstance(self.direction, str):
            # None means non-flip
            direction_list = [self.direction, None]

        if isinstance(self.prob, list):
            non_prob: float = 1 - sum(self.prob)
            prob_list = self.prob + [non_prob]
        elif isinstance(self.prob, float):
            non_prob = 1. - self.prob
            # exclude non-flip
            single_ratio = self.prob / (len(direction_list) - 1)
            prob_list = [single_ratio] * (len(direction_list) - 1) + [non_prob]

        cur_dir = np.random.choice(direction_list, p=prob_list)

        return cur_dir

    def _flip(self, results: dict) -> None:
        """Flip images, depth, img2cam, gt_depth"""
        # flip image
        results['img'] = mmcv.imflip(
            results['img'], direction=results['flip_direction'])

        results['depth'] = mmcv.imflip(
            results['depth'], direction=results['flip_direction'])

        cam2img = results['cam2img'].copy()
        height, width = results['img'].shape[:2]
        if results['flip_direction'] in ['horizontal', 'diagonal']:
            cam2img[0, 2] = width - 1 - cam2img[0, 2]
        if results['flip_direction'] in ['vertical', 'diagonal']:
            cam2img[1, 2] = height - 1 - cam2img[1, 2]
        results['cam2img'] = cam2img

        results['gt_depth'] = mmcv.imflip(results['gt_depth'], direction=results['flip_direction'])

    def _flip_on_direction(self, results: dict) -> None:
        """Flip images, depth, img2cam, gt_depth"""
        cur_dir = self._choose_direction()
        if cur_dir is None:
            results['flip'] = False
            results['flip_direction'] = None
        else:
            results['flip'] = True
            results['flip_direction'] = cur_dir
            self._flip(results)

    def transform(self, results: dict) -> dict:
        self._flip_on_direction(results)

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(prob={self.prob}, '
        repr_str += f'direction={self.direction})'

        return repr_str


@TRANSFORMS.register_module()
class AddCoordinates(BaseTransform):
    def __init__(self,
                 normlize: bool) -> None:
        super().__init__()
        self.normlize = normlize

    def transform(self, results: dict) -> dict:
        assert 'img' in results, '`img` is not found in results'
        img = results['img']
        height, width = img.shape[:2]

        if self.normlize:
            x_coords = np.linspace(-1, 1, width, dtype=np.float32)
            y_coords = np.linspace(-1, 1, height, dtype=np.float32)
        else:
            x_coords = np.linspace(0, width - 1, width, dtype=np.float32)
            y_coords = np.linspace(0, height - 1, height, dtype=np.float32)

        xx, yy = np.meshgrid(x_coords, y_coords)  # shape: (H, W)

        pos = np.stack([xx, yy], axis=-1)  # shape: (H, W, 2)

        results['pos'] = pos

        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(normlize={self.normlize}, '

        return repr_str


@TRANSFORMS.register_module()
class PackInputsWithDepth(BaseTransform):
    def __init__(
            self,
            keys: tuple,
            meta_keys: tuple = ('sample_idx', 'img_path', 'ori_shape', 'img_shape',
                                'crop_bboxes', 'resize_size', 'padding', 'flip', 'flip_direction')
    ) -> None:
        self.keys = keys
        self.meta_keys = meta_keys

    def transform(self, results: Union[dict, List[dict]]) -> Union[dict, List[dict]]:
        if isinstance(results, list):
            if len(results) == 1:
                # simple test
                return self.pack_single_results(results[0])
            pack_results = []
            for single_result in results:
                pack_results.append(self.pack_single_results(single_result))
            return pack_results
        # norm training and simple testing
        elif isinstance(results, dict):
            return self.pack_single_results(results)
        else:
            raise NotImplementedError

    def pack_single_results(self, results: dict) -> dict:
        img = results['img']
        if len(img.shape) < 3:
            img = np.expand_dims(img, -1)
        # To improve the computational speed by by 3-5 times, apply:
        # `torch.permute()` rather than `np.transpose()`.
        # Refer to https://github.com/open-mmlab/mmdetection/pull/9533
        # for more details
        if img.flags.c_contiguous:
            img = to_tensor(img).permute(2, 0, 1).contiguous()
        else:
            img = to_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)))
        results['img'] = img

        depth = results['depth']
        if len(depth.shape) < 3:
            depth = np.expand_dims(depth, -1)
        if depth.flags.c_contiguous:
            depth = to_tensor(depth).permute(2, 0, 1).contiguous()
        else:
            depth = to_tensor(np.ascontiguousarray(depth.transpose(2, 0, 1)))
        results['depth'] = depth

        pos = results['pos']
        if pos.flags.c_contiguous:
            pos = to_tensor(pos).permute(2, 0, 1).contiguous()
        else:
            pos = to_tensor(np.ascontiguousarray(pos.transpose(2, 0, 1)))
        results['pos'] = pos

        results['cam2img'] = to_tensor(results['cam2img'])

        gt_depth = results['gt_depth']
        if len(gt_depth.shape) < 3:
            gt_depth = np.expand_dims(gt_depth, -1)
        if gt_depth.flags.c_contiguous:
            gt_depth = to_tensor(gt_depth).permute(2, 0, 1).contiguous()
        else:
            gt_depth = to_tensor(np.ascontiguousarray(gt_depth.transpose(2, 0, 1)))
        results['gt_depth'] = gt_depth

        input = {}
        data_sample = DepDataSample()
        for key in self.keys:
            if key == 'gt_depth':
                data_sample.gt_depth = PixelData(depth=results[key])
            elif key in results:
                input[key] = results[key]
            else:
                raise NotImplementedError(
                    f'Please modified `PackDetInputsWithDepth` to put {key} to corresponding field')

        data_metas = {}
        for key in self.meta_keys:
            if key in results:
                data_metas[key] = results[key]
        data_sample.set_metainfo(data_metas)

        packed_results = dict()
        packed_results['inputs'] = input
        packed_results['data_samples'] = data_sample

        return packed_results

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(keys={self.keys})'
        repr_str += f'(meta_keys={self.meta_keys})'
        return repr_str


class DepDataSample(BaseDataElement):
    @property
    def gt_depth(self) -> PixelData:
        return self._gt_depth

    @gt_depth.setter
    def gt_depth(self, value: PixelData):
        self.set_field(value, '_gt_depth', dtype=PixelData)

    @gt_depth.deleter
    def gt_depth(self):
        del self._gt_depth

    @property
    def pred_depth(self) -> PixelData:
        return self._pred_depth

    @pred_depth.setter
    def pred_depth(self, value: PixelData):
        self.set_field(value, '_pred_depth', dtype=PixelData)

    @pred_depth.deleter
    def pred_depth(self):
        del self._pred_depth


SampleList = List[DepDataSample]
OptSampleList = Optional[SampleList]
ForwardResults = Union[Dict[str, torch.Tensor], List[DepDataSample], Tuple[torch.Tensor], torch.Tensor]

PixelList = List[PixelData]
OptPixelList = Optional[PixelList]
