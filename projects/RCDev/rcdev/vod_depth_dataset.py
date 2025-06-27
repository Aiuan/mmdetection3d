import os
from typing import Callable, List, Optional, Union

import numpy as np
from mmdet3d.registry import DATASETS
from mmengine.dataset import BaseDataset


@DATASETS.register_module()
class VodDepthDataset(BaseDataset):
    def __init__(self,
                 data_root: Optional[str] = None,
                 ann_file: str = '',
                 metainfo: Optional[dict] = None,
                 data_prefix: dict = dict(img='label_2', depth='depth', gt_depth='gt_depth'),
                 pipeline: List[Union[dict, Callable]] = [],
                 test_mode: bool = False,
                 backend_args: Optional[dict] = None,
                 **kwargs) -> None:
        super().__init__(
            ann_file=ann_file,
            metainfo=metainfo,
            data_root=data_root,
            data_prefix=data_prefix,
            pipeline=pipeline,
            test_mode=test_mode,
            **kwargs)
        self.backend_args = backend_args

    def parse_data_info(self, info: dict) -> dict:
        info['img_path'] = os.path.join(self.data_prefix.get('img', ''), info['img_path'])
        info['depth_path'] = os.path.join(self.data_prefix.get('depth', ''), info['depth_path'])
        info['cam2img'] = np.array(info['cam2img'], dtype=np.float32)
        info['gt_depth_path'] = os.path.join(self.data_prefix.get('gt_depth', ''), info['gt_depth_path'])
        return info
