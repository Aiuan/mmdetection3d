import os
from typing import Callable, List, Union

import numpy as np

from mmdet3d.registry import DATASETS
from mmdet3d.structures import CameraInstance3DBoxes
from mmdet3d.datasets.det3d_dataset import Det3DDataset


@DATASETS.register_module()
class VodDataset(Det3DDataset):
    METAINFO = {
        'classes': ('Car', 'Pedestrian', 'Cyclist'),
        'palette': [(165, 42, 42), (106, 0, 228), (119, 11, 32)]
    }

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 pipeline: List[Union[dict, Callable]] = [],
                 modality: dict = dict(use_lidar=True, use_camera=False),
                 default_cam_key: str = 'CAM2',
                 load_type: str = 'frame_based',
                 box_type_3d: str = 'LiDAR',
                 filter_empty_gt: bool = True,
                 test_mode: bool = False,
                 **kwargs) -> None:
        assert load_type in ('frame_based')
        self.load_type = load_type

        assert box_type_3d.lower() in ('lidar', 'camera')

        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            modality=modality,
            default_cam_key=default_cam_key,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            **kwargs)

    @staticmethod
    def convert_plane_cam2lidar(plane, lidar2cam):
        plane = np.array(plane, dtype=np.float32)

        lidar2cam = np.array(lidar2cam, dtype=np.float32)
        cam2lidar = np.linalg.inv(lidar2cam)

        (plane_norm_cam, plane_off_cam) = (plane[:3], -plane[:3] * plane[3])

        plane_norm_lidar = (cam2lidar[:3, :3] @ plane_norm_cam[:, None])[:, 0]
        plane_off_lidar = (cam2lidar[:3, :3] @ plane_off_cam[:, None][:, 0] + cam2lidar[:3, 3])

        plane_lidar = np.zeros_like(plane_norm_lidar, shape=(4,))
        plane_lidar[:3] = plane_norm_lidar
        plane_lidar[3] = -plane_norm_lidar.T @ plane_off_lidar

        return plane

    def parse_data_info(self, info: dict) -> dict:
        if self.modality['use_lidar']:
            info['num_pts_feats'] = info['lidar_points']['num_pts_feats']

            info['lidar_points']['lidar_path'] = os.path.join(
                self.data_prefix.get('pts', ''), info['lidar_points']['lidar_path'])
            info['lidar_path'] = info['lidar_points']['lidar_path']

            info['plane'] = self.convert_plane_cam2lidar(
                info['plane'], info['images'][self.default_cam_key]['lidar2cam'])

        if self.modality['use_camera']:
            for cam_id, img_info in info['images'].items():
                if cam_id in self.data_prefix.keys():
                    img_info['img_path'] = os.path.join(
                        self.data_prefix[cam_id], img_info['img_path'])
                else:
                    img_info['img_path'] = os.path.join(
                        self.data_prefix.get('img', ''), img_info['img_path'])

            info['img_path'] = info['images'][self.default_cam_key]['img_path']
            info['lidar2cam'] = np.array(info['images'][self.default_cam_key]['lidar2cam'], dtype=np.float32)
            info['cam2img'] = np.array(info['images'][self.default_cam_key]['cam2img'], dtype=np.float32)
            info['lidar2img'] = np.array(info['images'][self.default_cam_key]['lidar2img'], dtype=np.float32)

        if not self.test_mode:
            info['ann_info'] = self.parse_ann_info(info)
        if self.test_mode and self.load_eval_anns:
            info['eval_ann_info'] = self.parse_ann_info(info)

        return info

    def parse_ann_info(self, info: dict) -> dict:
        name_mapping = {
            'bbox': 'gt_bboxes',
            'bbox_label': 'gt_bboxes_labels',
            'bbox_3d': 'gt_bboxes_3d',
            'bbox_label_3d': 'gt_labels_3d',
            'center_2d': 'centers_2d',
            'depth': 'depths',
        }

        dtype_mapping = {
            'gt_bboxes': np.float32,
            'gt_bboxes_labels': np.int64,
            'gt_bboxes_3d': np.float32,
            'gt_labels_3d': np.int64,
            'centers_2d': np.float32,
            'depths': np.float32,
            'truncated': np.float32,
            'occluded': np.int64,
            'alpha': np.float32,
            'score': np.float32,
            'num_lidar_pts': np.int64,
            'id': np.int64
        }

        instances = info['instances']

        ann_info = dict()
        ann_info['instances'] = instances

        if len(instances) > 0:
            for key in instances[0].keys():
                values = [instance[key] for instance in instances]

                # map the original dataset label to training label
                if 'label' in key:
                    values = [self.label_mapping[value] for value in values]

                # map the raw name to new name
                if key in name_mapping.keys():
                    key_mapped = name_mapping[key]
                else:
                    key_mapped = key

                # to numpy array
                if key_mapped in dtype_mapping.keys():
                    values = np.array(values, dtype=dtype_mapping[key_mapped])
                else:
                    values = np.array(values)

                ann_info[key_mapped] = values

            # calculate the number of instances in each class
            labels, counts = np.unique(ann_info['gt_labels_3d'], return_counts=True)
            for label in range(len(self.METAINFO['classes'])):
                if label in labels:
                    self.num_ins_per_cat[label] += counts[labels.tolist().index(label)]
        else:
            ann_info['gt_bboxes'] = np.zeros((0, 4), dtype=np.float32)
            ann_info['gt_bboxes_labels'] = np.array(0, dtype=np.int64)
            ann_info['gt_bboxes_3d'] = np.zeros((0, 7), dtype=np.float32)
            ann_info['gt_labels_3d'] = np.zeros(0, dtype=np.int64)
            ann_info['centers_2d'] = np.zeros((0, 2), dtype=np.float32)
            ann_info['depths'] = np.zeros((0), dtype=np.float32)
            ann_info['truncated'] = np.zeros((0), dtype=np.float32)
            ann_info['occluded'] = np.zeros((0), dtype=np.int64)
            ann_info['alpha'] = np.zeros((0), dtype=np.float32)
            ann_info['score'] = np.zeros((0), dtype=np.float32)
            ann_info['num_lidar_pts'] = np.zeros((0), dtype=np.int64)
            ann_info['id'] = np.zeros((0), dtype=np.int64)

        ann_info = self._remove_dontcare(ann_info)

        # convert gt_bboxes_3d to velodyne coordinates with `lidar2cam`
        lidar2cam = np.array(info['images'][self.default_cam_key]['lidar2cam'], dtype=np.float32)
        cam2lidar = np.linalg.inv(lidar2cam)
        gt_bboxes_3d = CameraInstance3DBoxes(ann_info['gt_bboxes_3d']).convert_to(self.box_mode_3d, cam2lidar)
        ann_info['gt_bboxes_3d'] = gt_bboxes_3d

        return ann_info
