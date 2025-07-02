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
                 load_type: str = 'sv_based',
                 box_type_3d: str = 'LiDAR',
                 filter_empty_gt: bool = True,
                 test_mode: bool = False,
                 **kwargs) -> None:
        assert load_type in ('sv_based', 'mv_based')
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

        if not self.test_mode:
            info['ann_info'] = self.parse_ann_info(info)
        if self.test_mode and self.load_eval_anns:
            info['eval_ann_info'] = self.parse_ann_info(info)

        return info

    def parse_ann_info(self, info: dict) -> dict:
        collect_infos = [
            # raw_key, mapped_key, mv_format, dtype, empty_shape
            ['bbox_3d', 'gt_bboxes_3d', False, np.float32, (0, 7)],
            ['bbox_label_3d', 'gt_labels_3d', False, np.int64, (0,)],
            ['bbox', 'gt_bboxes', True, np.float32, (0, 4)],
            ['bbox_label', 'gt_labels', True, np.int64, (0,)],
            ['center_2d', 'centers_2d', True, np.float32, (0, 2)],
            ['depth', 'depths', True, np.float32, (0,)],
        ]

        ann_info = dict()
        instances = info['instances']
        cam_instances = info['cam_instances']
        for i in range(len(collect_infos)):
            raw_key, mapped_key, mv_format, dtype, empty_shape = collect_infos[i]

            if mv_format and self.load_type == 'mv_based':
                values_list = []
                for cam in cam_instances.keys():
                    # values = [instance[raw_key] for instance in cam_instances[cam]]
                    values = [instance[raw_key] for instance in instances]
                    if 'label' in raw_key:
                        values = [self.label_mapping[value] for value in values]
                    if len(values) > 0:
                        values = np.array(values, dtype=dtype)
                    else:
                        values = np.zeros(empty_shape, dtype=dtype)
                    values_list.append(values)
                ann_info[mapped_key] = values_list
            else:
                values = [instance[raw_key] for instance in instances]
                if 'label' in raw_key:
                    values = [self.label_mapping[value] for value in values]
                if len(values) > 0:
                    values = np.array(values, dtype=dtype)
                else:
                    values = np.zeros(empty_shape, dtype=dtype)
                ann_info[mapped_key] = values

        # calculate the number of instances in each class
        labels, counts = np.unique(ann_info['gt_labels_3d'], return_counts=True)
        for label in range(len(self.METAINFO['classes'])):
            if label in labels:
                self.num_ins_per_cat[label] += counts[labels.tolist().index(label)]

        # remove_dontcare
        if self.load_type == 'mv_based':
            filter_mask = ann_info['gt_labels_3d'] > -1
            filter_mask_list = [x > -1 for x in ann_info['gt_labels']]
            for i in range(len(collect_infos)):
                _, mapped_key, mv_format, _, _ = collect_infos[i]
                if mv_format:
                    for j in range(len(ann_info[mapped_key])):
                        ann_info[mapped_key][j] = ann_info[mapped_key][j][filter_mask_list[j]]
                else:
                    ann_info[mapped_key] = ann_info[mapped_key][filter_mask]
        else:
            filter_mask = ann_info['gt_labels_3d'] > -1
            for i in range(len(collect_infos)):
                _, mapped_key, _, _, _ = collect_infos[i]
                ann_info[mapped_key] = ann_info[mapped_key][filter_mask]

        # convert gt_bboxes_3d to velodyne coordinates with `lidar2cam`
        lidar2cam = np.array(info['images'][self.default_cam_key]['lidar2cam'], dtype=np.float32)
        cam2lidar = np.linalg.inv(lidar2cam)
        gt_bboxes_3d = CameraInstance3DBoxes(ann_info['gt_bboxes_3d']).convert_to(self.box_mode_3d, cam2lidar)
        ann_info['gt_bboxes_3d'] = gt_bboxes_3d

        return ann_info
