import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union, no_type_check
import shutil
import math
import warnings
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import mmengine
from mmengine import ConfigDict
from mmengine.model import BaseModel, BaseModule, ModuleList, ModuleDict, constant_init, xavier_init
from mmengine.optim import OptimWrapper, CosineAnnealingLR, CosineAnnealingMomentum
from mmengine.structures import InstanceData
from mmengine.utils import deprecated_api_warning
from mmcv.cnn.bricks.transformer import FFN
from mmcv.ops import MultiScaleDeformableAttention
from mmdet.models.layers import LearnedPositionalEncoding
from mmdet3d.models.dense_heads import Anchor3DHead
from mmdet3d.structures import DepthInstance3DBoxes

from crip.dataset import Det3dDataset
from crip.utils import recursive_to, Logger
from crip.eval import Det3dEvaluator

# Configuration
root_output = f'./work_dirs/radar_rawdata_3class'
root_dataset = '/mnt/HotDisk/personal_data/aify/data_CRLP/Det3d'
input_modality = 'radar_rawdata'
class_names = ['Car', 'Pedestrian', 'Cyclist']
class_name_mapping = {
    'car': 'Car',
    'bus': 'Car',
    'truck': 'Car',
    'special_vehicle': 'Car',
    'pedestrian': 'Pedestrian',
    'motorcyclist': 'Cyclist',
    'motorcycle': 'Cyclist',
    'cyclist': 'Cyclist',
    'cycle': 'Cyclist',
    'tricyclist': 'Cyclist',
    'tricycle': 'Cyclist'}
period = 10
eval_cfg_list = [
    {'prefix': 'Harsh', 'iou_thresholds': [0.7, 0.5, 0.5], 'ap_method': 'R40'},
    {'prefix': 'Loose', 'iou_thresholds': [0.5, 0.3, 0.3], 'ap_method': 'R40'},
]

# torch.autograd.set_detect_anomaly(True)


class Model(BaseModel):
    def __init__(self):
        super().__init__()

        self.radar_encoder = RadarEncoder()

        self.loss_map_weights = [1.0, 0.1, 0.001]  # r, ra, rae

        self.bbox_head = Anchor3DHead(
            num_classes=len(class_names),
            in_channels=self.radar_encoder.embed_dims,
            feat_channels=self.radar_encoder.embed_dims,
            use_direction_classifier=True,
            anchor_generator=dict(
                type='Anchor3DRangeGenerator',
                ranges=[
                    [-51.2, 0, -2.39, 51.2, 51.2, -2.39],
                    [-51.2, 0, -2.57, 51.2, 51.2, -2.57],
                    [-51.2, 0, -2.48, 51.2, 51.2, -2.48]
                ],
                sizes=[[4.65, 2.01, 1.69], [0.69, 0.73, 1.64], [1.82, 0.82, 1.39]],
                rotations=[0, 1.57],
                reshape_out=False),
            diff_rad_by_sin=True,
            bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
            loss_cls=dict(
                type='mmdet.FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0),
            loss_bbox=dict(
                type='mmdet.SmoothL1Loss',
                beta=1.0 / 9.0,
                loss_weight=2.0),
            loss_dir=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=0.2),
            train_cfg=ConfigDict(
                assigner=[
                    dict(  # for Car
                        type='Max3DIoUAssigner',
                        iou_calculator=dict(type='BboxOverlapsNearest3D'),
                        pos_iou_thr=0.6,
                        neg_iou_thr=0.45,
                        min_pos_iou=0.45,
                        ignore_iof_thr=-1),
                    dict(  # for Pedestrian
                        type='Max3DIoUAssigner',
                        iou_calculator=dict(type='BboxOverlapsNearest3D'),
                        pos_iou_thr=0.35,
                        neg_iou_thr=0.2,
                        min_pos_iou=0.2,
                        ignore_iof_thr=-1),
                    dict(  # for Cyclist
                        type='Max3DIoUAssigner',
                        iou_calculator=dict(type='BboxOverlapsNearest3D'),
                        pos_iou_thr=0.35,
                        neg_iou_thr=0.2,
                        min_pos_iou=0.2,
                        ignore_iof_thr=-1),
                ],
                allowed_border=0,
                pos_weight=-1,
                debug=False),
            test_cfg=ConfigDict(
                use_rotate_nms=True,
                nms_across_levels=False,
                nms_thr=0.01,
                score_thr=0.1,
                min_bbox_size=0,
                nms_pre=100,
                max_num=100)
        )

    def forward(self, batch_data):
        data_real = batch_data['data_real']
        data_imag = batch_data['data_imag']
        lidar2radar = batch_data['lidar2radar']
        radar_meta = batch_data['radar_meta']

        feats, intermediate_feats = self.radar_encoder(data_real, data_imag, lidar2radar, radar_meta)
        feats = [feats]

        cls_score, bbox_pred, dir_cls_pred = self.bbox_head(feats)

        return cls_score, bbox_pred, dir_cls_pred, intermediate_feats

    def loss(self, batch_data):
        cls_score, bbox_pred, dir_cls_pred, intermediate_feats = self.forward(batch_data)

        gt_boxes = batch_data['gt_boxes']
        gt_labels = batch_data['gt_labels']
        batch_gt_instances_3d = []
        batch_input_metas = []
        for (bboxes_3d, labels_3d) in zip(gt_boxes, gt_labels):
            box_type_3d = DepthInstance3DBoxes
            bboxes_3d = box_type_3d(bboxes_3d, box_dim=7)
            gt_instances_3d = InstanceData(bboxes_3d=bboxes_3d, labels_3d=labels_3d)
            batch_gt_instances_3d.append(gt_instances_3d)

            batch_input_metas.append({'box_type_3d': box_type_3d})

        losses = self.bbox_head.loss_by_feat(
            cls_score, bbox_pred, dir_cls_pred, batch_gt_instances_3d, batch_input_metas)
        _, log_vars = self.parse_losses(losses)

        # auxiliary loss
        pred_map_r = []
        pred_map_ra = []
        pred_map_rae = []
        for feat in intermediate_feats:
            pred_map_r.append(feat[0])
            pred_map_ra.append(feat[2].mean(dim=[2]))
            pred_map_rae.append(feat[3].mean(dim=[2]))

        with torch.no_grad():
            gt_boxes = batch_data['gt_boxes']
            lidar2radar = batch_data['lidar2radar']
            radar_meta = batch_data['radar_meta']
            range_size = self.radar_encoder.range_size
            azimuth_size = self.radar_encoder.azimuth_size
            elevation_size = self.radar_encoder.elevation_size
            device = lidar2radar.device
            gt_map_r = []
            gt_map_ra = []
            gt_map_rae = []
            for i in range(len(gt_boxes)):
                this_gt_boxes = gt_boxes[i]
                this_lidar2radar = lidar2radar[i]
                this_radar_meta = radar_meta[i]

                this_xyz = this_gt_boxes[:, :3]
                this_lwh = this_gt_boxes[:, 3:6]
                this_rot = this_gt_boxes[:, 6]
                this_rot_sin = torch.sin(this_rot)
                this_rot_cos = torch.cos(this_rot)
                this_rot_mat_T = torch.eye(3, device=device, dtype=torch.float32).tile(this_rot.shape[0], 1, 1)
                this_rot_mat_T[:, 0, 0] = this_rot_cos
                this_rot_mat_T[:, 0, 1] = this_rot_sin
                this_rot_mat_T[:, 1, 0] = -this_rot_sin
                this_rot_mat_T[:, 1, 1] = this_rot_cos
                this_corners = torch.from_numpy(
                    np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)).to(
                    device=device, dtype=torch.float32)
                this_corners = this_corners - this_corners.new_tensor([0.5, 0.5, 0])
                this_corners = this_lwh.view([-1, 1, 3]) * this_corners.reshape([1, 8, 3])
                this_corners = this_corners @ this_rot_mat_T + this_xyz.view([-1, 1, 3])

                this_xyz_radar = this_xyz @ this_lidar2radar[:3, :3].T + this_lidar2radar[:3, 3]  # (N, 3)
                this_xyz_radar_rae_normalized = RadarPerceptionTransformer.radar_points_normalize(
                    this_xyz_radar, this_radar_meta)
                this_xyz_radar_rae = this_xyz_radar_rae_normalized * this_xyz_radar_rae_normalized.new_tensor([
                    range_size, azimuth_size, elevation_size]).view(1, 3)

                this_corners_radar = this_corners.view(-1, 3) @ this_lidar2radar[:3, :3].T + this_lidar2radar[:3, 3]
                this_corners_radar = this_corners_radar.view(this_corners.shape)  # (N, 8, 3)
                this_corners_radar_rae_normalized = RadarPerceptionTransformer.radar_points_normalize(
                    this_corners_radar, this_radar_meta)
                this_corners_radar_rae = this_corners_radar_rae_normalized * this_corners_radar_rae_normalized.new_tensor(
                    [
                        range_size, azimuth_size, elevation_size]).view(1, 1, 3)

                map_r = torch.zeros((range_size,), device=device, dtype=torch.float32)
                map_ra = torch.zeros((range_size, azimuth_size), device=device, dtype=torch.float32)
                map_rae = torch.zeros((range_size, azimuth_size, elevation_size), device=device, dtype=torch.float32)
                for j in range(len(this_gt_boxes)):
                    # find mean
                    cur_range_center = this_xyz_radar_rae[j, 0]
                    cur_azimuth_center = this_xyz_radar_rae[j, 1]
                    cur_elevation_center = this_xyz_radar_rae[j, 2]

                    # find sigma
                    cur_range_max = this_corners_radar_rae[j, :, 0].max()
                    cur_range_min = this_corners_radar_rae[j, :, 0].min()

                    cur_azimuth_max = this_corners_radar_rae[j, :, 1].max()
                    cur_azimuth_min = this_corners_radar_rae[j, :, 1].min()

                    cur_elevation_max = this_corners_radar_rae[j, :, 2].max()
                    cur_elevation_min = this_corners_radar_rae[j, :, 2].min()

                    # amplitude gain
                    # amp = this_lwh[j, 0] * this_lwh[j, 1] * this_lwh[j, 2] / (this_rae_radar[j, 0] ** 4)

                    map_r = torch.maximum(map_r, self.gaussian(
                        size=[range_size],
                        mean=[cur_range_center],
                        sigma=[(cur_range_max - cur_range_min) / 2],
                        device=device))

                    map_ra = torch.maximum(map_ra, self.gaussian(
                        size=[range_size, azimuth_size],
                        mean=[cur_range_center, cur_azimuth_center],
                        sigma=[
                            (cur_range_max - cur_range_min) / 2,
                            (cur_azimuth_max - cur_azimuth_min) / 2
                        ],
                        device=device))
                    # plt.imshow(np.log10(map_ra.detach().cpu().numpy() + 1), cmap='jet', origin='lower')
                    # plt.colorbar(label='Intensity')
                    # plt.gca().set_aspect('auto')
                    # plt.savefig(f'./runs/map_ra_{i}_{j}')
                    # plt.close()

                    map_rae = torch.maximum(map_rae, self.gaussian(
                        size=[range_size, azimuth_size, elevation_size],
                        mean=[cur_range_center, cur_azimuth_center, cur_elevation_center],
                        sigma=[
                            (cur_range_max - cur_range_min) / 2,
                            (cur_azimuth_max - cur_azimuth_min) / 2,
                            (cur_elevation_max - cur_elevation_min) / 2
                        ],
                        device=device))
                gt_map_r.append(map_r)
                gt_map_ra.append(map_ra)
                gt_map_rae.append(map_rae)

            gt_map_r = torch.stack(gt_map_r, dim=0)
            gt_map_ra = torch.stack(gt_map_ra, dim=0)
            gt_map_rae = torch.stack(gt_map_rae, dim=0)

        loss_map_r = 0
        loss_map_ra = 0
        loss_map_rae = 0
        for i in range(self.radar_encoder.num_fourier_blocks):
            loss_map_r += self.heatmap_focal_loss(pred=pred_map_r[i], gt=gt_map_r)
            loss_map_ra += self.heatmap_focal_loss(pred=pred_map_ra[i], gt=gt_map_ra)
            loss_map_rae += self.heatmap_focal_loss(pred=pred_map_rae[i], gt=gt_map_rae)
        loss_map_r /= self.radar_encoder.num_fourier_blocks
        loss_map_ra /= self.radar_encoder.num_fourier_blocks
        loss_map_rae /= self.radar_encoder.num_fourier_blocks
        loss_map_r *= self.loss_map_weights[0]
        loss_map_ra *= self.loss_map_weights[1]
        loss_map_rae *= self.loss_map_weights[2]

        log_vars['loss'] += (loss_map_r + loss_map_ra + loss_map_rae)
        log_vars['loss_map_r'] = loss_map_r
        log_vars['loss_map_ra'] = loss_map_ra
        log_vars['loss_map_rae'] = loss_map_rae

        return log_vars['loss'], log_vars

    @staticmethod
    def heatmap_focal_loss(pred, gt, alpha=4, gamma=2, eps=1e-3):
        pred = pred.sigmoid()
        pred = torch.clamp(pred, eps, 1 - eps)

        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()
        neg_weight = torch.pow(1 - gt, alpha)

        pos_loss = -torch.log(pred) * torch.pow(1 - pred, gamma) * pos_inds
        neg_loss = -torch.log(1 - pred) * torch.pow(pred, gamma) * neg_weight * neg_inds

        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()

        num_pos = pos_inds.sum()
        if num_pos == 0:
            loss = neg_loss
        else:
            loss = (pos_loss + neg_loss) / num_pos

        return loss

    @staticmethod
    def gaussian(size, mean, sigma, device, eps=1e-3, thred=1e-3):
        assert len(size) == len(mean) == len(sigma)
        num_dims = len(size)

        sigma = [torch.clamp(s, min=eps) for s in sigma]

        coords = [torch.arange(s, device=device, dtype=torch.float32) for s in size]
        grids = torch.meshgrid(*coords, indexing='ij')

        norms = [(grids[i] - mean[i]) / sigma[i] for i in range(num_dims)]

        gaussian = torch.exp(-0.5 * torch.stack([n ** 2 for n in norms], dim=-1).sum(dim=-1))
        # avoid nan
        # gaussian = torch.where(torch.isnan(gaussian), torch.zeros_like(gaussian), gaussian)

        gaussian_max = gaussian.max()
        if gaussian_max > 0:
            gaussian = gaussian / gaussian_max

        gaussian = torch.where(gaussian < thred, torch.zeros_like(gaussian), gaussian)

        return gaussian

    def predict(self, batch_data):
        cls_score, bbox_pred, dir_cls_pred, _ = self.forward(batch_data)

        batch_size = len(batch_data['idx'])
        box_type_3d = DepthInstance3DBoxes
        batch_input_metas = [{'box_type_3d': box_type_3d} for _ in range(batch_size)]

        predictions = self.bbox_head.predict_by_feat(
            cls_score, bbox_pred, dir_cls_pred, batch_input_metas)

        pred_boxes, pred_labels, pred_scores = [], [], []
        for prediction in predictions:
            pred_boxes.append(prediction['bboxes_3d'].tensor)
            pred_labels.append(prediction['labels_3d'])
            pred_scores.append(prediction['scores_3d'])

        return pred_boxes, pred_labels, pred_scores


class RadarEncoder(BaseModule):
    def __init__(self):
        super().__init__()

        self.num_fixed = 1
        self.num_learnable = 0
        self.num_fourier_blocks = self.num_fixed + self.num_learnable

        self.range_size = 256
        self.doppler_size = 128
        self.rx_size = 16
        self.tx_size = 12
        self.azimuth_size = 86
        self.elevation_size = 7

        self.fourier_blocks = ModuleList([
            FourierBlock(
                range_size=self.range_size,
                doppler_size=self.doppler_size,
                rx_size=self.rx_size,
                tx_size=self.tx_size,
                azimuth_size=self.azimuth_size,
                elevation_size=self.elevation_size,
                learnable_fourier=False
            )
            if i < self.num_fixed else FourierBlock(
                range_size=self.range_size,
                doppler_size=self.doppler_size,
                rx_size=self.rx_size,
                tx_size=self.tx_size,
                azimuth_size=self.azimuth_size,
                elevation_size=self.elevation_size,
                learnable_fourier=True
            )
            for i in range(self.num_fourier_blocks)
        ])

        self.embed_dims = self.num_fourier_blocks * self.doppler_size
        self.bev_h = 64
        self.bev_w = 128
        self.num_layers = 3
        self.pc_range = [-51.2, 0, -5.0, 51.2, 51.2, 1.4]
        self.num_points_in_pillar = 4
        self.num_heads = 8
        self.num_levels = 1
        self.num_points_factor_sa = 2
        self.num_points_factor_ca = 4

        self.transform_layer = RadarPerceptionTransformer(
            bev_h=self.bev_h,
            bev_w=self.bev_w,
            embed_dims=self.embed_dims,
            num_layers=self.num_layers,
            pc_range=self.pc_range,
            num_points_in_pillar=self.num_points_in_pillar,
            num_heads=self.num_heads,
            num_levels=self.num_levels,
            num_points_factor_sa=self.num_points_factor_sa,
            num_points_factor_ca=self.num_points_factor_ca,
            range_size=self.range_size,
            azimuth_size=self.azimuth_size,
            elevation_size=self.elevation_size
        )

    def dc_offset_compensation(self, data_real, data_imag, dim):
        mean_real = torch.mean(data_real, dim=dim, keepdim=True)
        mean_imag = torch.mean(data_imag, dim=dim, keepdim=True)

        data_real = data_real - mean_real
        data_imag = data_imag - mean_imag

        return data_real, data_imag

    def forward(self, data_real, data_imag, lidar2radar, radar_meta):
        data_real, data_imag = self.dc_offset_compensation(data_real, data_imag, dim=1)

        feats = []
        intermediate_feats = []
        for i in range(self.num_fourier_blocks):
            feat, intermediate_feat = self.fourier_blocks[i](data_real, data_imag)
            feats.append(feat)
            intermediate_feats.append(intermediate_feat)

        feats = torch.stack(feats, dim=1)  # (B, num_fourier_blocks, R, D, A, E)
        feats = feats.permute(0, 1, 3, 5, 4, 2)  # (B, num_fourier_blocks, D, E, A, R)
        feats = feats.contiguous()
        feats = feats.flatten(start_dim=1, end_dim=2)  # (B, num_fourier_blocks * D, E, A, R)

        # extract bev features
        feats = self.transform_layer(feats, lidar2radar, radar_meta)  # (B, H*W, C)
        feats = feats.permute(0, 2, 1)  # (B, C, H*W)
        feats = feats.view(feats.shape[0], self.embed_dims, self.bev_h, self.bev_w)  # (B, C, H, W)

        return feats, intermediate_feats


def calculate_TIRadar_antenna_array():
    num_rx = 16
    rx_id = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    rx_position_azimuth = np.array([11, 12, 13, 14, 50, 51, 52, 53, 46, 47, 48, 49, 0, 1, 2, 3])  # ordered by rx_id
    rx_position_elevation = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # ordered by rx_id

    num_tx = 12
    tx_id = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    tx_position_azimuth = np.array([11, 10, 9, 32, 28, 24, 20, 16, 12, 8, 4, 0])  # ordered by tx_id
    tx_position_elevation = np.array([6, 4, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # ordered by tx_id

    rx_id_onboard = np.array([12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7])
    tx_id_onboard = np.array([11, 10, 9, 2, 1, 0, 8, 7, 6, 5, 4, 3])

    tx_id_transfer_order = np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0])  # according to configuration
    rx_id_receive_order = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])  # consistent with rx_id

    virtual_array_azimuth = np.tile(tx_position_azimuth, (num_rx, 1)) + \
                            np.tile(rx_position_azimuth, (num_tx, 1)).T
    virtual_array_elevation = np.tile(tx_position_elevation, (num_rx, 1)) + \
                              np.tile(rx_position_elevation, (num_tx, 1)).T
    virtual_array_tx_id = np.tile(tx_id.reshape(1, -1), (num_rx, 1))
    virtual_array_rx_id = np.tile(rx_id.reshape(-1, 1), (1, num_tx))

    # 192 * 4: azimuth0-85, elevation0-6, rx_id, tx_id
    virtual_array = np.hstack(
        (
            virtual_array_azimuth.reshape((-1, 1), order='F'),
            virtual_array_elevation.reshape((-1, 1), order='F'),
            virtual_array_rx_id.reshape((-1, 1), order='F'),
            virtual_array_tx_id.reshape((-1, 1), order='F')
        )
    )

    # get antenna_noredundant, 134 * 4
    _, virtual_array_index_noredundant = np.unique(
        virtual_array[:, :2], axis=0, return_index=True
    )
    virtual_array_noredundant = virtual_array[virtual_array_index_noredundant, :]

    # # get antenna_redundant, 58 * 4
    # virtual_array_index_redundant = np.setxor1d(
    #     np.arange(virtual_array.shape[0]),
    #     virtual_array_index_noredundant
    # )
    # virtual_array_redundant = virtual_array[virtual_array_index_redundant, :]
    #
    # # find and associate overlaped rx_tx pairs
    # virtual_array_info_overlaped_associate = []
    # for i in range(virtual_array_index_redundant.shape[0]):
    #     mask = (virtual_array_noredundant == virtual_array_redundant[i])
    #     mask = np.logical_and(mask[:, 0], mask[:, 1])
    #     info_associate = virtual_array_noredundant[mask][0]
    #     info_overlaped = virtual_array_redundant[i]
    #     virtual_array_info_overlaped_associate.append(
    #         np.concatenate((info_associate, info_overlaped)).tolist()
    #     )
    # # 58 * 8: azimuth, elevation, rx_associated, tx_associated, azimuth, elevation, rx_overlaped, tx_overlaped
    # virtual_array_info_overlaped_associate = np.array(virtual_array_info_overlaped_associate)
    #
    # diff_tx = abs(virtual_array_info_overlaped_associate[:, 7] - virtual_array_info_overlaped_associate[:, 3])
    # virtual_array_info_overlaped_diff1tx = virtual_array_info_overlaped_associate[diff_tx == 1]  # 32 * 8
    #
    # sorted_index = np.argsort(virtual_array_info_overlaped_diff1tx[:, 0])
    # virtual_array_info_overlaped_diff1tx = virtual_array_info_overlaped_diff1tx[sorted_index, :]
    # virtual_array_info_overlaped_diff1tx = virtual_array_info_overlaped_diff1tx
    #
    # # find noredundant row1, 86 * 4
    # virtual_array_noredundant_row1 = virtual_array_noredundant[virtual_array_noredundant[:, 1] == 0]

    return {
        'tx_id_transfer_order': tx_id_transfer_order,
        'rx_id_receive_order': rx_id_receive_order,
        'virtual_array': virtual_array,  # 192 * 4
        'virtual_array_noredundant': virtual_array_noredundant,  # 134 * 4
        # 'virtual_array_redundant': virtual_array_redundant,  # 58 * 4
        # 'virtual_array_info_overlaped_diff1tx': virtual_array_info_overlaped_diff1tx,  # 32 * 8
        # 'virtual_array_noredundant_row1': virtual_array_noredundant_row1  # 86 * 4
    }


class FourierBlock(BaseModule):
    def __init__(self, range_size, doppler_size, rx_size, tx_size, azimuth_size, elevation_size,
                 learnable_fourier):
        super().__init__()

        self.range_size = range_size
        self.doppler_size = doppler_size
        self.rx_size = rx_size
        self.tx_size = tx_size
        self.azimuth_size = azimuth_size
        self.elevation_size = elevation_size
        self.learnable_fourier = learnable_fourier

        virtual_array_infos = calculate_TIRadar_antenna_array()
        for key, value in virtual_array_infos.items():
            value = torch.from_numpy(value)
            self.register_buffer(key, value)

        self.range_fft = FourierLayer(signal_size=range_size, requires_grad=learnable_fourier)
        self.doppler_fft = FourierLayer(signal_size=doppler_size, requires_grad=learnable_fourier)
        self.azimuth_fft = FourierLayer(signal_size=azimuth_size, requires_grad=learnable_fourier)
        self.elevation_fft = FourierLayer(signal_size=elevation_size, requires_grad=learnable_fourier)

        self.range_reweight = MultiScaleReweightLayer(scale_sizes=[3, 5, 7, 9], hidden_size=8)
        self.doppler_reweight = MultiScaleReweightLayer(scale_sizes=[3, 5, 7, 9], hidden_size=8)
        self.azimuth_reweight = MultiScaleReweightLayer(scale_sizes=[3, 5, 7, 9], hidden_size=8)
        self.elevation_reweight = MultiScaleReweightLayer(scale_sizes=[3, 5, 7, 9], hidden_size=8)

    def tdm_mimo_correction(self, data_real, data_imag):
        device = data_real.device
        doppler_size = self.doppler_size
        tx_size = self.tx_size

        doppler_index = torch.arange(doppler_size, device=device, dtype=torch.float32)  # (doppler_size,)

        delta_phi = 2 * math.pi * (doppler_index - doppler_size / 2.0) / (tx_size * doppler_size)  # (doppler_size,)

        tx_index = torch.arange(tx_size, device=device, dtype=torch.float32)  # (tx_size,)

        correct_factor = delta_phi.view(-1, 1) @ tx_index.view(1, -1)  # (doppler_size, tx_size)
        correct_matrix_real = torch.cos(correct_factor)  # (doppler_size, tx_size)
        correct_matrix_imag = -torch.sin(correct_factor)  # (doppler_size, tx_size)
        correct_matrix_real = correct_matrix_real.view(1, 1, doppler_size, 1, tx_size)
        correct_matrix_imag = correct_matrix_imag.view(1, 1, doppler_size, 1, tx_size)

        data_real_new = data_real * correct_matrix_real - data_imag * correct_matrix_imag
        data_imag_new = data_imag * correct_matrix_real + data_real * correct_matrix_imag

        return data_real_new, data_imag_new

    def space_mapping(self, data_real, data_imag):
        device = data_real.device

        batch_size = data_real.shape[0]
        range_size = self.range_size
        doppler_size = self.doppler_size
        azimuth_size = self.azimuth_size
        elevation_size = self.elevation_size

        data_real_new = torch.zeros((batch_size, range_size, doppler_size, azimuth_size, elevation_size), device=device,
                                    dtype=data_real.dtype)
        data_imag_new = torch.zeros((batch_size, range_size, doppler_size, azimuth_size, elevation_size), device=device,
                                    dtype=data_imag.dtype)

        sorted_idx_rx = torch.argsort(self.rx_id_receive_order)
        sorted_idx_tx = torch.argsort(self.tx_id_transfer_order)
        data_real = data_real[:, :, :, sorted_idx_rx, :][:, :, :, :, sorted_idx_tx]
        data_imag = data_imag[:, :, :, sorted_idx_rx, :][:, :, :, :, sorted_idx_tx]

        data_real_new[:, :, :, self.virtual_array[:, 0], self.virtual_array[:, 1]] = \
            data_real[:, :, :, self.virtual_array[:, 2], self.virtual_array[:, 3]]

        data_imag_new[:, :, :, self.virtual_array[:, 0], self.virtual_array[:, 1]] = \
            data_imag[:, :, :, self.virtual_array[:, 2], self.virtual_array[:, 3]]

        return data_real_new, data_imag_new

    def forward(self, data_real, data_imag):
        intermediate_data = []

        # (B, R, D, Rx, Tx)
        data_real, data_imag = self.range_fft(data_real, data_imag, dim=1)
        data_real, data_imag = self.range_reweight(data_real, data_imag, dim=1)
        map_r = torch.norm(torch.stack([data_real, data_imag], dim=-1), dim=-1)
        map_r = map_r.mean(dim=[2, 3, 4])
        intermediate_data.append(map_r)

        data_real, data_imag = self.doppler_fft(data_real, data_imag, dim=2)
        data_real, data_imag = self.doppler_reweight(data_real, data_imag, dim=2)
        map_rd = torch.norm(torch.stack([data_real, data_imag], dim=-1), dim=-1)
        map_rd = map_rd.mean(dim=[3, 4])
        intermediate_data.append(map_rd)

        data_real, data_imag = self.tdm_mimo_correction(data_real, data_imag)

        data_real, data_imag = self.space_mapping(data_real, data_imag)

        data_real, data_imag = self.azimuth_fft(data_real, data_imag, dim=3)
        data_real, data_imag = self.azimuth_reweight(data_real, data_imag, dim=3)
        map_rda = torch.norm(torch.stack([data_real, data_imag], dim=-1), dim=-1)
        map_rda = map_rda.mean(dim=[4])
        intermediate_data.append(map_rda)

        data_real, data_imag = self.elevation_fft(data_real, data_imag, dim=4)
        data_real, data_imag = self.elevation_reweight(data_real, data_imag, dim=4)
        map_rdae = torch.norm(torch.stack([data_real, data_imag], dim=-1), dim=-1)
        intermediate_data.append(map_rdae)

        return intermediate_data[-1], intermediate_data


class FourierLayer(BaseModule):
    def __init__(self, signal_size, fourier_size=None, requires_grad=True):
        super().__init__()
        self.signal_size = signal_size
        self.fourier_size = fourier_size if fourier_size is not None else signal_size

        n = torch.arange(self.signal_size, dtype=torch.float32)
        k = torch.arange(self.fourier_size, dtype=torch.float32)

        # cos(2*pi*k*n / N)
        weight_real = torch.cos(2 * np.pi * k[None, :] * n[:, None] / self.signal_size)
        # -sin(2*pi*k*n / N)
        weight_imag = -torch.sin(2 * np.pi * k[None, :] * n[:, None] / self.signal_size)

        self.kernel_real = nn.Parameter(weight_real, requires_grad=requires_grad)  # (signal_size, fourier_size)
        self.kernel_imag = nn.Parameter(weight_imag, requires_grad=requires_grad)  # (signal_size, fourier_size)

    def forward(self, data_real, data_imag, dim):
        # DFT: X[k] = Σ(n) (a[n] + i*b[n]) * (cos(2πkn/N) - i*sin(2πkn/N))
        # X_real = Σ(n) a[n]*cos(2πkn/N) + b[n]*sin(2πkn/N)
        # X_imag = Σ(n) b[n]*cos(2πkn/N) - a[n]*sin(2πkn/N)
        # (..., signal_size, ...) * (fourier_size, signal_size) -> (..., fourier_size)
        # kernel_real = cos(2πkn/N), kernel_imag = -sin(2πkn/N)

        data_real_perm = data_real.movedim(dim, -1)  # (..., signal_size)
        data_imag_perm = data_imag.movedim(dim, -1)  # (..., signal_size)

        output_real = torch.matmul(data_real_perm, self.kernel_real) - \
                      torch.matmul(data_imag_perm, self.kernel_imag)
        output_imag = torch.matmul(data_imag_perm, self.kernel_real) + \
                      torch.matmul(data_real_perm, self.kernel_imag)

        output_real = output_real.movedim(-1, dim)
        output_imag = output_imag.movedim(-1, dim)

        # norm by signal_size
        output_real = output_real / self.signal_size
        output_imag = output_imag / self.signal_size

        return output_real, output_imag


class MultiScaleReweightLayer(BaseModule):
    def __init__(self, scale_sizes, hidden_size):
        super().__init__()
        self.scale_sizes = scale_sizes
        self.hidden_size = hidden_size

        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels=1, out_channels=hidden_size, kernel_size=scale_size, padding=scale_size // 2),
                nn.BatchNorm1d(hidden_size),
                nn.LeakyReLU(inplace=True)
            )
            for scale_size in scale_sizes
        ])

        self.fc = nn.Sequential(
            nn.Conv1d(hidden_size * len(scale_sizes), 1, 1, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, data_real, data_imag, dim):
        x = torch.norm(torch.stack([data_real, data_imag], dim=-1), dim=-1)

        mean_dims = list(range(data_real.dim()))
        mean_dims.pop(dim)
        mean_dims.pop(0)
        x = x.mean(dim=mean_dims)  # B, N

        x = x.unsqueeze(1)  # B, 1, N

        scale_features = []
        for conv in self.conv_layers:
            scale_features.append(conv(x))

        combined_features = torch.cat(scale_features, dim=1)  # B, C, N

        weight = self.fc(combined_features)  # B, 1, N
        weight = weight.squeeze(1)  # B, N

        for dim in mean_dims:
            weight = weight.unsqueeze(dim)

        data_real = data_real * weight
        data_imag = data_imag * weight

        return data_real, data_imag


class RadarPerceptionTransformer(BaseModule):
    def __init__(self, bev_h, bev_w, embed_dims, num_layers, pc_range, num_points_in_pillar,
                 num_heads, num_levels, num_points_factor_sa, num_points_factor_ca,
                 range_size, azimuth_size, elevation_size, return_intermediate=False):
        super().__init__()

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.embed_dims = embed_dims

        self.bev_embedding = nn.Embedding(bev_h * bev_w, embed_dims)
        self.positional_encoding = LearnedPositionalEncoding(
            num_feats=embed_dims // 2, row_num_embed=bev_h, col_num_embed=bev_w)

        # RadarBEVFormerEncoder
        self.num_layers = num_layers
        self.pc_range = pc_range
        self.num_points_in_pillar = num_points_in_pillar
        self.return_intermediate = return_intermediate
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points_factor_sa = num_points_factor_sa
        self.num_points_factor_ca = num_points_factor_ca

        self.layers = ModuleList()
        for i in range(num_layers):
            layer = ModuleDict()
            layer['self_attn'] = MultiScaleDeformableAttention(
                embed_dims=embed_dims,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=int(num_points_factor_sa * num_points_in_pillar),
                dropout=0.1,
                batch_first=True)
            layer['norm1'] = nn.LayerNorm(embed_dims)
            layer['cross_attn'] = CustomCrossAttention(
                embed_dims=embed_dims,
                num_heads=num_heads,
                num_levels=num_levels,
                num_points=int(num_points_factor_ca * num_points_in_pillar),
                dropout=0.1,
                batch_first=True)
            layer['norm2'] = nn.LayerNorm(embed_dims)
            layer['ffn'] = FFN(
                embed_dims=embed_dims,
                feedforward_channels=embed_dims * 2,
                ffn_drop=0.1
            )
            layer['norm3'] = nn.LayerNorm(embed_dims)
            self.layers.append(layer)

        self.range_size = range_size
        self.azimuth_size = azimuth_size
        self.elevation_size = elevation_size

    def get_reference_points(self, bs, dim='3d', device='cuda', dtype=torch.float32):
        if dim == '3d':
            H, W, Z = self.bev_h, self.bev_w, self.pc_range[5] - self.pc_range[2]
            num_points_in_pillar = self.num_points_in_pillar
            zs = torch.linspace(0.5, Z - 0.5, num_points_in_pillar, dtype=dtype,
                                device=device).view(-1, 1, 1).expand(num_points_in_pillar, H, W) / Z
            xs = torch.linspace(0.5, W - 0.5, W, dtype=dtype,
                                device=device).view(1, 1, W).expand(num_points_in_pillar, H, W) / W
            ys = torch.linspace(0.5, H - 0.5, H, dtype=dtype,
                                device=device).view(1, H, 1).expand(num_points_in_pillar, H, W) / H
            ref_3d = torch.stack((xs, ys, zs), -1)
            ref_3d = ref_3d.flatten(start_dim=1, end_dim=2)
            ref_3d = ref_3d[None].repeat(bs, 1, 1, 1)
            ref_3d = ref_3d.permute(0, 2, 1, 3)  # (B, H*W, num_points_in_pillar, 3)
            return ref_3d
        elif dim == '2d':
            H, W = self.bev_h, self.bev_w
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, H, dtype=dtype, device=device),
                torch.linspace(0.5, W - 0.5, W, dtype=dtype, device=device)
            )
            ref_y = ref_y.reshape(-1)[None] / H
            ref_x = ref_x.reshape(-1)[None] / W
            ref_2d = torch.stack((ref_x, ref_y), -1)
            ref_2d = ref_2d.repeat(bs, 1, 1).unsqueeze(2)  # (B, H*W, 1, 2)
            return ref_2d
        else:
            raise ValueError

    def point_sampling(self, reference_points, lidar_range, lidar2radar, radar_meta):
        batch_size, hw, num_points_in_pillar, _ = reference_points.shape

        reference_points = reference_points.clone()

        reference_points[..., 0:1] = reference_points[..., 0:1] * (lidar_range[3] - lidar_range[0]) + lidar_range[0]
        reference_points[..., 1:2] = reference_points[..., 1:2] * (lidar_range[4] - lidar_range[1]) + lidar_range[1]
        reference_points[..., 2:3] = reference_points[..., 2:3] * (lidar_range[5] - lidar_range[2]) + lidar_range[2]

        reference_points = torch.cat((reference_points, torch.ones_like(reference_points[..., :1])), -1)
        reference_points_radar = torch.matmul(
            reference_points.view(batch_size, -1, 4),
            lidar2radar.transpose(1, 2))
        reference_points_radar = reference_points_radar.view(batch_size, hw, num_points_in_pillar, 4)
        reference_points_radar = reference_points_radar[..., :3]

        # (..., 3): R, A, E
        reference_points_normalized = self.radar_points_normalize(reference_points_radar, radar_meta)

        bev_mask = (reference_points_normalized[..., 0] > 0.0) & \
                   (reference_points_normalized[..., 0] < 1.0) & \
                   (reference_points_normalized[..., 1] > 0.0) & \
                   (reference_points_normalized[..., 1] < 1.0) & \
                   (reference_points_normalized[..., 2] > 0.0) & \
                   (reference_points_normalized[..., 2] < 1.0)

        return reference_points_normalized, bev_mask

    @staticmethod
    def radar_points_normalize(radar_points, radar_meta):
        device = radar_points.device
        dtype = radar_points.dtype

        if isinstance(radar_meta, List):
            assert len(radar_meta) == radar_points.shape[0]
            range_max = torch.tensor([meta['range_max_m'] for meta in radar_meta], device=device, dtype=dtype)
            range_max = range_max.view(-1, *(1,) * (radar_points.dim() - 2))
            doa_unitDis = torch.tensor([meta['doa_unitDis'] for meta in radar_meta], device=device, dtype=dtype)
            doa_unitDis = doa_unitDis.view(-1, *(1,) * (radar_points.dim() - 2))
        else:
            range_max = torch.tensor(radar_meta['range_max_m'], device=device, dtype=dtype)
            doa_unitDis = torch.tensor(radar_meta['doa_unitDis'], device=device, dtype=dtype)

        range_normalized = torch.norm(radar_points, dim=-1) / range_max

        distance_xy = torch.norm(radar_points[..., :2], dim=-1)
        azimuth_normalized = radar_points[..., 0] / distance_xy * doa_unitDis + 0.5
        elevation_normalized = radar_points[..., 2] / distance_xy * doa_unitDis + 0.5

        radar_points_normalized = torch.stack(
            [range_normalized, azimuth_normalized, elevation_normalized], dim=-1)

        return radar_points_normalized

    @staticmethod
    def cartesian2spherical(cartesian_coords):
        x, y, z = cartesian_coords.unbind(-1)

        range_ = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
        azimuth = -torch.atan2(y, x) / np.pi * 180 + 90
        elevation = torch.atan2(z, torch.sqrt(x ** 2 + y ** 2)) / np.pi * 180

        spherical_coords = torch.stack([range_, azimuth, elevation], dim=-1)
        return spherical_coords

    def forward(self, feats, lidar2radar, radar_meta):
        bs = feats.shape[0]
        device = feats.device
        dtype = feats.dtype

        bev_query = self.bev_embedding.weight

        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w), device=device, dtype=dtype)
        bev_pos = self.positional_encoding(bev_mask)

        bev_query = bev_query.unsqueeze(0).repeat(bs, 1, 1)  # (B, H*W, C)
        bev_pos = bev_pos.flatten(2).permute(0, 2, 1)  # (B, H*W, C)

        ref_bev_3d = self.get_reference_points(bs=bs, dim='3d', device=device, dtype=dtype)

        ref_bev_2d = self.get_reference_points(bs=bs, dim='2d', device=device, dtype=dtype)

        ref_bev_radar, ref_bev_mask = self.point_sampling(ref_bev_3d, self.pc_range, lidar2radar, radar_meta)

        intermediate = []
        for layer in self.layers:
            bev_query = layer['self_attn'](
                query=bev_query,
                value=bev_query,
                query_pos=bev_pos,
                reference_points=ref_bev_2d,
                spatial_shapes=torch.tensor([[self.bev_h, self.bev_w]], device=device),
                level_start_index=torch.tensor([0], device=device)
            )

            bev_query = layer['norm1'](bev_query)

            bev_query = layer['cross_attn'](
                query=bev_query,
                key=feats,
                value=feats,
                query_pos=bev_pos,
                reference_points=ref_bev_radar,
                reference_points_mask=ref_bev_mask,
                spatial_shapes=torch.tensor([[self.elevation_size, self.azimuth_size, self.range_size]], device=device),
                level_start_index=torch.tensor([0], device=device)
            )

            bev_query = layer['norm2'](bev_query)

            bev_query = layer['ffn'](bev_query, identity=None)

            bev_query = layer['norm3'](bev_query)

            if self.return_intermediate:
                intermediate.append(bev_query)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return bev_query


class CustomCrossAttention(BaseModule):
    def __init__(self, embed_dims, num_heads, num_levels, num_points, dropout=0.1, batch_first=True):
        super().__init__()

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        self.deformable_attention = MultiScaleDeformableAttention3D(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            batch_first=batch_first)

    def forward(self,
                query,
                key,
                value,
                identity=None,
                query_pos=None,
                reference_points=None,
                reference_points_mask=None,
                spatial_shapes=None,
                level_start_index=None):
        if identity is None:
            identity = query

        if query_pos is not None:
            query = query + query_pos

        bs, num_query, _ = query.shape

        indexes = []
        max_len = 0
        for mask in reference_points_mask:
            index = mask.sum(-1).nonzero().squeeze(-1)
            indexes.append(index)
            max_len = max(max_len, len(index))

        query_new = query.new_zeros([bs, max_len, query.shape[-1]])
        reference_points_new = reference_points.new_zeros([bs, max_len, *reference_points.shape[2:]])
        for i in range(bs):
            index = indexes[i]
            query_new[i, :len(index)] = query[i, index]
            reference_points_new[i, :len(index)] = reference_points[i, index]

        _, _, elevation_size, azimuth_size, range_size = key.shape
        key = key.view(bs, -1, elevation_size * azimuth_size * range_size)
        value = value.view(bs, -1, elevation_size * azimuth_size * range_size)

        key = key.permute(0, 2, 1)
        value = value.permute(0, 2, 1)

        # MultiScaleDeformableAttention in 3D space
        output_sampled = self.deformable_attention(
            query=query_new,
            key=key,
            value=value,
            reference_points=reference_points_new,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index)

        output = torch.zeros_like(query)
        for i in range(bs):
            index = indexes[i]
            output[i, index] = output_sampled[i, :len(index)]
        count = reference_points_mask.sum(-1)
        count = torch.clamp(count, min=1.0)
        output = output / count.unsqueeze(-1)
        output = self.output_proj(output)

        return self.dropout(output) + identity


class MultiScaleDeformableAttention3D(BaseModule):
    '''
    disable output_proj, identity, dropout
    '''

    def __init__(self,
                 embed_dims: int,
                 num_heads: int,
                 num_levels: int,
                 num_points: int,
                 im2col_step: int = 64,
                 dropout: float = 0.1,
                 batch_first: bool = False,
                 norm_cfg: Optional[dict] = None,
                 init_cfg: Optional[mmengine.ConfigDict] = None,
                 value_proj_ratio: float = 1.0):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        # self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 3)  # sample in 3D space
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        value_proj_size = int(embed_dims * value_proj_ratio)
        self.value_proj = nn.Linear(embed_dims, value_proj_size)
        # self.output_proj = nn.Linear(value_proj_size, embed_dims)
        self.init_weights()

    def init_weights(self) -> None:
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        device = next(self.parameters()).device

        thetas = torch.arange(
            self.num_heads, dtype=torch.float32,
            device=device) * (2.0 * math.pi / self.num_heads)

        # init in 3D space
        phis = torch.arange(
            self.num_heads, dtype=torch.float32,
            device=device) * (math.pi / self.num_heads)

        grid_init = torch.stack([
            thetas.cos() * phis.sin(),
            thetas.sin() * phis.sin(),
            phis.cos()
        ], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 3).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        # xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    @no_type_check
    @deprecated_api_warning({'residual': 'identity'},
                            cls_name='MultiScaleDeformableAttention')
    def forward(self,
                query: torch.Tensor,
                key: Optional[torch.Tensor] = None,
                value: Optional[torch.Tensor] = None,
                identity: Optional[torch.Tensor] = None,
                query_pos: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None,
                reference_points: Optional[torch.Tensor] = None,
                spatial_shapes: Optional[torch.Tensor] = None,
                level_start_index: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        if value is None:
            value = query

        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1] * spatial_shapes[:, 2]).sum() == num_value

        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(bs, num_value, self.num_heads, -1)
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 3)
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)

        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_levels,
                                                   self.num_points)
        if reference_points.shape[-1] == 3:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 2], spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)

            _, _, num_points_in_pillar, _ = reference_points.shape
            _, _, num_heads, num_levels, num_points, _ = sampling_offsets.shape
            sampling_locations = reference_points[:, :, None, None, None, :, :] \
                                 + sampling_offsets.view(bs, num_query, num_heads, num_levels,
                                                         num_points // num_points_in_pillar, num_points_in_pillar, 3) \
                                 / offset_normalizer[None, None, None, :, None, None, :]
            sampling_locations = sampling_locations.view(bs, num_query, num_heads, num_levels, num_points, 3)
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')

        output = multi_scale_deformable_attn_3d_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights)

        # output = self.output_proj(output)

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        # return self.dropout(output) + identity
        return output


def multi_scale_deformable_attn_3d_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, num_heads, num_levels, num_points, _ = \
        sampling_locations.shape
    value_list = value.split([D_ * H_ * W_ for D_, H_, W_ in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level, (D_, H_, W_) in enumerate(value_spatial_shapes):
        # bs*num_heads, embed_dims, D_, H_, W_
        value_l_ = value_list[level].flatten(2).transpose(1, 2).reshape(
            bs * num_heads, embed_dims, D_, H_, W_)

        # bs*num_heads, num_queries, num_points, 3
        sampling_grid_l_ = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)

        # bs*num_heads, embed_dims, num_queries, num_points
        sampling_value_l_ = F.grid_sample(
            value_l_,
            sampling_grid_l_.unsqueeze(-2),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False).squeeze(-1)

        sampling_value_list.append(sampling_value_l_)

    # bs, num_queries, num_heads, num_levels * num_points
    attention_weights = attention_weights.transpose(1, 2).reshape(
        bs * num_heads, 1, num_queries, num_levels * num_points)

    # bs, num_heads * embed_dims, num_queries
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) *
              attention_weights).sum(-1).view(bs, num_heads * embed_dims, num_queries)

    return output.transpose(1, 2).contiguous()


def main():
    dataset_train = Det3dDataset(
        root=root_dataset,
        split='train',
        input_modality=input_modality,
        class_names=class_names,
        class_name_mapping=class_name_mapping)

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=dataset_train.collate_batch)

    dataset_val = Det3dDataset(
        root=root_dataset,
        split='val',
        input_modality=input_modality,
        class_names=class_names,
        class_name_mapping=class_name_mapping)

    dataloader_val = DataLoader(
        dataset_val,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=dataset_val.collate_batch)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Model()
    model = model.to(device)

    lr = 0.0018
    optim_wrapper = OptimWrapper(
        optimizer=torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.95, 0.99), weight_decay=0.01),
        clip_grad=dict(max_norm=10, norm_type=2))

    epoch_total = 100
    param_schedulers = [
        CosineAnnealingLR(
            optim_wrapper,
            T_max=40 * len(dataloader_train),
            eta_min=lr * 10,
            begin=0 * len(dataloader_train),
            end=40 * len(dataloader_train),
            by_epoch=False),
        CosineAnnealingLR(
            optim_wrapper,
            T_max=60 * len(dataloader_train),
            eta_min=lr * 1e-4,
            begin=40 * len(dataloader_train),
            end=100 * len(dataloader_train),
            by_epoch=False),
        CosineAnnealingMomentum(
            optim_wrapper,
            T_max=40 * len(dataloader_train),
            eta_min=0.85 / 0.95,
            begin=0 * len(dataloader_train),
            end=40 * len(dataloader_train),
            by_epoch=False),
        CosineAnnealingMomentum(
            optim_wrapper,
            T_max=60 * len(dataloader_train),
            eta_min=1,
            begin=40 * len(dataloader_train),
            end=100 * len(dataloader_train),
            by_epoch=False)
    ]

    # create work_dir
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    work_dir = os.path.join(root_output, timestamp)
    os.makedirs(work_dir, exist_ok=False)
    shutil.copy(__file__, work_dir)
    logger = Logger(work_dir)

    # create evaluator
    evaluator = Det3dEvaluator(class_names=class_names, eval_cfg_list=eval_cfg_list)

    for epoch in range(epoch_total):
        # training
        model.train()
        for step, batch_data in enumerate(dataloader_train):
            batch_data = recursive_to(batch_data, device)
            parsed_losses, log_vars = model.loss(batch_data)

            cur_lr = optim_wrapper.param_groups[0]['lr']
            logger.log_scalar('lr', cur_lr, step + 1 + epoch * len(dataloader_train))
            msg = f'Train: epoch={epoch + 1}, step={step + 1}, lr={cur_lr}'
            for key, value in log_vars.items():
                logger.log_scalar(f'train/{key}', value.item(), step + 1 + epoch * len(dataloader_train))
                msg += f', {key}={value.item()}'
            logger.log_string(msg)

            optim_wrapper.update_params(parsed_losses)

            for scheduler in param_schedulers:
                if not scheduler.by_epoch:
                    scheduler.step()

        for scheduler in param_schedulers:
            if scheduler.by_epoch:
                scheduler.step()

        if (epoch + 1) % period == 0:
            # evaluation
            model.eval()
            with torch.no_grad():
                msg = f'Eval: epoch={epoch + 1}'
                for step, batch_data in enumerate(dataloader_val):
                    batch_data = recursive_to(batch_data, device)
                    pred_boxes, pred_labels, pred_scores = model.predict(batch_data)

                    evaluator.process(
                        sample_idxs=batch_data['idx'],
                        gt_boxes=batch_data['gt_boxes'],
                        gt_labels=batch_data['gt_labels'],
                        pred_boxes=pred_boxes,
                        pred_labels=pred_labels,
                        pred_scores=pred_scores
                    )

                metrics_list = evaluator.evaluate()
                for metrics in metrics_list:
                    for key, value in metrics.items():
                        logger.log_scalar(f'eval/{key}', value.item(), epoch + 1)
                        msg += f', {key}={value.item()}'
                logger.log_string(msg)

            # save model
            torch.save(model.state_dict(), os.path.join(work_dir, f'epoch_{epoch + 1}.pth'))


if __name__ == '__main__':
    main()
