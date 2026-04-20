import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
import shutil
import torch
from torch.utils.data import DataLoader

from mmengine import ConfigDict
from mmengine.model import BaseModel, BaseModule
from mmengine.optim import OptimWrapper, CosineAnnealingLR, CosineAnnealingMomentum
from mmengine.structures import InstanceData
from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor
from mmdet3d.models.voxel_encoders import HardSimpleVFE
from mmdet3d.models.middle_encoders import SparseEncoder
from mmdet3d.models.layers import make_sparse_convmodule
from mmdet3d.models.backbones import SECOND
from mmdet3d.models.necks import SECONDFPN
from mmdet3d.models.dense_heads import Anchor3DHead
from mmdet3d.structures import DepthInstance3DBoxes

from crip.dataset import Det3dDataset
from crip.utils import recursive_to, Logger
from crip.eval import Det3dEvaluator

# Configuration
root_output = './work_dirs/second_radar_pcd_3class'
root_dataset = '/mnt/HotDisk/personal_data/aify/data_CRLP/Det3d'
input_modality = 'radar_pcd'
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


class Model(BaseModel):
    def __init__(self):
        super().__init__()

        self.data_preprocessor = Det3DDataPreprocessor(
            voxel=True,
            voxel_layer=dict(
                max_num_points=5,
                point_cloud_range=[-51.2, 0, -5.0, 51.2, 51.2, 1.4],
                voxel_size=[0.1, 0.1, 0.2],
                max_voxels=(40000, 40000)))

        self.voxel_encoder = HardSimpleVFE(num_features=5)

        self.middle_encoder = CustomSparseEncoder(
            in_channels=5,
            sparse_shape=[32, 512, 1024],
            order=('conv', 'norm', 'act'),
            encoder_paddings=((1,), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
            output_channels=128)

        self.backbone = SECOND(
            in_channels=256,
            layer_nums=[5, 5],
            layer_strides=[1, 2],
            out_channels=[128, 256])

        self.neck = SECONDFPN(
            in_channels=[128, 256],
            upsample_strides=[1, 2],
            out_channels=[256, 256])

        self.bbox_head = Anchor3DHead(
            num_classes=len(class_names),
            in_channels=512,
            feat_channels=512,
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
        voxel_dict = self.data_preprocessor({
            'inputs': {'points': batch_data['points']}
        })['inputs']['voxels']

        voxel_features = self.voxel_encoder(voxel_dict['voxels'], voxel_dict['num_points'], voxel_dict['coors'])

        batch_size = voxel_dict['coors'][-1, 0].item() + 1
        feats = self.middle_encoder(voxel_features, voxel_dict['coors'], batch_size)

        feats = self.backbone(feats)

        feats = self.neck(feats)

        cls_score, bbox_pred, dir_cls_pred = self.bbox_head(feats)

        return cls_score, bbox_pred, dir_cls_pred

    def loss(self, batch_data):
        cls_score, bbox_pred, dir_cls_pred = self.forward(batch_data)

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
        parsed_losses, log_vars = self.parse_losses(losses)

        return parsed_losses, log_vars

    def predict(self, batch_data):
        cls_score, bbox_pred, dir_cls_pred = self.forward(batch_data)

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


class CustomSparseEncoder(SparseEncoder):
    '''
        change conv_out.padding from 0 to (1, 0, 0)
    '''

    def __init__(
            self,
            in_channels: int,
            sparse_shape: List[int],
            order: Optional[Tuple[str]] = ('conv', 'norm', 'act'),
            norm_cfg: Optional[dict] = dict(
                type='BN1d', eps=1e-3, momentum=0.01),
            base_channels: Optional[int] = 16,
            output_channels: Optional[int] = 128,
            encoder_channels: Optional[Tuple[Tuple[int]]] = ((16,), (32, 32,
                                                                     32),
                                                             (64, 64,
                                                              64), (64, 64, 64)),
            encoder_paddings: Optional[Tuple[Tuple[int]]] = ((1,), (1, 1, 1),
                                                             (1, 1, 1),
                                                             ((0, 1, 1), 1, 1)),
            block_type: Optional[str] = 'conv_module',
            return_middle_feats: Optional[bool] = False):
        super(SparseEncoder, self).__init__()
        assert block_type in ['conv_module', 'basicblock']
        self.sparse_shape = sparse_shape
        self.in_channels = in_channels
        self.order = order
        self.base_channels = base_channels
        self.output_channels = output_channels
        self.encoder_channels = encoder_channels
        self.encoder_paddings = encoder_paddings
        self.stage_num = len(self.encoder_channels)
        self.return_middle_feats = return_middle_feats
        # Spconv init all weight on its own

        assert isinstance(order, tuple) and len(order) == 3
        assert set(order) == {'conv', 'norm', 'act'}

        if self.order[0] != 'conv':  # pre activate
            self.conv_input = make_sparse_convmodule(
                in_channels,
                self.base_channels,
                3,
                norm_cfg=norm_cfg,
                padding=1,
                indice_key='subm1',
                conv_type='SubMConv3d',
                order=('conv',))
        else:  # post activate
            self.conv_input = make_sparse_convmodule(
                in_channels,
                self.base_channels,
                3,
                norm_cfg=norm_cfg,
                padding=1,
                indice_key='subm1',
                conv_type='SubMConv3d')

        encoder_out_channels = self.make_encoder_layers(
            make_sparse_convmodule,
            norm_cfg,
            self.base_channels,
            block_type=block_type)

        self.conv_out = make_sparse_convmodule(
            encoder_out_channels,
            self.output_channels,
            kernel_size=(3, 1, 1),
            stride=(2, 1, 1),
            norm_cfg=norm_cfg,
            padding=(1, 0, 0),
            indice_key='spconv_down2',
            conv_type='SparseConv3d')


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
