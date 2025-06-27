_base_ = [
    '../../../configs/_base_/default_runtime.py'
]
custom_imports = dict(imports=['projects.RCDev.rcdev'], allow_failed_imports=False)

dataset_type = 'VodDepthDataset'
data_root = '/mnt/HotDisk/personal_data/aify/data_mmdetection3d/vod/radar_5frames/'
dataset_prefix = 'vod_depth'
data_prefix = dict(img='training/image_2', depth='training/depth', gt_depth='training/gt_depth')
backend_args = None

train_pipeline = [
    dict(type='mmcv.LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadDepthFromFile', backend_args=backend_args),
    dict(type='LoadAnnotationWithDepth', backend_args=backend_args),
    dict(type='PadImageWithDepth', size_divisor=32, pad_val=0),
    dict(type='mmdet.PhotoMetricDistortion'),
    dict(type='RandomFlipImageWithDepth', prob=0.5, direction='horizontal'),
    dict(type='AddCoordinates', normlize=True),
    dict(type='PackInputsWithDepth', keys=['img', 'depth', 'pos', 'cam2img', 'gt_depth']),
]

eval_pipeline = [
    dict(type='mmcv.LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadDepthFromFile', backend_args=backend_args),
    dict(type='LoadAnnotationWithDepth', backend_args=backend_args),
    dict(type='PadImageWithDepth', size_divisor=32, pad_val=0),
    dict(type='AddCoordinates', normlize=True),
    dict(type='PackInputsWithDepth', keys=['img', 'depth', 'pos', 'cam2img', 'gt_depth']),
]

test_pipeline = eval_pipeline

train_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=f'{dataset_prefix}_infos_train.pkl',
        data_prefix=data_prefix,
        pipeline=train_pipeline,
        test_mode=False,
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=f'{dataset_prefix}_infos_val.pkl',
        data_prefix=data_prefix,
        pipeline=eval_pipeline,
        test_mode=True,
        backend_args=backend_args))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='DepthMetric',
    save_dir='./work_dirs/penet_8xb4-cyclic-100e_vod-depth/pred_depth',
    backend_args=backend_args)
test_evaluator = val_evaluator

visualizer = dict(type='Det3DLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')

model = dict(
    type='PENet',
    data_preprocessor=dict(type='DepDataPreprocessor'),
    backbone=dict(type='ENet',
                  convolutional_layer_encoding='xyz',
                  init_cfg=dict(type='PENetWeightInit')),
    head=dict(type='PENetHead',
              network_model='pe',  # e, pe
              dilation_rate=2,
              is_eval=False,  # PENet_Cx or PENet_Cx_train
              penet_accelerated=False,
              loss_st1=dict(type='MaskedMSELoss', loss_weight=0.2),
              loss_st2=dict(type='MaskedMSELoss', loss_weight=0.2),
              loss_depth=dict(type='MaskedMSELoss', loss_weight=1.0),
              init_cfg=dict(type='PENetWeightInit'))
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-3, betas=(0.9, 0.99), weight_decay=1e-6),
    clip_grad=None)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=100,
        eta_min=1e-5,
        begin=0,
        end=100,
        by_epoch=True,
        convert_to_iter_based=True)
]

train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=100)
val_cfg = dict()
test_cfg = dict()

auto_scale_lr = dict(enable=False, base_batch_size=48)
