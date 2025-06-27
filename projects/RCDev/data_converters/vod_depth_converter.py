import os
from pathlib import Path

import numpy as np
from PIL import Image
import mmengine
import mmcv

DEBUG = False


def _read_imageset_file(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    return [int(line) for line in lines]


def _read_calib_file(calib_path):
    with open(calib_path, 'r') as f:
        lines = f.readlines()

    P0 = np.array([float(info) for info in lines[0].split(' ')[1:13]]).reshape([3, 4])
    P1 = np.array([float(info) for info in lines[1].split(' ')[1:13]]).reshape([3, 4])
    P2 = np.array([float(info) for info in lines[2].split(' ')[1:13]]).reshape([3, 4])
    P3 = np.array([float(info) for info in lines[3].split(' ')[1:13]]).reshape([3, 4])
    P0 = np.concatenate([P0, np.array([[0., 0., 0., 1.]])], axis=0)
    P1 = np.concatenate([P1, np.array([[0., 0., 0., 1.]])], axis=0)
    P2 = np.concatenate([P2, np.array([[0., 0., 0., 1.]])], axis=0)
    P3 = np.concatenate([P3, np.array([[0., 0., 0., 1.]])], axis=0)

    R0_rect = np.array([float(info) for info in lines[4].split(' ')[1:10]]).reshape([3, 3])
    R0_rect = np.concatenate([R0_rect, np.array([[0.], [0.], [0.]])], axis=1)  # (3, 4)
    R0_rect = np.concatenate([R0_rect, np.array([[0., 0., 0., 1.]])], axis=0)  # (4, 4)

    Tr_velo_to_cam = np.array([float(info) for info in lines[5].split(' ')[1:13]]).reshape([3, 4])
    Tr_velo_to_cam = np.concatenate([Tr_velo_to_cam, np.array([[0., 0., 0., 1.]])], axis=0)  # (4, 4)

    try:
        Tr_imu_to_velo = np.array([float(info) for info in lines[6].split(' ')[1:13]]).reshape([3, 4])
        Tr_imu_to_velo = np.concatenate([Tr_imu_to_velo, np.array([[0., 0., 0., 1.]])], axis=0)  # (4, 4)
    except:
        Tr_imu_to_velo = np.eye(4, dtype=Tr_velo_to_cam.dtype)

    return P0, P1, P2, P3, R0_rect, Tr_velo_to_cam, Tr_imu_to_velo


def _read_velodyne_file(velodyne_path, num_features):
    points = np.fromfile(velodyne_path, dtype=np.float32).reshape([-1, num_features])
    return points


def _read_image_shape(image_path):
    with Image.open(image_path) as img:
        width, height = img.size
    return width, height


def create_depth(data_path):
    print(f'Generate depth. this may take several minutes.')

    assert Path(data_path).name != 'lidar', "Depth generation is not supported for 'lidar' dataset."

    depth_path_train = Path(data_path) / 'training' / 'depth'
    depth_path_test = Path(data_path) / 'testing' / 'depth'

    if not depth_path_train.exists():
        depth_path_train.mkdir(parents=True, exist_ok=True)

    if not depth_path_test.exists():
        depth_path_test.symlink_to(os.path.relpath(depth_path_train, depth_path_test.parent))

    calib_path_train = Path(data_path) / 'training' / 'calib'
    image_path_train = Path(data_path) / 'training' / 'image_2'
    velodyne_path_train = Path(data_path) / 'training' / 'velodyne'

    idxs = [int(item.split('.')[0]) for item in os.listdir(velodyne_path_train)]
    idxs.sort()

    for idx in mmengine.track_iter_progress(idxs):
        depth_file = depth_path_train / f'{idx:05d}.png'
        if depth_file.exists():
            continue

        calib_file = calib_path_train / f'{idx:05d}.txt'
        _, _, P2, _, _, Tr_velo_to_cam, _ = _read_calib_file(calib_file)
        lidar2img = P2 @ Tr_velo_to_cam

        image_file = image_path_train / f'{idx:05d}.jpg'
        image_shape = _read_image_shape(image_file)

        velodyne_file = velodyne_path_train / f'{idx:05d}.bin'
        points = _read_velodyne_file(velodyne_file, num_features=7)

        depth = point2depth(points, lidar2img, image_shape)

        mmcv.imwrite(depth, depth_file)

        if DEBUG:
            image = mmcv.imread(image_file)
            depth_ = mmcv.imread(depth_file, flag='unchanged')

            mmcv.imshow(image, 'Image')
            mmcv.imshow(depth_, 'Depth')


def create_gt_depth(data_path):
    print(f'Generate depth gt. this may take several minutes.')

    depth_path_train = Path(data_path) / 'training' / 'gt_depth'
    depth_path_test = Path(data_path) / 'testing' / 'gt_depth'

    if not depth_path_train.exists():
        depth_path_train.mkdir(parents=True, exist_ok=True)

    if not depth_path_test.exists():
        depth_path_test.symlink_to(os.path.relpath(depth_path_train, depth_path_test.parent))

    calib_path_train = Path(data_path).parent / 'lidar' / 'training' / 'calib'
    image_path_train = Path(data_path).parent / 'lidar' / 'training' / 'image_2'
    velodyne_path_train = Path(data_path).parent / 'lidar' / 'training' / 'velodyne'

    idxs = [int(item.split('.')[0]) for item in os.listdir(velodyne_path_train)]
    idxs.sort()

    for idx in mmengine.track_iter_progress(idxs):
        depth_file = depth_path_train / f'{idx:05d}.png'
        if depth_file.exists():
            continue

        calib_file = calib_path_train / f'{idx:05d}.txt'
        _, _, P2, _, _, Tr_velo_to_cam, _ = _read_calib_file(calib_file)
        lidar2img = P2 @ Tr_velo_to_cam

        image_file = image_path_train / f'{idx:05d}.jpg'
        image_shape = _read_image_shape(image_file)  # (width height)

        velodyne_file = velodyne_path_train / f'{idx:05d}.bin'
        points = _read_velodyne_file(velodyne_file, num_features=4)

        depth = point2depth(points, lidar2img, image_shape)

        mmcv.imwrite(depth, depth_file)

        if DEBUG:
            image = mmcv.imread(image_file)
            depth_ = mmcv.imread(depth_file, flag='unchanged')

            mmcv.imshow(image, 'Image')
            mmcv.imshow(depth_, 'Depth')


def point2depth(points, lidar2img, image_shape, depth_max=None):
    xyz = points[:, :3]  # (N, 3)
    xyz1 = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=xyz.dtype)], axis=1)  # (N, 4)
    uvd = xyz1 @ lidar2img.T  # (N, 4)
    uvd = uvd[:, :3]  # (N, 3)
    uvd[:, :2] /= uvd[:, 2:3]  # (N, 3), (u, v, depth)

    uv_int = np.round(uvd[:, :2]).astype(np.int32)  # (N, 2), (u_int, v_int)
    d = np.round(uvd[:, 2] * 1000)  # (N,), depth in millimeters

    width, height = image_shape
    if depth_max is None:
        depth_max = np.iinfo(np.uint16).max
    mask = (uv_int[:, 0] >= 0) & (uv_int[:, 0] < width) & \
           (uv_int[:, 1] >= 0) & (uv_int[:, 1] < height) & \
           (d >= 0) & (d < depth_max)  # (N,)
    uv_int = uv_int[mask]  # (M, 2)
    d = d[mask]  # (M,)

    depth = np.zeros((height, width), dtype=np.uint16)  # (H, W)
    depth[uv_int[:, 1], uv_int[:, 0]] = d.astype(np.uint16)

    return depth


def get_vod_depth_info(data_path, training, ids):
    infos = []
    for id in mmengine.track_iter_progress(ids):
        info = dict()

        info['sample_idx'] = id
        info['img_path'] = f'{id:05d}.jpg'
        info['depth_path'] = f'{id:05d}.png'
        info['gt_depth_path'] = f'{id:05d}.png'

        calib_path = Path(data_path) / ('training' if training else 'testing') / 'calib' / f'{id:05d}.txt'
        _, _, P2, _, _, _, _ = _read_calib_file(calib_path)
        info['cam2img'] = P2.tolist()

        infos.append(info)

    metainfo = dict()
    metainfo['dataset'] = 'vod_depth'
    metainfo['info_version'] = '2.0'

    vod_depth_info = dict(metainfo=metainfo, data_list=infos)

    return vod_depth_info


def create_vod_depth_info_file(data_path, pkl_prefix='vod_depth'):
    imageset_folder = Path(data_path) / 'ImageSets'
    train_ids = _read_imageset_file(str(imageset_folder / 'train.txt'))
    val_ids = _read_imageset_file(str(imageset_folder / 'val.txt'))
    test_ids = _read_imageset_file(str(imageset_folder / 'test.txt'))

    print('Generate info. this may take several minutes.')

    vod_depth_infos_train = get_vod_depth_info(data_path, training=True, ids=train_ids)
    filename_train = Path(data_path) / f'{pkl_prefix}_infos_train.pkl'
    print(f'Vod_depth info train file is saved to {filename_train}')
    mmengine.dump(vod_depth_infos_train, filename_train)

    vod_depth_infos_val = get_vod_depth_info(data_path, training=True, ids=val_ids)
    filename_val = Path(data_path) / f'{pkl_prefix}_infos_val.pkl'
    print(f'Vod_depth info val file is saved to {filename_val}')
    mmengine.dump(vod_depth_infos_val, filename_val)

    filename_trainval = Path(data_path) / f'{pkl_prefix}_infos_trainval.pkl'
    print(f'Vod_depth info trainval file is saved to {filename_trainval}')
    # merge train and val infos
    vod_depth_infos_trainval = {
        'metainfo': vod_depth_infos_train['metainfo'],
        'data_list': vod_depth_infos_train['data_list'] + vod_depth_infos_val['data_list']
    }
    mmengine.dump(vod_depth_infos_trainval, filename_trainval)

    vod_depth_infos_test = get_vod_depth_info(data_path, training=False, ids=test_ids)
    filename_test = Path(data_path) / f'{pkl_prefix}_infos_test.pkl'
    print(f'Vod_depth info test file is saved to {filename_test}')
    mmengine.dump(vod_depth_infos_test, filename_test)


def summary_dataset(root_path, info_prefix):
    info_train_path = f'{root_path}/{info_prefix}_infos_train.pkl'
    info_train = mmengine.load(info_train_path)

    gt_depth_u_max = []
    gt_depth_v_max = []
    gt_depth_u_min = []
    gt_depth_v_min = []
    for data in mmengine.track_iter_progress(info_train['data_list']):
        gt_depth_path = f"{root_path}/training/gt_depth/{data['gt_depth_path']}"
        gt_depth = mmcv.imread(gt_depth_path, flag='unchanged')  # (H, W)

        v, u = np.where(gt_depth > 0)

        gt_depth_u_max.append(u.max())
        gt_depth_v_max.append(v.max())
        gt_depth_u_min.append(u.min())
        gt_depth_v_min.append(v.min())

    gt_depth_u_max = np.array(gt_depth_u_max)
    gt_depth_v_max = np.array(gt_depth_v_max)
    gt_depth_u_min = np.array(gt_depth_u_min)
    gt_depth_v_min = np.array(gt_depth_v_min)

    print('Dataset Summary:')

    print('For gt_depth_u_max: ')
    print(f'Max: {gt_depth_u_max.max():.2f}, '
          f'Min: {gt_depth_u_max.min():.2f}, '
          f'Mean: {gt_depth_u_max.mean():.2f}')

    print('For gt_depth_v_max: ')
    print(f'Max: {gt_depth_v_max.max():.2f}, '
          f'Min: {gt_depth_v_max.min():.2f}, '
          f'Mean: {gt_depth_v_max.mean():.2f}')

    print('For gt_depth_u_min: ')
    print(f'Max: {gt_depth_u_min.max():.2f}, '
          f'Min: {gt_depth_u_min.min():.2f}, '
          f'Mean: {gt_depth_u_min.mean():.2f}')

    print('For gt_depth_v_min: ')
    print(f'Max: {gt_depth_v_min.max():.2f}, '
          f'Min: {gt_depth_v_min.min():.2f}, '
          f'Mean: {gt_depth_v_min.mean():.2f}')
