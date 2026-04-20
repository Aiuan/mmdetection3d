import os
import copy
import pickle
from pathlib import Path
from concurrent import futures as futures

import numpy as np
from PIL import Image
import open3d as o3d
import mmengine
from mmdet3d.structures import points_cam2img, remove_outside_points, box_camera_to_lidar, points_in_rbbox, \
    center_to_corner_box3d
from mmdet3d.datasets.convert_utils import post_process_coords
from mmdet3d.registry import DATASETS
from mmdet3d.structures import CameraInstance3DBoxes, Box3DMode

DEBUG = True

METAINFO = {
    'classes': ('Car', 'Pedestrian', 'Cyclist'),
    'palette': [(165, 42, 42), (106, 0, 228), (119, 11, 32)]
}

IGNORE_CLASS_NAME = set()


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


def _read_label_file(label_path):
    with open(label_path, 'r') as f:
        lines = f.readlines()

    content = [line.strip().split(' ') for line in lines]

    annotations = {}
    annotations['name'] = np.array([x[0] for x in content])
    annotations['truncated'] = np.array([float(x[1]) for x in content])
    annotations['occluded'] = np.array([int(x[2]) for x in content])
    annotations['alpha'] = np.array([float(x[3]) for x in content])
    annotations['bbox'] = np.array([[float(info) for info in x[4:8]]
                                    for x in content]).reshape(-1, 4)
    # dimensions will convert hwl format to standard lhw(camera) format.
    annotations['dimensions'] = np.array([[float(info) for info in x[8:11]]
                                          for x in content]).reshape(-1, 3)[:, [2, 0, 1]]
    annotations['location'] = np.array([[float(info) for info in x[11:14]]
                                        for x in content]).reshape(-1, 3)
    annotations['rotation_y'] = np.array([float(x[14]) for x in content]).reshape(-1)
    try:
        annotations['score'] = np.array([float(x[15]) for x in content])
    except:
        annotations['score'] = np.array([1.0 for _ in content])

    return annotations


def _read_velodyne_file(velodyne_path, num_features):
    points = np.fromfile(velodyne_path, dtype=np.float32).reshape([-1, num_features])
    return points


def _read_plane_file(plane_path):
    with open(plane_path, 'r') as f:
        lines = f.readlines()

    plane = np.array([float(i) for i in lines[3].split()])
    return plane


def _read_image_shape(image_path):
    with Image.open(image_path) as img:
        width, height = img.size
    return width, height


def create_plane(data_path):
    print(f'Generate plane. this may take several minutes.')

    lidar_path = Path(data_path).parent / 'lidar'
    lidar_plane_path_train = lidar_path / 'training' / 'planes'
    lidar_plane_path_test = lidar_path / 'testing' / 'planes'
    cur_plane_path_train = Path(data_path) / 'training' / 'planes'
    cur_plane_path_test = Path(data_path) / 'testing' / 'planes'

    if not lidar_plane_path_train.exists():
        lidar_plane_path_train.mkdir(parents=True)

    if not lidar_plane_path_test.exists():
        lidar_plane_path_test.symlink_to(os.path.relpath(lidar_plane_path_train, lidar_plane_path_test.parent))

    if not cur_plane_path_train.exists():
        cur_plane_path_train.symlink_to(os.path.relpath(lidar_plane_path_train, cur_plane_path_train.parent))

    if not cur_plane_path_test.exists():
        cur_plane_path_test.symlink_to(os.path.relpath(cur_plane_path_train, cur_plane_path_test.parent))

    lidar_calib_path_train = lidar_path / 'training' / 'calib'
    lidar_velodyne_path_train = lidar_path / 'training' / 'velodyne'

    idxs = [int(item.split('.')[0]) for item in os.listdir(lidar_velodyne_path_train)]
    idxs.sort()

    for idx in mmengine.track_iter_progress(idxs):
        plane_file = lidar_plane_path_train / f'{idx:05d}.txt'
        if plane_file.exists():
            continue

        calib_file = lidar_calib_path_train / f'{idx:05d}.txt'
        _, _, P2, _, _, Tr_velo_to_cam, _ = _read_calib_file(calib_file)

        velodyne_file = lidar_velodyne_path_train / f'{idx:05d}.bin'
        points_lidar = _read_velodyne_file(velodyne_file, num_features=4)

        # convert points in lidar coordinate to camera coordinate
        xyz_lidar = points_lidar[:, :3]  # (N, 3)
        xyz1_lidar = np.concatenate(
            [xyz_lidar, np.ones((xyz_lidar.shape[0], 1), dtype=xyz_lidar.dtype)], axis=1)  # (N, 4)
        xyz1_cam = (xyz1_lidar @ Tr_velo_to_cam.T)  # (N, 4)
        xyz_cam = xyz1_cam[:, :3]  # (N, 3)
        points_cam = np.concatenate([xyz_cam, points_lidar[:, 3:]], axis=1)

        # calculate plane parameters in camera coordinate
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_cam[:, :3])
        plane_model, inliers = pcd.segment_plane(distance_threshold=1 * 1e-3, ransac_n=3, num_iterations=1000)
        a, b, c, d = plane_model

        if DEBUG:
            outliers = list(set(range(len(points_cam))) - set(inliers))

            pcd_ground = o3d.geometry.PointCloud()
            pcd_ground.points = o3d.utility.Vector3dVector(points_cam[inliers, :3])
            pcd_ground.paint_uniform_color([1.0, 0.0, 0.0])

            pcd_noground = o3d.geometry.PointCloud()
            pcd_noground.points = o3d.utility.Vector3dVector(points_cam[outliers, :3])
            pcd_noground.paint_uniform_color([0.0, 1.0, 0.0])

            x_min, x_max = -20, 20
            z_min, z_max = -20, 20
            plane = []
            for x in np.arange(x_min, x_max, 0.1):
                for z in np.arange(z_min, z_max, 0.1):
                    y = - (a / b) * x - (c / b) * z - d / b
                    plane.append([x, y, z])
            pcd_plane = o3d.geometry.PointCloud()
            pcd_plane.points = o3d.utility.Vector3dVector(plane)
            pcd_plane.paint_uniform_color([0.5, 0.5, 0.5])

            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name=f'{idx:05d}', width=1920, height=1080)
            vis.add_geometry(pcd_noground)
            vis.add_geometry(pcd_ground)
            vis.add_geometry(pcd_plane)
            vis.get_render_option().background_color = np.asarray([1, 1, 1])
            vis.get_render_option().point_size = 2
            vis.get_render_option().show_coordinate_frame = True
            vis.run()
            vis.destroy_window()

        # save plane parameters
        with open(plane_file, 'w') as f:
            f.write('# Matrix\n')
            f.write('WIDTH 4\n')
            f.write('HEIGHT 1\n')
            f.write(f'{a} {b} {c} {d}')


def create_mm_point_cloud(data_path, depth_folder):
    print(f'Generate mm point cloud from {depth_folder} and velodyne. this may take several minutes.')
