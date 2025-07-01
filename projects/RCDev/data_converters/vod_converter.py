import os
import copy
import pickle
from pathlib import Path
from concurrent import futures as futures

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import open3d as o3d
import mmengine
from mmdet3d.structures import points_cam2img, remove_outside_points, box_camera_to_lidar, points_in_rbbox, \
    center_to_corner_box3d
from mmdet3d.datasets.convert_utils import post_process_coords
from mmdet3d.registry import DATASETS
from mmdet3d.structures import CameraInstance3DBoxes, Box3DMode

from rcdev import VodDataset

DEBUG = False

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


def create_reduced_point_cloud(data_path):
    print(f'Generate reduced point cloud. this may take several minutes.')

    velodyne_reduced_path_train = Path(data_path) / 'training' / 'velodyne_reduced'
    velodyne_reduced_path_test = Path(data_path) / 'testing' / 'velodyne_reduced'

    if not velodyne_reduced_path_train.exists():
        velodyne_reduced_path_train.mkdir(parents=True)

    if not velodyne_reduced_path_test.exists():
        velodyne_reduced_path_test.symlink_to(
            os.path.relpath(velodyne_reduced_path_train, velodyne_reduced_path_test.parent))

    calib_path_train = Path(data_path) / 'training' / 'calib'
    image_path_train = Path(data_path) / 'training' / 'image_2'
    velodyne_path_train = Path(data_path) / 'training' / 'velodyne'
    num_features = 4 if Path(data_path).name == 'lidar' else 7

    idxs = [int(item.split('.')[0]) for item in os.listdir(velodyne_path_train)]
    idxs.sort()

    for idx in mmengine.track_iter_progress(idxs):
        velodyne_reduced_file = velodyne_reduced_path_train / f'{idx:05d}.bin'
        if velodyne_reduced_file.exists():
            continue

        calib_file = calib_path_train / f'{idx:05d}.txt'
        _, _, P2, _, R0_rect, Tr_velo_to_cam, _ = _read_calib_file(calib_file)

        image_file = image_path_train / f'{idx:05d}.jpg'
        width, height = _read_image_shape(image_file)

        velodyne_file = velodyne_path_train / f'{idx:05d}.bin'
        points = _read_velodyne_file(velodyne_file, num_features=num_features)

        points_reduced = remove_outside_points(points, R0_rect, Tr_velo_to_cam, P2, [width, height])
        points_reduced.tofile(velodyne_reduced_file)


def get_empty_instance():
    """Empty annotation for single instance."""
    instance = dict(
        # (list[float], required): list of 4 numbers representing
        # the bounding box of the instance, in (x1, y1, x2, y2) order.
        bbox=None,
        # (int, required): an integer in the range
        # [0, num_categories-1] representing the category label.
        bbox_label=None,
        #  (list[float], optional): list of 7 (or 9) numbers representing
        #  the 3D bounding box of the instance,
        #  in [x, y, z, w, h, l, yaw]
        #  (or [x, y, z, w, h, l, yaw, vx, vy]) order.
        bbox_3d=None,
        # (bool, optional): Whether to use the
        # 3D bounding box during training.
        bbox_3d_isvalid=None,
        # (int, optional): 3D category label
        # (typically the same as label).
        bbox_label_3d=None,
        # (float, optional): Projected center depth of the
        # 3D bounding box compared to the image plane.
        depth=None,
        #  (list[float], optional): Projected
        #  2D center of the 3D bounding box.
        center_2d=None,
        # (int, optional): Attribute labels
        # (fine-grained labels such as stopping, moving, ignore, crowd).
        attr_label=None,
        # (int, optional): The number of LiDAR
        # points in the 3D bounding box.
        num_lidar_pts=None,
        # (int, optional): The number of Radar
        # points in the 3D bounding box.
        num_radar_pts=None,
        # (int, optional): Difficulty level of
        # detecting the 3D bounding box.
        difficulty=None,
        unaligned_bbox_3d=None)
    return instance


def get_empty_multicamera_instances(camera_types):
    cam_instance = dict()
    for cam_type in camera_types:
        cam_instance[cam_type] = None
    return cam_instance


def get_empty_lidar_points():
    lidar_points = dict(
        # (int, optional) : Number of features for each point.
        num_pts_feats=None,
        # (str, optional): Path of LiDAR data file.
        lidar_path=None,
        # (list[list[float]], optional): Transformation matrix
        # from lidar to ego-vehicle
        # with shape [4, 4].
        # (Referenced camera coordinate system is ego in KITTI.)
        lidar2ego=None,
    )
    return lidar_points


def get_empty_radar_points():
    radar_points = dict(
        # (int, optional) : Number of features for each point.
        num_pts_feats=None,
        # (str, optional): Path of RADAR data file.
        radar_path=None,
        # Transformation matrix from lidar to
        # ego-vehicle with shape [4, 4].
        # (Referenced camera coordinate system is ego in KITTI.)
        radar2ego=None,
    )
    return radar_points


def get_empty_img_info():
    img_info = dict(
        # (str, required): the path to the image file.
        img_path=None,
        # (int) The height of the image.
        height=None,
        # (int) The width of the image.
        width=None,
        # (str, optional): Path of the depth map file
        depth_map=None,
        # (list[list[float]], optional) : Transformation
        # matrix from camera to image with
        # shape [3, 3], [3, 4] or [4, 4].
        cam2img=None,
        # (list[list[float]]): Transformation matrix from lidar
        # or depth to image with shape [4, 4].
        lidar2img=None,
        # (list[list[float]], optional) : Transformation
        # matrix from camera to ego-vehicle
        # with shape [4, 4].
        cam2ego=None)
    return img_info


def get_single_image_sweep(camera_types):
    single_image_sweep = dict(
        # (float, optional) : Timestamp of the current frame.
        timestamp=None,
        # (list[list[float]], optional) : Transformation matrix
        # from ego-vehicle to the global
        ego2global=None)
    # (dict): Information of images captured by multiple cameras
    images = dict()
    for cam_type in camera_types:
        images[cam_type] = get_empty_img_info()
    single_image_sweep['images'] = images
    return single_image_sweep


def get_single_lidar_sweep():
    single_lidar_sweep = dict(
        # (float, optional) : Timestamp of the current frame.
        timestamp=None,
        # (list[list[float]], optional) : Transformation matrix
        # from ego-vehicle to the global
        ego2global=None,
        # (dict): Information of images captured by multiple cameras
        lidar_points=get_empty_lidar_points())
    return single_lidar_sweep


def get_empty_standard_data_info(camera_types=['CAM0', 'CAM1', 'CAM2', 'CAM3', 'CAM4']):
    data_info = dict(
        # (str): Sample id of the frame.
        sample_idx=None,
        # (str, optional): '000010'
        token=None,
        **get_single_image_sweep(camera_types),
        # (dict, optional): dict contains information
        # of LiDAR point cloud frame.
        lidar_points=get_empty_lidar_points(),
        # (dict, optional) Each dict contains
        # information of Radar point cloud frame.
        radar_points=get_empty_radar_points(),
        # (list[dict], optional): Image sweeps data.
        image_sweeps=[],
        lidar_sweeps=[],
        instances=[],
        # (list[dict], optional): Required by object
        # detection, instance  to be ignored during training.
        instances_ignore=[],
        # (str, optional): Path of semantic labels for each point.
        pts_semantic_mask_path=None,
        # (str, optional): Path of instance labels for each point.
        pts_instance_mask_path=None)
    return data_info


def clear_instance_unused_keys(instance):
    keys = list(instance.keys())
    for k in keys:
        if instance[k] is None:
            del instance[k]
    return instance


def clear_data_info_unused_keys(data_info):
    keys = list(data_info.keys())
    empty_flag = True
    for key in keys:
        # we allow no annotations in datainfo
        if key in ['instances', 'cam_sync_instances', 'cam_instances']:
            empty_flag = False
            continue
        if isinstance(data_info[key], list):
            if len(data_info[key]) == 0:
                del data_info[key]
            else:
                empty_flag = False
        elif data_info[key] is None:
            del data_info[key]
        elif isinstance(data_info[key], dict):
            _, sub_empty_flag = clear_data_info_unused_keys(data_info[key])
            if sub_empty_flag is False:
                empty_flag = False
            else:
                # sub field is empty
                del data_info[key]
        else:
            empty_flag = False

    return data_info, empty_flag


def calculate_num_points_in_gt(points, annotations, R0_rect, Tr_velo_to_cam):
    dims = annotations['dimensions']
    loc = annotations['location']
    rots = annotations['rotation_y']
    gt_boxes_camera = np.concatenate([loc, dims, rots[..., np.newaxis]], axis=1)
    gt_boxes_lidar = box_camera_to_lidar(gt_boxes_camera, R0_rect, Tr_velo_to_cam)
    indices = points_in_rbbox(points[:, :3], gt_boxes_lidar)
    num_points_in_gt = indices.sum(0)
    num_points_in_gt = num_points_in_gt.astype(np.int32)
    return num_points_in_gt, indices


def get_vod_info(root_path, training, ids, num_worker=8):
    def map_func(idx):
        info = get_empty_standard_data_info(camera_types=['CAM2'])

        info['sample_idx'] = idx

        calib_path = Path(root_path) / ('training' if training else 'testing') / 'calib' / f'{idx:05d}.txt'
        image_path = Path(root_path) / ('training' if training else 'testing') / 'image_2' / f'{idx:05d}.jpg'
        velodyne_path = Path(root_path) / ('training' if training else 'testing') / 'velodyne' / f'{idx:05d}.bin'
        plane_path = Path(root_path) / ('training' if training else 'testing') / 'planes' / f'{idx:05d}.txt'
        label_path = Path(root_path) / ('training' if training else 'testing') / 'label_2' / f'{idx:05d}.txt'

        _, _, P2, _, R0_rect, Tr_velo_to_cam, _ = _read_calib_file(calib_path)
        width, height = _read_image_shape(image_path)

        info['images']['CAM2']['cam2img'] = P2.tolist()
        info['images']['CAM2']['lidar2cam'] = Tr_velo_to_cam.tolist()
        info['images']['CAM2']['lidar2img'] = (P2 @ Tr_velo_to_cam).tolist()
        info['images']['CAM2']['img_path'] = image_path.name
        info['images']['CAM2']['width'], info['images']['CAM2']['height'] = width, height

        info['lidar_points']['num_pts_feats'] = 4 if Path(root_path).name == 'lidar' else 7
        info['lidar_points']['lidar_path'] = velodyne_path.name
        info['lidar_points']['Tr_velo_to_cam'] = Tr_velo_to_cam.tolist()

        plane = _read_plane_file(plane_path)
        info['plane'] = plane.tolist()

        anns = _read_label_file(label_path) if training else None
        if anns is not None:
            # Calculate number of points in each ground truth box
            points = _read_velodyne_file(velodyne_path, num_features=info['lidar_points']['num_pts_feats'])
            anns['num_points_in_gt'], mask_points_in_gt = calculate_num_points_in_gt(points, anns, R0_rect,
                                                                                     Tr_velo_to_cam)
            if DEBUG:
                # convert points in lidar coordinate to camera coordinate
                xyz_lidar = points[:, :3]  # (N, 3)
                xyz1_lidar = np.concatenate(
                    [xyz_lidar, np.ones((xyz_lidar.shape[0], 1), dtype=xyz_lidar.dtype)], axis=1)  # (N, 4)
                xyz1_cam = (xyz1_lidar @ Tr_velo_to_cam.T)  # (N, 4)
                xyz_cam = xyz1_cam[:, :3]  # (N, 3)
                points_cam = np.concatenate([xyz_cam, points[:, 3:]], axis=1)

                vis = o3d.visualization.Visualizer()
                vis.create_window(window_name=f'{idx:05d}', width=1920, height=1080)
                for i in range(mask_points_in_gt.shape[1]):
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(points_cam[mask_points_in_gt[:, i], :3])
                    vis.add_geometry(pcd)

                    center = anns['location'][i] - anns['dimensions'][i] * np.array([0, 0.5, 0])
                    rot = o3d.geometry.get_rotation_matrix_from_xyz(np.array([0, anns['rotation_y'][i], 0]))
                    extent = anns['dimensions'][i]
                    bbox = o3d.geometry.OrientedBoundingBox(center, rot, extent)
                    bbox.color = np.array([0, 0, 0])
                    vis.add_geometry(bbox)
                vis.get_render_option().background_color = np.asarray([1, 1, 1])
                vis.get_render_option().point_size = 2
                vis.get_render_option().show_coordinate_frame = True
                vis.run()
                vis.destroy_window()

            # add instances and cam_instances
            num_instances = len(anns['name'])
            instance_list = []
            cam_instance_list = []
            for instance_id in range(num_instances):
                instance = get_empty_instance()

                instance['bbox'] = anns['bbox'][instance_id].tolist()

                if anns['name'][instance_id] in METAINFO['classes']:
                    instance['bbox_label'] = METAINFO['classes'].index(anns['name'][instance_id])
                else:
                    IGNORE_CLASS_NAME.add(anns['name'][instance_id])
                    instance['bbox_label'] = -1

                loc = anns['location'][instance_id]
                dim = anns['dimensions'][instance_id]
                rot = anns['rotation_y'][:, None][instance_id]

                dst = np.array([0.5, 0.5, 0.5])
                src = np.array([0.5, 1.0, 0.5])
                center_3d = loc + dim * (dst - src)  # (x, y, z)
                center_2d = points_cam2img(center_3d.reshape([1, 3]), P2, with_depth=True)
                center_2d = center_2d.squeeze()  # (u, v, d)
                instance['center_2d'] = center_2d[:2].tolist()
                instance['depth'] = center_2d[2]

                gt_bboxes_3d = np.concatenate([loc, dim, rot])
                instance['bbox_3d'] = gt_bboxes_3d.tolist()  # bottom center format
                instance['bbox_label_3d'] = copy.deepcopy(instance['bbox_label'])

                instance['truncated'] = anns['truncated'][instance_id]
                instance['occluded'] = anns['occluded'][instance_id]
                instance['alpha'] = anns['alpha'][instance_id]
                instance['score'] = anns['score'][instance_id]

                instance['num_lidar_pts'] = anns['num_points_in_gt'][instance_id]

                instance['id'] = instance_id

                instance = clear_instance_unused_keys(instance)
                instance_list.append(instance)

                if DEBUG:
                    img = plt.imread(image_path)
                    plt.imshow(img)
                    x1, y1, x2, y2 = instance['bbox']
                    plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color='red', linewidth=2)
                    x, y = instance['center_2d']
                    plt.scatter(x, y, c='r', s=50, marker='x')
                    plt.show()

                cam_instance = dict()

                corners_3d = center_to_corner_box3d(
                    centers=center_3d.reshape(1, 3),
                    dims=dim.reshape(1, 3),
                    angles=rot,
                    origin=(0.5, 0.5, 0.5),
                    axis=1)
                corners_3d = corners_3d[0]  # (1, 8, 3) -> (8, 3)
                in_front = np.argwhere(corners_3d[:, 2] > 0).flatten()
                corners_3d = corners_3d[in_front, :]
                corners_2d = points_cam2img(corners_3d, P2, with_depth=False)
                corners_bbox_2d = post_process_coords(corners_2d.tolist(), imsize=(width, height))
                if corners_bbox_2d is None:
                    continue
                cam_instance['bbox'] = list(corners_bbox_2d)
                cam_instance['bbox_label'] = instance['bbox_label']

                cam_instance['bbox_3d'] = gt_bboxes_3d.tolist()  # bottom center format
                cam_instance['bbox_label_3d'] = copy.deepcopy(cam_instance['bbox_label'])

                cam_instance['center_2d'] = center_2d[:2].tolist()
                cam_instance['depth'] = center_2d[2]
                if cam_instance['depth'] <= 0:
                    continue

                cam_instance['truncated'] = anns['truncated'][instance_id]
                cam_instance['occluded'] = anns['occluded'][instance_id]
                cam_instance['alpha'] = anns['alpha'][instance_id]
                cam_instance['score'] = anns['score'][instance_id]

                cam_instance['num_lidar_pts'] = anns['num_points_in_gt'][instance_id]

                cam_instance['id'] = instance_id

                cam_instance_list.append(cam_instance)

                if DEBUG:
                    img = plt.imread(image_path)
                    plt.imshow(img)
                    x1, y1, x2, y2 = cam_instance['bbox']
                    plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color='red', linewidth=2)
                    x, y = cam_instance['center_2d']
                    plt.scatter(x, y, c='r', s=50, marker='x')
                    plt.show()

            info['instances'] = instance_list
            info['cam_instances'] = get_empty_multicamera_instances(camera_types=['CAM2'])
            info['cam_instances']['CAM2'] = cam_instance_list

        info, _ = clear_data_info_unused_keys(info)

        return info

    if DEBUG:
        infos = []
        for id in ids:
            info = map_func(id)
            infos.append(info)
    else:
        with futures.ThreadPoolExecutor(num_worker) as executor:
            infos = executor.map(map_func, ids)
        infos = list(infos)

    metainfo = dict()
    metainfo['categories'] = {k: i for i, k in enumerate(METAINFO['classes'])}
    if IGNORE_CLASS_NAME:
        for ignore_class in IGNORE_CLASS_NAME:
            metainfo['categories'][ignore_class] = -1
    metainfo['dataset'] = 'vod'
    metainfo['info_version'] = '2.0'

    vod_info = dict(metainfo=metainfo, data_list=infos)

    return vod_info


def create_vod_info_file(data_path, pkl_prefix='vod'):
    imageset_folder = Path(data_path) / 'ImageSets'
    train_ids = _read_imageset_file(str(imageset_folder / 'train.txt'))
    val_ids = _read_imageset_file(str(imageset_folder / 'val.txt'))
    test_ids = _read_imageset_file(str(imageset_folder / 'test.txt'))

    print('Generate info. this may take several minutes.')

    vod_infos_train = get_vod_info(data_path, training=True, ids=train_ids)
    filename_train = Path(data_path) / f'{pkl_prefix}_infos_train.pkl'
    print(f'Vod info train file is saved to {filename_train}')
    mmengine.dump(vod_infos_train, filename_train)

    vod_infos_val = get_vod_info(data_path, training=True, ids=val_ids)
    filename_val = Path(data_path) / f'{pkl_prefix}_infos_val.pkl'
    print(f'Vod info val file is saved to {filename_val}')
    mmengine.dump(vod_infos_val, filename_val)

    filename_trainval = Path(data_path) / f'{pkl_prefix}_infos_trainval.pkl'
    print(f'Vod info trainval file is saved to {filename_trainval}')
    # merge train and val infos
    vod_infos_trainval = {
        'metainfo': vod_infos_train['metainfo'],
        'data_list': vod_infos_train['data_list'] + vod_infos_val['data_list']
    }
    mmengine.dump(vod_infos_trainval, filename_trainval)

    vod_infos_test = get_vod_info(data_path, training=False, ids=test_ids)
    filename_test = Path(data_path) / f'{pkl_prefix}_infos_test.pkl'
    print(f'Vod info test file is saved to {filename_test}')
    mmengine.dump(vod_infos_test, filename_test)


def create_groundtruth_database(data_path, info_prefix, info_path):
    print('Create GT Database of VoD')

    num_pts_feats = 4 if Path(data_path).name == 'lidar' else 7
    backend_args = None

    dataset_cfg = dict(
        type='VodDataset',
        data_root=data_path,
        ann_file=info_path,
        modality=dict(use_lidar=True, use_camera=False),
        data_prefix=dict(pts='training/velodyne_reduced', img='training/image_2'),
        pipeline=[
            dict(
                type='mmdet3d.LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=num_pts_feats,
                use_dim=num_pts_feats,
                backend_args=backend_args),
            dict(
                type='mmdet3d.LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True,
                backend_args=backend_args)
        ]
    )

    dataset = DATASETS.build(dataset_cfg)

    database_save_path = os.path.join(data_path, f'{info_prefix}_gt_database')
    mmengine.mkdir_or_exist(database_save_path)

    db_info_save_path = os.path.join(data_path, f'{info_prefix}_dbinfos_train.pkl')

    all_db_infos = dict()
    group_counter = 0
    for i in mmengine.track_iter_progress(list(range(len(dataset)))):
        data_info = dataset.get_data_info(i)
        example = dataset.pipeline(data_info)

        sample_idx = example['sample_idx']
        annos = example['ann_info']
        points = example['points'].numpy()
        gt_boxes_3d = annos['gt_bboxes_3d'].numpy()
        names = [dataset.metainfo['classes'][i] for i in annos['gt_labels_3d']]

        num_obj = gt_boxes_3d.shape[0]
        point_indices = points_in_rbbox(points, gt_boxes_3d)

        for j in range(num_obj):
            filename = f'{sample_idx}_{names[j]}_{j}.bin'
            abs_filepath = os.path.join(database_save_path, filename)
            rel_filepath = os.path.join(f'{info_prefix}_gt_database', filename)

            # save point clouds and image patches for each object
            gt_points = points[point_indices[:, j]]
            gt_points[:, :3] -= gt_boxes_3d[j, :3]
            gt_points.tofile(abs_filepath)

            db_info = {
                'name': names[j],
                'path': rel_filepath,
                'sample_idx': sample_idx,
                'gt_idx': j,
                'box3d_lidar': gt_boxes_3d[j],
                'num_points_in_gt': gt_points.shape[0],
                'group_id': group_counter,
                'score': annos['score'][j],
                'difficulty': 0
            }

            group_counter += 1

            if names[j] not in all_db_infos.keys():
                all_db_infos[names[j]] = []
            all_db_infos[names[j]].append(db_info)

    for k, v in all_db_infos.items():
        print(f'load {len(v)} {k} database infos')

    with open(db_info_save_path, 'wb') as f:
        pickle.dump(all_db_infos, f)


def summary_dataset(root_path, info_prefix, convert_to_lidar=True):
    info_train_path = f'{root_path}/{info_prefix}_infos_train.pkl'
    info_train = mmengine.load(info_train_path)

    # calculate anchor
    bbox_3d_all = []
    bbox_label_3d_all = []
    bbox_all = []
    bbox_label_all = []
    for data in mmengine.track_iter_progress(info_train['data_list']):
        bbox_3d = []
        bbox_label_3d = []
        bbox = []
        bbox_label = []
        for instance in data['instances']:
            bbox_3d.append(instance['bbox_3d'])
            bbox_label_3d.append(instance['bbox_label_3d'])
            bbox.append(instance['bbox'])
            bbox_label.append(instance['bbox_label'])

        if len(bbox_3d) > 0:
            bbox_3d = np.array(bbox_3d, dtype=np.float32)
            bbox_label_3d = np.array(bbox_label_3d, dtype=np.int64)
        else:
            bbox_3d = np.zeros((0, 7), dtype=np.float32)
            bbox_label_3d = np.zeros((0,), dtype=np.int64)
        mask = bbox_label_3d >= 0
        bbox_3d = bbox_3d[mask]
        bbox_label_3d = bbox_label_3d[mask]

        if len(bbox) > 0:
            bbox = np.array(bbox, dtype=np.float32)
            bbox_label = np.array(bbox_label, dtype=np.int64)
        else:
            bbox = np.zeros((0, 4), dtype=np.float32)
            bbox_label = np.zeros((0,), dtype=np.int64)
        mask = bbox_label >= 0
        bbox = bbox[mask]
        bbox_label = bbox_label[mask]

        if convert_to_lidar:
            # convert bbox_3d from camera to lidar
            lidar2cam = np.array(data['images']['CAM2']['lidar2cam'], dtype=np.float32)
            cam2lidar = np.linalg.inv(lidar2cam)
            bbox_3d = CameraInstance3DBoxes(bbox_3d).convert_to(Box3DMode.LIDAR, cam2lidar)
            bbox_3d = bbox_3d.numpy()

        bbox_3d_all.append(bbox_3d)
        bbox_label_3d_all.append(bbox_label_3d)

        bbox_all.append(bbox)
        bbox_label_all.append(bbox_label)

    bbox_3d_all = np.concatenate(bbox_3d_all, axis=0)
    bbox_label_3d_all = np.concatenate(bbox_label_3d_all, axis=0)
    bbox_all = np.concatenate(bbox_all, axis=0)
    bbox_label_all = np.concatenate(bbox_label_all, axis=0)

    print('Dataset Summary:')

    print(f'Instances in 3D Bbox, convert_to_lidar={convert_to_lidar}:')
    for class_name, label in info_train['metainfo']['categories'].items():
        if label >= 0:
            mask = bbox_label_3d_all == label
            num_instances = np.sum(mask)
            if num_instances > 0:
                bbox_3d_class = bbox_3d_all[mask]
                print(f'Class: {class_name}, Num Instances: {num_instances}\n'
                      f'Avg Center: {np.mean(bbox_3d_class[:, :3], axis=0)}\n'
                      f'Avg Size: {np.mean(bbox_3d_class[:, 3:6], axis=0)}\n'
                      f'Avg Rotation: {np.mean(bbox_3d_class[:, 6])}')
            else:
                print(f'Class: {class_name}, Num Instances: {num_instances}')

    print('Instances in 2D Bbox:')
    for class_name, label in info_train['metainfo']['categories'].items():
        if label >= 0:
            mask = bbox_label_all == label
            num_instances = np.sum(mask)
            if num_instances > 0:
                bbox_class = bbox_all[mask]
                print(f'Class: {class_name}, Num Instances: {num_instances}\n'
                      f'Min X1: {np.min(bbox_class[:, 0])}\n'
                      f'Min Y1: {np.min(bbox_class[:, 1])}\n'
                      f'Max X2: {np.max(bbox_class[:, 2])}\n'
                      f'Max Y2: {np.max(bbox_class[:, 3])}')
            else:
                print(f'Class: {class_name}, Num Instances: {num_instances}')
