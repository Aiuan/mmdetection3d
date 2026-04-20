import os
import glob
import json
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import open3d as o3d

CLASS_NAMES = ['car', 'bus', 'truck', 'special_vehicle', 'pedestrian',
               'motorcyclist', 'motorcycle', 'cyclist', 'cycle', 'tricyclist', 'tricycle']

POINT_CLOUD_RANGE = [-51.2, 0, -5.0, 51.2, 51.2, 1.4]  # x_min, y_min, z_min, x_max, y_max, z_max

ROOT_FlexRadar_label = '/mnt/ourDataset_v2/ourDataset_v2_label'

ROOT_FlexRadar = '/mnt/ourDataset_v2/ourDataset_v2'

ROOT_Dataset = '/mnt/HotDisk/personal_data/aify/data_CRLP'

DEBUG_ON = False


def process(root_data, root_output, with_label, mode=None, rate=3):
    if not os.path.exists(root_data):
        raise ValueError(f'{root_data} is not existed.')

    if not os.path.exists(root_output):
        os.makedirs(root_output)

    count_group = 0
    count_frame = 0

    train = []
    val = []
    trainval = []

    group_folders = os.listdir(root_data)
    group_folders.sort()
    for i, group_folder in enumerate(group_folders):
        if mode is not None and mode not in group_folder:
            continue

        count_group += 1
        print(f'({i + 1}/{len(group_folders)}) Processing No.{count_group} Group: {group_folder}.')

        frame_folders = os.listdir(os.path.join(root_data, group_folder))
        frame_folders.sort()
        for j, frame_folder in enumerate(frame_folders):
            count_frame += 1
            print(f'({j + 1}/{len(frame_folders)}) Processing No.{count_frame} Frame: {group_folder}/{frame_folder}.')

            if j % (rate + 1) != 0:
                train.append(f'{group_folder}_{frame_folder}')
            else:
                val.append(f'{group_folder}_{frame_folder}')
            trainval.append(f'{group_folder}_{frame_folder}')

            create_radar_rawdata(root_data, root_output, group_folder, frame_folder)
            create_radar_calibmat(root_data, root_output, group_folder, frame_folder)
            create_radar_pcd(root_data, root_output, group_folder, frame_folder)
            create_lidar_pcd(root_data, root_output, group_folder, frame_folder)
            create_calib(root_data, root_output, group_folder, frame_folder)
            if with_label:
                create_label(root_data, root_output, group_folder, frame_folder)

    with open(os.path.join(root_output, 'train.txt'), 'w') as f:
        f.writelines([line + '\n' for line in train])

    with open(os.path.join(root_output, 'val.txt'), 'w') as f:
        f.writelines([line + '\n' for line in val])

    with open(os.path.join(root_output, 'trainval.txt'), 'w') as f:
        f.writelines([line + '\n' for line in trainval])


def create_radar_rawdata(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'radar_rawdata')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.adcdata.npz')
    if not os.path.exists(output_path):
        src_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'TIRadar', '*.adcdata.npz'))[0]
        dst_path = output_path
        os.symlink(src_path, dst_path)

    if DEBUG_ON:
        data = np.load(output_path, allow_pickle=True)
        res = {
            'data_imag': data['data_imag'],
            'data_real': data['data_real'],
            'mode_infos': data['mode_infos'][()]
        }
        print('Radar Raw ADC Data Keys:', res.keys())


def create_radar_calibmat(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'radar_calibmat')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.mat')
    if not os.path.exists(output_path):
        src_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'TIRadar', '*.mat'))[0]
        dst_path = output_path
        os.symlink(src_path, dst_path)

    if DEBUG_ON:
        data = scipy.io.loadmat(output_path)

        calibResult = dict()
        keys = data['calibResult'].dtype.names
        values = data['calibResult'].tolist()[0][0]
        for key, value in zip(keys, values):
            calibResult[key] = value
        calibResult['AngleMat'] = calibResult['AngleMat'].astype(np.float64)
        calibResult['RangeMat'] = calibResult['RangeMat'].astype(np.int64)
        calibResult['PeakValMat'] = calibResult['PeakValMat'].astype(np.complex128)
        calibResult['RxMismatch'] = calibResult['RxMismatch'].astype(np.float64)
        calibResult['TxMismatch'] = calibResult['TxMismatch'].astype(np.float64)
        calibResult['Rx_fft'] = calibResult['Rx_fft'].astype(np.complex128)

        params = dict()
        keys = data['params'].dtype.names
        values = data['params'].tolist()[0][0]
        for key, value in zip(keys, values):
            params[key] = value[0, 0]
        params['Slope_MHzperus'] = float(params['Slope_MHzperus'])
        params['Sampling_Rate_sps'] = int(params['Sampling_Rate_sps'])

        res = {
            'calibResult': calibResult,
            'params': params
        }

        print('Radar Calibration Matrix Keys:', res.keys())


def create_radar_pcd(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'radar_pcd')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.bin')
    if not os.path.exists(output_path):
        pcd_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'TIRadar', '*.pcd'))[0]
        points = np.loadtxt(pcd_path, skiprows=10, dtype=np.float32)
        points = points[:, :5]  # x, y, z, doppler, snr
        points.tofile(output_path)

    if DEBUG_ON:
        points = np.fromfile(output_path, dtype=np.float32).reshape(-1, 5)
        show_points_with_boxes(points, color_dim=4)


def create_lidar_pcd(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'lidar_pcd')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.bin')
    if not os.path.exists(output_path):
        pcd_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'VelodyneLidar', '*.pcd'))[0]
        points = np.loadtxt(pcd_path, skiprows=10, dtype=np.float32)
        points = points[:, :4]  # x, y, z, intensity

        points, _ = filter_points(points, POINT_CLOUD_RANGE)

        points.tofile(output_path)

    if DEBUG_ON:
        points = np.fromfile(output_path, dtype=np.float32).reshape(-1, 4)
        show_points_with_boxes(points, color_dim=3)


def create_calib(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'calib')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.npy')
    if not os.path.exists(output_path):
        radar_json_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'TIRadar', '*.json'))[0]
        with open(radar_json_path, "r") as f:
            radar_json = json.load(f)
        radar2cam = np.array(radar_json['TIRadar_to_LeopardCamera0_extrinsic'], dtype=np.float32)

        lidar_json_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'VelodyneLidar', '*.json'))[0]
        with open(lidar_json_path, "r") as f:
            lidar_json = json.load(f)
        lidar2cam = np.array(lidar_json['VelodyneLidar_to_LeopardCamera0_extrinsic'], dtype=np.float32)

        lidar2radar = np.linalg.inv(radar2cam) @ lidar2cam

        np.save(output_path, lidar2radar)

    if DEBUG_ON:
        lidar2radar = np.load(output_path)
        print('Lidar to Radar Calibration Matrix:')
        print(lidar2radar)


def create_label(root_data, root_output, group_folder, frame_folder):
    root_output = os.path.join(root_output, 'label')
    if not os.path.exists(root_output):
        os.makedirs(root_output)

    output_path = os.path.join(root_output, f'{group_folder}_{frame_folder}.npz')
    if not os.path.exists(output_path):
        class2label = {class_name: i for i, class_name in enumerate(CLASS_NAMES)}

        lidar_json_path = glob.glob(os.path.join(root_data, group_folder, frame_folder, 'VelodyneLidar', '*.json'))[0]
        with open(lidar_json_path, "r") as f:
            lidar_json = json.load(f)

        if lidar_json.get('annotation', None):
            gt_labels = []
            gt_boxes = []
            occluded = []
            truncated = []
            motion = []
            for ann in lidar_json['annotation']:
                gt_labels.append(class2label[ann['class']])
                gt_boxes.append([ann['x'], ann['y'], ann['z'], ann['l'], ann['w'], ann['h'], ann['alpha']])
                occluded.append(ann['occluded'])
                truncated.append(ann['truncated'])
                motion.append(ann['motion'])
            gt_labels = np.array(gt_labels, dtype=np.int64)
            gt_boxes = np.array(gt_boxes, dtype=np.float32)
            occluded = np.array(occluded, dtype=np.int64)
            truncated = np.array(truncated, dtype=np.int64)
            motion = np.array(motion, dtype=np.bool8)
        else:
            gt_labels = np.array([], dtype=np.int64)
            gt_boxes = np.array([], dtype=np.float32).reshape(0, 7)
            occluded = np.array([], dtype=np.int64)
            truncated = np.array([], dtype=np.int64)
            motion = np.array([], dtype=np.bool8)

        gt_boxes, mask_boxes = filter_boxes(gt_boxes, POINT_CLOUD_RANGE)
        gt_labels = gt_labels[mask_boxes]
        occluded = occluded[mask_boxes]
        truncated = truncated[mask_boxes]
        motion = motion[mask_boxes]

        np.savez(output_path, gt_boxes=gt_boxes, gt_labels=gt_labels,
                 occluded=occluded, truncated=truncated, motion=motion)

    if DEBUG_ON:
        data = np.load(output_path)
        gt_boxes = data['gt_boxes']

        lidar_pcd_path = os.path.join(
            root_output.replace('label', 'lidar_pcd'),
            f'{group_folder}_{frame_folder}.bin')
        points = np.fromfile(lidar_pcd_path, dtype=np.float32).reshape(-1, 4)

        show_points_with_boxes(points, boxes=gt_boxes, color_dim=3)


def filter_points(points, point_cloud_range):
    mask_x = np.logical_and(points[:, 0] >= point_cloud_range[0], points[:, 0] <= point_cloud_range[3])
    mask_y = np.logical_and(points[:, 1] >= point_cloud_range[1], points[:, 1] <= point_cloud_range[4])
    mask_z = np.logical_and(points[:, 2] >= point_cloud_range[2], points[:, 2] <= point_cloud_range[5])
    mask = mask_x & mask_y & mask_z
    return points[mask], mask


def filter_boxes(boxes, point_cloud_range):
    corners = boxes2corners(boxes)  # (N, 8, 3)
    mask = np.logical_and(
        corners >= np.array(point_cloud_range[0:3], dtype=np.float32).reshape((1, 1, 3)),
        corners <= np.array(point_cloud_range[3:6], dtype=np.float32).reshape((1, 1, 3))
    )
    mask = np.all(mask, axis=2).any(axis=1)  # (N,)
    return boxes[mask], mask


def boxes2corners(boxes):
    """Convert boxes to corners.
    Args:
        boxes (np.ndarray): (N, 7) x, y, z, length, width, height, rotation_z
    Returns:
        corners (np.ndarray): (N, 8, 3)
        x0y0z0, x0y0z1, x0y1z1, x0y1z0, x1y0z0, x1y0z1, x1y1z1, x1y1z0
        where x0 < x1, y0 < y1, z0 < z1
            2 -------- 6
           /|         /|
          1 -------- 5 .
          | |        | |   ----->x
          . 3 -------- 7
          |/         |/
          0 -------- 4
    """
    corners_norm = np.array([
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5]
    ], dtype=np.float32)
    corners_init = boxes[:, 3:6].reshape([-1, 1, 3]) * corners_norm.reshape([1, 8, 3])

    rz = boxes[:, 6]
    sin = np.sin(rz)
    cos = np.cos(rz)
    rotation_T = np.zeros((boxes.shape[0], 3, 3), dtype=np.float32)
    rotation_T[:, 0, 0] = cos
    rotation_T[:, 0, 1] = sin
    rotation_T[:, 1, 0] = -sin
    rotation_T[:, 1, 1] = cos
    rotation_T[:, 2, 2] = 1.0

    transform = boxes[:, :3].reshape((boxes.shape[0], 1, 3))

    corners = np.matmul(corners_init, rotation_T) + transform

    return corners


def show_points_with_boxes(points, boxes=None, color_dim=3):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='points with boxes', width=1920, height=1080)

    pointcloud = o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(points[:, :3])
    cmap = plt.get_cmap('jet')
    norm = plt.Normalize(vmin=points[:, color_dim].min(), vmax=points[:, 3].max())
    colors = cmap(norm(points[:, color_dim]))  # RGBA
    pointcloud.colors = o3d.utility.Vector3dVector(colors[:, :3])
    vis.add_geometry(pointcloud)

    if boxes is not None:
        for i in range(boxes.shape[0]):
            bbox = o3d.geometry.OrientedBoundingBox()
            bbox.center = boxes[i, :3]
            bbox.extent = boxes[i, 3:6]
            rot = o3d.geometry.OrientedBoundingBox.get_rotation_matrix_from_xyz((0, 0, boxes[i, 6]))
            bbox.rotate(rot, bbox.center)
            bbox.color = (0, 0, 0)
            vis.add_geometry(bbox)

    vis.get_render_option().background_color = np.asarray([1, 1, 1])
    vis.get_render_option().point_size = 2
    vis.get_render_option().show_coordinate_frame = True
    vis.run()
    vis.destroy_window()


def main():
    process(
        root_data=ROOT_FlexRadar_label,
        root_output=os.path.join(ROOT_Dataset, 'Det3d'),
        with_label=True,
        mode='mode2')

    process(
        root_data=ROOT_FlexRadar,
        root_output=os.path.join(ROOT_Dataset, 'Pretrain'),
        with_label=False,
        mode='mode2')


if __name__ == '__main__':
    main()
