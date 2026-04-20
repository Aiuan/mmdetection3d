import os
import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    POINT_CLOUD_RANGE = [-51.2, 0, -5.0, 51.2, 51.2, 1.4]  # x_min, y_min, z_min, x_max, y_max, z_max

    def __init__(self, root, split):
        super().__init__()

        self.root = root

        self.split = split

        with open(os.path.join(self.root, f'{self.split}.txt'), 'r') as f:
            lines = f.readlines()
            self.data_infos = [line.strip() for line in lines]

        self.summary_info()

    def summary_info(self):
        print(f'Dataset Root: {self.root}')
        print(f'Dataset Split: {self.split}')
        print(f'Number Of Samples: {self.__len__()}')

    def __len__(self):
        return len(self.data_infos)

    @staticmethod
    def load_rawdata(path: str) -> dict:
        data = np.load(path, allow_pickle=True)
        return {
            'data_imag': data['data_imag'],
            'data_real': data['data_real'],
            'mode_infos': data['mode_infos'][()]
        }

    @staticmethod
    def load_calibmat(path: str) -> dict:
        data = scipy.io.loadmat(path)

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

        return {
            'calibResult': calibResult,
            'params': params
        }

    @staticmethod
    def calibrate_rawdata(rawdata, calibmat):
        adc_sample_rate = rawdata['mode_infos']['digOutSampleRate_ksps'] * 1e3
        chirp_slope = rawdata['mode_infos']['freqSlopeConst_MHz_usec'] * 1e6 / 1e-6
        num_sample = rawdata['mode_infos']['numAdcSamples']
        num_loop = rawdata['mode_infos']['numLoops']

        range_mat = calibmat['calibResult']['RangeMat']
        fs_calib = calibmat['params']['Sampling_Rate_sps']
        slope_calib = calibmat['params']['Slope_MHzperus'] * 1e6 / 1e-6
        calibration_interp = 5
        peak_val_mat = calibmat['calibResult']['PeakValMat']
        phase_calib_only = 1

        tx_id_transfer_order = np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
        tx_id_ref = tx_id_transfer_order[0]

        # construct the frequency compensation matrix
        freq_calib = 2 * np.pi * (
                (range_mat[tx_id_transfer_order, :] - range_mat[tx_id_ref, 0])
                * fs_calib / adc_sample_rate * chirp_slope / slope_calib
        ) / (num_sample * calibration_interp)
        correction_vec = np.exp(
            1j * np.arange(num_sample).reshape((-1, 1, 1)) * np.expand_dims(freq_calib.T, axis=0)
        ).conj()
        freq_correction_mat = np.expand_dims(correction_vec, axis=1)

        # construct the phase compensation matrix
        phase_calib = peak_val_mat[tx_id_ref, 0] / peak_val_mat[tx_id_transfer_order, :]
        # remove amplitude calibration
        if phase_calib_only == 1:
            phase_calib = phase_calib / np.abs(phase_calib)
        phase_correction_mat = np.expand_dims(np.expand_dims(phase_calib.T, axis=0), axis=0)

        data_raw = rawdata['data_real'] + 1j * rawdata['data_imag']
        data_calib = data_raw * freq_correction_mat * phase_correction_mat

        data_real = np.real(data_calib).astype(np.float32)
        data_imag = np.imag(data_calib).astype(np.float32)

        return data_real, data_imag

    def _load_radar_data(self, name):
        rawdata_path = os.path.join(self.root, 'radar_rawdata', f'{name}.adcdata.npz')
        rawdata = self.load_rawdata(rawdata_path)

        calibmat_path = os.path.join(self.root, 'radar_calibmat', f'{name}.mat')
        calibmat = self.load_calibmat(calibmat_path)

        data_real, data_imag = self.calibrate_rawdata(rawdata, calibmat)

        radar_meta = rawdata['mode_infos']
        TI_Cascade_Antenna_DesignFreq_GHz = 76.8
        doa_unitDis = 0.5 * radar_meta['freq_center_GHz'] / TI_Cascade_Antenna_DesignFreq_GHz
        radar_meta.update({
            'TI_Cascade_Antenna_DesignFreq_GHz': TI_Cascade_Antenna_DesignFreq_GHz,
            'doa_unitDis': doa_unitDis
        })

        return {
            'data_real': data_real,
            'data_imag': data_imag,
            'radar_meta': radar_meta
        }

    @staticmethod
    def filter_points(points, point_cloud_range):
        mask_x = np.logical_and(points[:, 0] >= point_cloud_range[0], points[:, 0] <= point_cloud_range[3])
        mask_y = np.logical_and(points[:, 1] >= point_cloud_range[1], points[:, 1] <= point_cloud_range[4])
        mask_z = np.logical_and(points[:, 2] >= point_cloud_range[2], points[:, 2] <= point_cloud_range[5])
        mask = mask_x & mask_y & mask_z
        return points[mask], mask

    def _load_lidar_data(self, name):
        pcd_path = os.path.join(self.root, 'lidar_pcd', f'{name}.bin')
        points = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 4)  # x, y, z, intensity

        # normalize intensity to [0, 1]
        points[:, 3] = points[:, 3] / 255.0

        # filter out-of-range points
        points, _ = self.filter_points(points, self.POINT_CLOUD_RANGE)

        return {
            'points': points
        }

    def _load_calib_data(self, name):
        calib_path = os.path.join(self.root, 'calib', f'{name}.npy')
        lidar2radar = np.load(calib_path)

        return {
            'lidar2radar': lidar2radar
        }

    def __getitem__(self, idx):
        radar_data = self._load_radar_data(self.data_infos[idx])
        lidar_data = self._load_lidar_data(self.data_infos[idx])
        calib_data = self._load_calib_data(self.data_infos[idx])

        sample_data = {
            'idx': idx,
            'data_real': radar_data['data_real'],
            'data_imag': radar_data['data_imag'],
            'radar_meta': radar_data['radar_meta'],
            'points': lidar_data['points'],
            'lidar2radar': calib_data['lidar2radar']
        }

        return sample_data

    def collate_batch(self, batch_list):
        batch_data = {}
        batch_data['idx'] = torch.tensor([item['idx'] for item in batch_list], dtype=torch.int64)
        batch_data['data_real'] = torch.stack([torch.from_numpy(item['data_real']) for item in batch_list])
        batch_data['data_imag'] = torch.stack([torch.from_numpy(item['data_imag']) for item in batch_list])
        batch_data['radar_meta'] = [item['radar_meta'] for item in batch_list]
        batch_data['points'] = [torch.from_numpy(item['points']) for item in batch_list]
        batch_data['lidar2radar'] = torch.stack([torch.from_numpy(item['lidar2radar']) for item in batch_list])

        return batch_data


class Det3dDataset(PretrainDataset):
    CLASS_NAMES = ['car', 'bus', 'truck', 'special_vehicle', 'pedestrian',
                   'motorcyclist', 'motorcycle', 'cyclist', 'cycle', 'tricyclist', 'tricycle']

    def __init__(self, root, split, input_modality, class_names=None, class_name_mapping=None):
        super(PretrainDataset).__init__()

        self.root = root

        self.split = split

        with open(os.path.join(self.root, f'{self.split}.txt'), 'r') as f:
            lines = f.readlines()
            self.data_infos = [line.strip() for line in lines]

        assert input_modality in ['lidar_pcd', 'radar_pcd', 'radar_rawdata']
        self.input_modality = input_modality

        self.class_names = class_names if class_names is not None else self.CLASS_NAMES
        self.class2label = {class_name: i for i, class_name in enumerate(self.class_names)}
        self.label2class = {i: class_name for i, class_name in enumerate(self.class_names)}

        self.class_name_mapping = class_name_mapping
        self.label_mapping = None
        if self.class_name_mapping is not None:
            self.label_mapping = dict()
            for src_class, dst_class in self.class_name_mapping.items():
                src_label = self.CLASS_NAMES.index(src_class)
                dst_label = self.class2label[dst_class]
                self.label_mapping[src_label] = dst_label

        data_infos_valid = []
        num_instances_per_class = np.zeros(len(self.class_names), dtype=np.int64)
        zlwh_per_class = np.zeros((len(self.class_names), 4), dtype=np.float32)
        for name in self.data_infos:
            # update data_infos based on available labels
            label_data = self._load_label_data(name)
            gt_labels = label_data['gt_labels']
            if len(gt_labels) > 0:
                data_infos_valid.append(name)

            # record number of instance for each class
            count = np.bincount(gt_labels, minlength=len(self.class_names))
            num_instances_per_class += count

            # record average of z, l, w, h for each class
            gt_boxes = label_data['gt_boxes']
            for label in range(len(self.class_names)):
                mask = gt_labels == label
                zlwh_per_class[label] += np.sum(gt_boxes[mask], axis=0)[2:6]
        zlwh_per_class /= num_instances_per_class[:, None]
        self.data_infos = data_infos_valid
        self.num_instances_per_class = num_instances_per_class
        self.zlwh_per_class = zlwh_per_class

        self.summary_info()

    def summary_info(self):
        print(f'Dataset Root: {self.root}')
        print(f'Dataset Split: {self.split}')
        print(f'Input Modality: {self.input_modality}')
        print(f'Number Of Samples: {self.__len__()}')
        print(f'Class Names: {self.class_names}')
        print('Number of Instances per Class:')
        for i, class_name in enumerate(self.class_names):
            print(f'  {class_name}: {self.num_instances_per_class[i]}')
        print('[Z, Length, Width, Height] of Instances per Class')
        for i, class_name in enumerate(self.class_names):
            print(f'  {class_name}: {self.zlwh_per_class[i, 0]:.2f}, {self.zlwh_per_class[i, 1]:.2f}, '
                  f'{self.zlwh_per_class[i, 2]:.2f}, {self.zlwh_per_class[i, 3]:.2f}')

    @staticmethod
    def filter_boxes(boxes, point_cloud_range):
        corners = Det3dDataset.boxes2corners(boxes)  # (N, 8, 3)
        mask = np.logical_and(
            corners >= np.array(point_cloud_range[0:3], dtype=np.float32).reshape((1, 1, 3)),
            corners <= np.array(point_cloud_range[3:6], dtype=np.float32).reshape((1, 1, 3))
        )
        mask = np.all(mask, axis=2).any(axis=1)  # (N,)
        return boxes[mask], mask

    @staticmethod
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

    def _load_label_data(self, name):
        label_path = os.path.join(self.root, 'label', f'{name}.npz')
        label = np.load(label_path)

        # map labels if needed
        gt_labels = label['gt_labels']
        if self.label_mapping is not None:
            for src_label, dst_label in self.label_mapping.items():
                gt_labels[gt_labels == src_label] = dst_label
        # filter out unwanted classes
        mask_labels = np.isin(gt_labels, list(self.class2label.values()))

        # filter out-of-range boxes
        gt_boxes = label['gt_boxes']
        gt_boxes, mask_boxes = self.filter_boxes(gt_boxes, self.POINT_CLOUD_RANGE)

        mask = mask_labels & mask_boxes

        gt_boxes[:, 2] -= gt_boxes[:, 5] / 2  # move gravity_center to bottom_center

        return {
            'gt_labels': gt_labels[mask],
            'gt_boxes': gt_boxes,
            'occluded': label['occluded'][mask],
            'truncated': label['truncated'][mask],
            'motion': label['motion'][mask]
        }

    @staticmethod
    def points_transform(points, extrinsic):
        xyz = points[:, :3]
        one = np.ones_like(xyz[:, :1])
        xyz1 = np.concatenate((xyz, one), axis=1)
        xyz1_new = np.matmul(xyz1, extrinsic.T)

        points_transformed = np.concatenate((xyz1_new[:, :3], points[:, 3:]), axis=1)
        return points_transformed

    def _load_radar_pcd_data(self, name):
        pcd_path = os.path.join(self.root, 'radar_pcd', f'{name}.bin')
        points = np.fromfile(pcd_path, dtype=np.float32).reshape(-1, 5)  # x, y, z, doppler, snr

        lidar2radar = self._load_calib_data(name)['lidar2radar']
        radar2lidar = np.linalg.inv(lidar2radar)
        points = self.points_transform(points, radar2lidar)

        # filter out-of-range points
        points, _ = self.filter_points(points, self.POINT_CLOUD_RANGE)

        return {
            'points': points
        }

    def __getitem__(self, idx):
        sample_data = {
            'idx': idx
        }

        if self.input_modality == 'lidar_pcd':
            lidar_data = self._load_lidar_data(self.data_infos[idx])
            sample_data['points'] = lidar_data['points']
        elif self.input_modality == 'radar_pcd':
            radar_pcd_data = self._load_radar_pcd_data(self.data_infos[idx])
            sample_data['points'] = radar_pcd_data['points']
        elif self.input_modality == 'radar_rawdata':
            radar_data = self._load_radar_data(self.data_infos[idx])
            sample_data['data_real'] = radar_data['data_real']
            sample_data['data_imag'] = radar_data['data_imag']
            sample_data['radar_meta'] = radar_data['radar_meta']

            calib_data = self._load_calib_data(self.data_infos[idx])
            sample_data['lidar2radar'] = calib_data['lidar2radar']
        else:
            raise ValueError(f'Unsupported input modality: {self.input_modality}')

        label_data = self._load_label_data(self.data_infos[idx])
        sample_data.update(label_data)

        return sample_data

    def collate_batch(self, batch_list):
        batch_data = {}
        batch_data['idx'] = torch.tensor([item['idx'] for item in batch_list], dtype=torch.int64)

        if self.input_modality in ['lidar_pcd', 'radar_pcd']:
            batch_data['points'] = [torch.from_numpy(item['points']) for item in batch_list]
        elif self.input_modality == 'radar_rawdata':
            batch_data['data_real'] = torch.stack([torch.from_numpy(item['data_real']) for item in batch_list])
            batch_data['data_imag'] = torch.stack([torch.from_numpy(item['data_imag']) for item in batch_list])
            batch_data['radar_meta'] = [item['radar_meta'] for item in batch_list]
            batch_data['lidar2radar'] = torch.stack([torch.from_numpy(item['lidar2radar']) for item in batch_list])

        batch_data['gt_boxes'] = [torch.from_numpy(item['gt_boxes']) for item in batch_list]
        batch_data['gt_labels'] = [torch.from_numpy(item['gt_labels']) for item in batch_list]
        batch_data['occluded'] = [torch.from_numpy(item['occluded']) for item in batch_list]
        batch_data['truncated'] = [torch.from_numpy(item['truncated']) for item in batch_list]
        batch_data['motion'] = [torch.from_numpy(item['motion']) for item in batch_list]

        return batch_data
