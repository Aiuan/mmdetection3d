import os
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import logging


def recursive_to(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: recursive_to(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [recursive_to(v, device) for v in data]
    else:
        return data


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


class Logger(object):
    def __init__(self, work_dir):
        self.work_dir = work_dir

        self.tensorboard_logger = SummaryWriter(work_dir)

        self.logging_logger = logging.getLogger()
        self.logging_logger.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(
            logging.Formatter("[%(asctime)s - %(levelname)s] %(message)s", datefmt='%Y-%m-%d %H:%M:%S'))
        self.logging_logger.addHandler(console_handler)

        file_handler = logging.FileHandler(os.path.join(self.work_dir, 'log'))
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("[%(asctime)s - %(levelname)s] %(message)s", datefmt='%Y-%m-%d %H:%M:%S'))
        self.logging_logger.addHandler(file_handler)

    def __del__(self):
        self.tensorboard_logger.close()

    def log_string(self, msg, level=None):
        if level == 'debug':
            self.logging_logger.debug(msg)
        elif level == 'info':
            self.logging_logger.info(msg)
        elif level == 'warning':
            self.logging_logger.warning(msg)
        elif level == 'error':
            self.logging_logger.error(msg)
        elif level == 'critical':
            self.logging_logger.critical(msg)
        else:
            self.logging_logger.info(msg)

    def log_scalar(self, tag, value, step):
        self.tensorboard_logger.add_scalar(tag, value, step)
