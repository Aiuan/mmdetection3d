import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union, no_type_check
from collections import OrderedDict
import shutil
import math
import warnings
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import mmengine
from mmengine.model import BaseModel, BaseModule, ModuleList, ModuleDict, constant_init, xavier_init
from mmengine.optim import OptimWrapper, CosineAnnealingLR, CosineAnnealingMomentum
from mmengine.utils import deprecated_api_warning
from mmcv.cnn.bricks.transformer import FFN
from mmcv.ops import MultiScaleDeformableAttention
from mmdet.models.layers import LearnedPositionalEncoding
from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor
from mmdet3d.models.voxel_encoders import HardSimpleVFE
from mmdet3d.models.middle_encoders import SparseEncoder
from mmdet3d.models.layers import make_sparse_convmodule
from mmdet3d.models.backbones import SECOND
from mmdet3d.models.necks import SECONDFPN

from crip.dataset import PretrainDataset
from crip.utils import recursive_to, Logger
from crip.eval import RetrievalEvaluator

# Configuration
root_output = './work_dirs/pretrain'
root_dataset = '/mnt/HotDisk/personal_data/aify/data_CRLP/Det3d'
period = 10
ckpt_path_lidar = './work_dirs/second_lidar_pcd_3class/20251209_191432/epoch_100.pth'

class Model(BaseModel):
    def __init__(self):
        super().__init__()

        self.radar_encoder = RadarEncoder()
        self.lidar_encoder = LidarEncoder()
        self.radar_proj = BEVEmbedding(512, 256)
        self.lidar_proj = BEVEmbedding(512, 256)

        self.use_queue = True
        self.queues_size = 1024
        if self.use_queue:
            self.radar_queue = MemoryBank(256, K=self.queues_size, device='cuda')
            self.lidar_queue = MemoryBank(256, K=self.queues_size, device='cuda')
        else:
            self.radar_queue = None
            self.lidar_queue = None

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, batch_data):
        data_real = batch_data['data_real']
        data_imag = batch_data['data_imag']
        lidar2radar = batch_data['lidar2radar']
        radar_meta = batch_data['radar_meta']
        radar_feats = self.radar_encoder(data_real, data_imag, lidar2radar, radar_meta)

        points = batch_data['points']
        lidar_feats = self.lidar_encoder(points)

        radar_embedding = self.radar_proj(radar_feats)  # (B, D)
        lidar_embedding = self.lidar_proj(lidar_feats)

        return radar_embedding, lidar_embedding

    def loss(self, batch_data):
        radar_embedding, lidar_embedding = self.forward(batch_data)

        scale = self.logit_scale.exp()
        logits = scale * (radar_embedding @ lidar_embedding.t())  # (B, B)

        B = logits.shape[0]
        device = logits.device
        if self.use_queue:
            # queued negatives for lidar (for radar->lidar) and for radar (for lidar->radar)
            lidar_neg = self.lidar_queue.get().to(device)  # (K, D)
            radar_neg = self.radar_queue.get().to(device)
            # ensure normalized
            # radar -> [B positives | K negatives]
            logits_r2l_pos = logits  # (B, B)
            logits_r2l_neg = scale * (radar_embedding @ lidar_neg.t())  # (B, K)
            logits_r2l = torch.cat([logits_r2l_pos, logits_r2l_neg], dim=1)  # (B, B+K)

            # lidar -> radar
            logits_l2r_pos = logits.t()  # (B, B)
            logits_l2r_neg = scale * (lidar_embedding @ radar_neg.t())  # (B, K)
            logits_l2r = torch.cat([logits_l2r_pos, logits_l2r_neg], dim=1)  # (B, B+K)

            # labels: positive index is at position 0..B-1, but after concat positives occupy [0..B-1]
            labels = torch.arange(B, device=device)
            loss_r2l = F.cross_entropy(logits_r2l, labels)
            loss_l2r = F.cross_entropy(logits_l2r, labels)
        else:
            labels = torch.arange(B, device=device)
            loss_r2l = F.cross_entropy(logits, labels)
            loss_l2r = F.cross_entropy(logits.t(), labels)

        parsed_losses = (loss_r2l + loss_l2r) / 2.0

        log_vars = OrderedDict()
        log_vars['loss'] = parsed_losses
        log_vars['loss_r2l'] = loss_r2l
        log_vars['loss_l2r'] = loss_l2r

        return parsed_losses, log_vars, radar_embedding, lidar_embedding

    @torch.no_grad()
    def update_queues(self, emb_r, emb_l):
        """Enqueue current batch embeddings into queues (detached and moved to queue device)."""
        if not self.use_queue:
            return
        self.radar_queue.enqueue(emb_r.detach())
        self.lidar_queue.enqueue(emb_l.detach())


class MemoryBank:
    """A simple FIFO queue for embeddings stored on device (cpu or gpu).
       Stores normalized embeddings (float32).
    """

    def __init__(self, dim, K, device):
        self.K = K
        self.dim = dim
        self.device = device
        self.ptr = 0
        # initialize with random vectors (or zeros)
        self.bank = torch.randn(K, dim, device=device)
        self.bank = F.normalize(self.bank, dim=1)

    @torch.no_grad()
    def enqueue(self, embeds):
        # embeds: (m, dim)
        m = embeds.shape[0]
        if m >= self.K:
            # keep last K
            self.bank = embeds[-self.K:].detach().to(self.device).clone()
            self.ptr = 0
            return
        end = (self.ptr + m) % self.K
        if self.ptr + m <= self.K:
            self.bank[self.ptr:self.ptr + m] = embeds.detach().to(self.device).clone()
        else:
            # wrap-around
            first = self.K - self.ptr
            self.bank[self.ptr:] = embeds[:first].detach().to(self.device).clone()
            self.bank[:end] = embeds[first:].detach().to(self.device).clone()
        self.ptr = end

    def get(self):
        return self.bank


class BEVEmbedding(BaseModule):
    def __init__(self, in_dim, embed_dim):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_dim, embed_dim, 3, 2, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 2, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x):  # x: (B,C,H,W)
        B = x.shape[0]
        x = self.down(x)  # (B,D,H2,W2)
        x = x.flatten(2).transpose(1, 2)  # (B,N,D)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B,1+N,D)

        x = self.transformer(x)
        embed = F.normalize(x[:, 0], dim=-1)  # (B,D)
        return embed


class RadarEncoder(BaseModule):
    def __init__(self):
        super().__init__()

        self.num_head = 4
        self.num_fixed = 1
        self.num_learnable = self.num_head - self.num_fixed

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
                elevation_size=self.elevation_size
            )
            for _ in range(self.num_head)
        ])

        if self.num_fixed > 0:
            for i in range(self.num_fixed):
                for param in self.fourier_blocks[i].parameters():
                    param.requires_grad = False

        self.embed_dim = 512
        self.bev_h = 64
        self.bev_w = 128
        self.transform_layer = RadarPerceptionTransformer(
            bev_h=self.bev_h,
            bev_w=self.bev_w,
            embed_dim=self.embed_dim,
            num_layers=3,
            pc_range=[-51.2, 0, -5.0, 51.2, 51.2, 1.4],
            num_points_in_pillar=4,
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

        mh_feats = []
        for i in range(self.num_head):
            feat = self.fourier_blocks[i](data_real, data_imag)
            mh_feats.append(feat)

        mh_feats = torch.stack(mh_feats, dim=1)  # (B, num_head, R, D, A, E)
        mh_feats = mh_feats.permute(0, 1, 3, 5, 4, 2)  # (B, num_head, D, E, A, R)
        mh_feats = mh_feats.flatten(start_dim=1, end_dim=2)  # (B, num_head * D, E, A, R)

        # extract bev features
        feats = self.transform_layer(mh_feats, lidar2radar, radar_meta)  # (B, H*W, C)
        feats = feats.permute(0, 2, 1)  # (B, C, H*W)
        feats = feats.view(feats.shape[0], self.embed_dim, self.bev_h, self.bev_w)  # (B, C, H, W)

        return feats


class WindowLayer(BaseModule):
    def __init__(self, window_length):
        super().__init__()
        self.window_length = window_length

        hanning_window = torch.hann_window(self.window_length + 2)[1:-1]
        self.window = nn.Parameter(hanning_window)  # (window_length,)

    def forward(self, data_real, data_imag, dim):
        shape = [1] * data_real.dim()
        shape[dim] = self.window_length
        window = self.window.view(shape)

        data_real = data_real * window
        data_imag = data_imag * window

        return data_real, data_imag


class FourierLayer(BaseModule):
    def __init__(self, signal_size, fourier_size=None):
        super().__init__()
        self.signal_size = signal_size
        self.fourier_size = fourier_size if fourier_size is not None else signal_size

        n = torch.arange(self.signal_size, dtype=torch.float32)
        k = torch.arange(self.fourier_size, dtype=torch.float32)

        # cos(2*pi*k*n / N)
        weight_real = torch.cos(2 * np.pi * k[None, :] * n[:, None] / self.signal_size)
        # -sin(2*pi*k*n / N)
        weight_imag = -torch.sin(2 * np.pi * k[None, :] * n[:, None] / self.signal_size)

        self.kernel_real = nn.Parameter(weight_real)  # (signal_size, fourier_size)
        self.kernel_imag = nn.Parameter(weight_imag)  # (signal_size, fourier_size)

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
    def __init__(self, range_size, doppler_size, rx_size, tx_size, azimuth_size, elevation_size):
        super().__init__()

        self.range_size = range_size
        self.doppler_size = doppler_size
        self.rx_size = rx_size
        self.tx_size = tx_size
        self.azimuth_size = azimuth_size
        self.elevation_size = elevation_size

        virtual_array_infos = calculate_TIRadar_antenna_array()
        for key, value in virtual_array_infos.items():
            value = torch.from_numpy(value)
            self.register_buffer(key, value)

        self.range_window_layer = WindowLayer(window_length=range_size)

        self.range_fourier_layer = FourierLayer(signal_size=range_size)

        self.doppler_fourier_layer = FourierLayer(signal_size=doppler_size)

        self.azimuth_fourier_layer = FourierLayer(signal_size=azimuth_size)

        self.elevation_fourier_layer = FourierLayer(signal_size=elevation_size)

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

        data_real_new = torch.zeros((batch_size, range_size, doppler_size, azimuth_size, elevation_size), device=device, dtype=data_real.dtype)
        data_imag_new = torch.zeros((batch_size, range_size, doppler_size, azimuth_size, elevation_size), device=device, dtype=data_imag.dtype)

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
        # (B, R, D, Rx, Tx)

        data_real, data_imag = self.range_window_layer(data_real, data_imag, dim=1)

        data_real, data_imag = self.range_fourier_layer(data_real, data_imag, dim=1)

        data_real, data_imag = self.doppler_fourier_layer(data_real, data_imag, dim=2)

        data_real, data_imag = self.tdm_mimo_correction(data_real, data_imag)

        data_real, data_imag = self.space_mapping(data_real, data_imag)

        data_real, data_imag = self.azimuth_fourier_layer(data_real, data_imag, dim=3)

        data_real, data_imag = self.elevation_fourier_layer(data_real, data_imag, dim=4)

        data = torch.sqrt(data_real ** 2 + data_imag ** 2)  # (B, R, D, A, E)

        return data


class RadarPerceptionTransformer(BaseModule):
    def __init__(self, bev_h, bev_w, embed_dim, num_layers, pc_range, num_points_in_pillar,
                 range_size, azimuth_size, elevation_size, return_intermediate=False):
        super().__init__()

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.embed_dim = embed_dim

        self.bev_embedding = nn.Embedding(self.bev_h * self.bev_w, self.embed_dim)
        self.positional_encoding = LearnedPositionalEncoding(
            num_feats=self.embed_dim // 2, row_num_embed=self.bev_h, col_num_embed=self.bev_w)

        # RadarBEVFormerEncoder
        self.pc_range = pc_range
        self.num_points_in_pillar = num_points_in_pillar
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate

        self.layers = ModuleList()
        for i in range(num_layers):
            layer = ModuleDict()
            layer['self_attn'] = MultiScaleDeformableAttention(
                embed_dims=embed_dim,
                num_heads=8,
                num_levels=1,
                num_points=num_points_in_pillar,
                dropout=0.1,
                batch_first=True)
            layer['norm1'] = nn.LayerNorm(self.embed_dim)
            layer['cross_attn'] = CustomCrossAttention(
                embed_dims=embed_dim,
                dropout=0.1,
                batch_first=True)
            layer['norm2'] = nn.LayerNorm(self.embed_dim)
            layer['ffn'] = FFN(
                embed_dims=self.embed_dim,
                feedforward_channels=self.embed_dim * 2,
                ffn_drop=0.1
            )
            layer['norm3'] = nn.LayerNorm(self.embed_dim)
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

    def radar_points_normalize(self, radar_points, radar_meta):
        batch_size = radar_points.shape[0]
        device = radar_points.device
        dtype = radar_points.dtype

        radar_points_spherical = self.cartesian2spherical(radar_points)

        range_max = []
        azimuth_min = []
        azimuth_max = []
        elevation_min = []
        elevation_max = []
        TI_Cascade_Antenna_DesignFreq_GHz = 76.8
        for meta in radar_meta:
            range_max.append(meta['range_max_m'])
            doa_unitDis = 0.5 * meta['freq_center_GHz'] / TI_Cascade_Antenna_DesignFreq_GHz
            azimuth_min.append(np.arcsin(-1 / 2 / doa_unitDis) / np.pi * 180)
            azimuth_max.append(np.arcsin((1 / 2 - 1 / self.azimuth_size) / doa_unitDis) / np.pi * 180)
            elevation_min.append(np.arcsin(-1 / 2 / doa_unitDis) / np.pi * 180)
            elevation_max.append(np.arcsin((1 / 2 - 1 / self.elevation_size) / doa_unitDis) / np.pi * 180)
        range_max = torch.tensor(range_max, device=device, dtype=dtype)
        azimuth_min = torch.tensor(azimuth_min, device=device, dtype=dtype)
        azimuth_max = torch.tensor(azimuth_max, device=device, dtype=dtype)
        elevation_min = torch.tensor(elevation_min, device=device, dtype=dtype)
        elevation_max = torch.tensor(elevation_max, device=device, dtype=dtype)

        range_normalized = radar_points_spherical[..., 0] / range_max.view(batch_size, 1, 1)
        azimuth_normalized = (radar_points_spherical[..., 1] - azimuth_min.view(batch_size, 1, 1)) / \
                             (azimuth_max.view(batch_size, 1, 1) - azimuth_min.view(batch_size, 1, 1))
        elevation_normalized = (radar_points_spherical[..., 2] - elevation_min.view(batch_size, 1, 1)) / \
                               (elevation_max.view(batch_size, 1, 1) - elevation_min.view(batch_size, 1, 1))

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

    def forward(self, mh_feats, lidar2radar, radar_meta):
        bs = mh_feats.shape[0]
        device = mh_feats.device
        dtype = mh_feats.dtype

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
                key=mh_feats,
                value=mh_feats,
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
    def __init__(self,
                 embed_dims=512,
                 dropout=0.1,
                 batch_first=True):
        super().__init__()

        self.embed_dims = embed_dims
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        self.deformable_attention = MultiScaleDeformableAttention3D(
            embed_dims=embed_dims,
            num_heads=8,
            num_levels=1,
            num_points=8,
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
                 embed_dims: int = 256,
                 num_heads: int = 8,
                 num_levels: int = 4,
                 num_points: int = 4,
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


class LidarEncoder(BaseModule):
    def __init__(self):
        super().__init__()

        self.data_preprocessor = Det3DDataPreprocessor(
            voxel=True,
            voxel_layer=dict(
                max_num_points=5,
                point_cloud_range=[-51.2, 0, -5.0, 51.2, 51.2, 1.4],
                voxel_size=[0.1, 0.1, 0.2],
                max_voxels=(40000, 40000)
            ),
        )
        self.voxel_encoder = HardSimpleVFE(num_features=4)
        self.middle_encoder = CustomSparseEncoder(
            in_channels=4,
            sparse_shape=[32, 512, 1024],
            order=('conv', 'norm', 'act'),
            encoder_paddings=((1,), (1, 1, 1), (1, 1, 1), (1, 1, 1)),
            output_channels=128
        )
        self.backbone = SECOND(
            in_channels=256,
            layer_nums=[5, 5],
            layer_strides=[1, 2],
            out_channels=[128, 256]
        )
        self.neck = SECONDFPN(
            in_channels=[128, 256],
            upsample_strides=[1, 2],
            out_channels=[256, 256]
        )

    def forward(self, points):
        voxel_dict = self.data_preprocessor({
            'inputs': {'points': points}
        })['inputs']['voxels']

        voxel_features = self.voxel_encoder(voxel_dict['voxels'], voxel_dict['num_points'], voxel_dict['coors'])

        batch_size = voxel_dict['coors'][-1, 0].item() + 1
        feats = self.middle_encoder(voxel_features, voxel_dict['coors'], batch_size)

        feats = self.backbone(feats)

        feats = self.neck(feats)

        return feats[0]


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
    dataset_train = PretrainDataset(
        root=root_dataset,
        split='train')

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=dataset_train.collate_batch)

    dataset_val = PretrainDataset(
        root=root_dataset,
        split='val')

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

    # load ckpt and freeze lidar encoder
    ckpt = torch.load(ckpt_path_lidar)
    load_state = model.lidar_encoder.load_state_dict(ckpt, strict=False)
    if load_state.missing_keys:
        print(f"Missing keys (model has but ckpt does not have): {load_state.missing_keys}")
    if load_state.unexpected_keys:
        print(f"Unexpected keys (ckpt has but model does not have): {load_state.unexpected_keys}")
    for param in model.lidar_encoder.parameters():
        param.requires_grad = False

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
    evaluator = RetrievalEvaluator()

    for epoch in range(epoch_total):
        # training
        model.train()
        for step, batch_data in enumerate(dataloader_train):
            batch_data = recursive_to(batch_data, device)
            parsed_losses, log_vars, radar_embedding, lidar_embedding = model.loss(batch_data)

            cur_lr = optim_wrapper.param_groups[0]['lr']
            logger.log_scalar('lr', cur_lr, step + 1 + epoch * len(dataloader_train))
            msg = f'Train: epoch={epoch + 1}, step={step + 1}, lr={cur_lr}'
            for key, value in log_vars.items():
                logger.log_scalar(f'train/{key}', value.item(), step + 1 + epoch * len(dataloader_train))
                msg += f', {key}={value.item()}'
            logger.log_string(msg)

            optim_wrapper.update_params(parsed_losses)

            # update queue
            model.update_queues(radar_embedding, lidar_embedding)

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
                    radar_embedding, lidar_embedding = model(batch_data)

                    evaluator.process(
                        sample_idxs=batch_data['idx'],
                        radar_embedding=radar_embedding,
                        lidar_embedding=lidar_embedding
                    )

                metrics_list = evaluator.evaluate()
                for metrics in metrics_list:
                    for key, value in metrics.items():
                        logger.log_scalar(f'eval/{key}', value.item(), epoch + 1)
                        msg += f', {key}={value.item()}'
                logger.log_string(msg)

            # save model
            torch.save(model.radar_encoder.state_dict(), os.path.join(work_dir, f'epoch_{epoch + 1}.pth'))


if __name__ == '__main__':
    main()
