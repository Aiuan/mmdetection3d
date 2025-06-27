import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import mmcv
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log
from mmdet3d.registry import METRICS


@METRICS.register_module()
class DepthMetric(BaseMetric):
    def __init__(self,
                 prefix: Optional[str] = None,
                 collect_device: str = 'cpu',
                 save_dir: Optional[str] = None,
                 backend_args: Optional[dict] = None) -> None:
        self.default_prefix = 'Vod_depth metric'
        super(DepthMetric, self).__init__(
            collect_device=collect_device, prefix=prefix)
        self.save_dir = save_dir
        self.backend_args = backend_args

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions. The processed
        results should be stored in ``self.results``, which will be used to
        compute the metrics when all batches have been processed.

        Args:
            data_batch (Any): A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from
                the model.
        """

        for data_sample in data_samples:
            result = dict()

            sample_idx = data_sample['sample_idx']

            pred_depth = data_sample['pred_depth']['depth']
            gt_depth = data_sample['gt_depth']['depth']

            # depadding
            if 'padding' in data_sample:
                pad_left, pad_top, pad_right, pad_bottom = data_sample['padding']
                height, width = pred_depth.shape[-2:]
                pred_depth = pred_depth[:, pad_top:height - pad_bottom, pad_left:width - pad_right]
                gt_depth = gt_depth[:, pad_top:height - pad_bottom, pad_left:width - pad_right]

            mask_valid = (gt_depth > 0)
            num_valid = mask_valid.sum()

            # calculate mse, mae
            mse = ((pred_depth[mask_valid] - gt_depth[mask_valid]) ** 2).mean()
            mae = (pred_depth[mask_valid] - gt_depth[mask_valid]).abs().mean()

            result['sample_idx'] = sample_idx
            result['num_valid'] = num_valid.item()
            result['mse'] = mse.item()
            result['mae'] = mae.item()

            self.results.append(result)

            if self.save_dir is not None:
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)

                # save pred_depth to file in save_dir
                pred_depth = pred_depth.cpu().numpy()
                pred_depth = np.squeeze(pred_depth, 0)
                pred_depth = np.round(pred_depth)
                mask = pred_depth > np.iinfo(np.uint16).max
                pred_depth[mask] = 0
                pred_depth = pred_depth.astype(np.uint16)

                img_path = data_sample['img_path']
                img_name = os.path.basename(img_path)
                depth_name = img_name.split('.')[0] + '.png'
                depth_path = os.path.join(self.save_dir, depth_name)

                mmcv.imwrite(pred_depth, depth_path)

    def compute_metrics(self, results: List[dict]) -> Dict[str, float]:
        """Compute the metrics from processed results.

        Args:
            results (list): The processed results of each batch.

        Returns:
            dict: The computed metrics. The keys are the names of the metrics,
            and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()

        num_valid = 0
        metric_dict = {
            'MSE': 0.0,
            'MAE': 0.0,
        }
        for result in results:
            num_valid += result['num_valid']
            metric_dict['MSE'] += result['mse'] * result['num_valid']
            metric_dict['MAE'] += result['mae'] * result['num_valid']
        if num_valid > 0:
            metric_dict['MSE'] /= num_valid
            metric_dict['MAE'] /= num_valid

        metric_str = (f'MSE: {metric_dict["MSE"]:.4f}\n'
                      f'MAE: {metric_dict["MAE"]:.4f}')
        print_log(f'Results of Depth:\n' + metric_str, logger=logger)

        return metric_dict
