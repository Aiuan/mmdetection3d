import torch
from mmdet3d.structures import BaseInstance3DBoxes, DepthInstance3DBoxes


class Det3dEvaluator(object):
    def __init__(self, class_names, eval_cfg_list, device=None):
        self.class_names = class_names
        self.class2label = {class_name: i for i, class_name in enumerate(self.class_names)}
        self.label2class = {i: class_name for i, class_name in enumerate(self.class_names)}

        self.eval_cfg_list = eval_cfg_list

        self.device = device

        self.results = []

    def process(self, sample_idxs, gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, **kwargs):
        for i in range(len(sample_idxs)):
            result = dict()
            result['sample_idx'] = sample_idxs[i] if self.device is None else sample_idxs[i].to(self.device)
            result['gt_boxes'] = gt_boxes[i] if self.device is None else gt_boxes[i].to(self.device)
            result['gt_labels'] = gt_labels[i] if self.device is None else gt_labels[i].to(self.device)
            result['pred_boxes'] = pred_boxes[i] if self.device is None else pred_boxes[i].to(self.device)
            result['pred_labels'] = pred_labels[i] if self.device is None else pred_labels[i].to(self.device)
            result['pred_scores'] = pred_scores[i] if self.device is None else pred_scores[i].to(self.device)
            self.results.append(result)

    @staticmethod
    def calculate_AP(gt_boxes, pred_boxes, pred_scores, iou_threshold, method='R40'):
        device = gt_boxes[0].device

        num_gt = sum([len(gt_box) for gt_box in gt_boxes])
        num_pred = sum([len(pred_box) for pred_box in pred_boxes])

        if num_gt == 0 and num_pred == 0:
            return torch.tensor(1.0, dtype=torch.float32, device=device)

        if num_gt == 0 or num_pred == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=device)

        # judge TP, FP
        TPs, FPs = [], []
        for gt_box, pred_box in zip(gt_boxes, pred_boxes):
            TP = torch.zeros((len(pred_box),), dtype=torch.bool, device=device)

            if len(gt_box) > 0 and len(pred_box) > 0:
                iou3d = BaseInstance3DBoxes.overlaps(DepthInstance3DBoxes(gt_box),
                                                     DepthInstance3DBoxes(pred_box))  # (gt, pred)
                max_iou3d, pred_index = iou3d.max(dim=1)  # (gt, )
                pred_index_unique = pred_index[max_iou3d > iou_threshold].unique()
                TP[pred_index_unique] = True

            FP = ~TP

            TPs.append(TP)
            FPs.append(FP)

        merged_TPs = torch.cat(TPs, dim=0)
        merged_FPs = torch.cat(FPs, dim=0)
        merged_pred_scores = torch.cat(pred_scores, dim=0)

        # sorted by scores, from high to low
        sorted_indices = torch.argsort(merged_pred_scores, dim=0, descending=True)
        sorted_TPs = merged_TPs[sorted_indices]
        sorted_FPs = merged_FPs[sorted_indices]
        sorted_pred_scores = merged_pred_scores[sorted_indices]

        # calculate precision and recall
        cumsum_TPs = torch.cumsum(sorted_TPs, dim=0)
        cumsum_FPs = torch.cumsum(sorted_FPs, dim=0)
        precision = cumsum_TPs / (cumsum_TPs + cumsum_FPs)
        recall = cumsum_TPs / num_gt

        # calculate AP
        if method == 'R11':
            recall_samples = torch.linspace(0.0, 1.0, 11, dtype=torch.float32, device=device)
            precision_samples = torch.zeros_like(recall_samples)
            for i in range(len(precision_samples)):
                recall_sample = recall_samples[i]
                mask = recall >= recall_sample
                if mask.sum() > 0:
                    precision_sample = precision[mask].max()
                    precision_samples[i] = precision_sample
            AP = precision_samples.mean()
        elif method == 'R40':
            recall_samples = torch.linspace(1.0 / 40, 1.0, 40, dtype=torch.float32, device=device)
            precision_samples = torch.zeros_like(recall_samples)
            for i in range(len(precision_samples)):
                recall_sample = recall_samples[i]
                mask = recall >= recall_sample
                if mask.sum() > 0:
                    precision_sample = precision[mask].max()
                    precision_samples[i] = precision_sample
            AP = precision_samples.mean()
        elif method == 'R10':
            recall_samples = torch.linspace(1.0 / 10, 1.0, 10, dtype=torch.float32, device=device)
            precision_samples = torch.zeros_like(recall_samples)
            for i in range(len(precision_samples)):
                recall_sample = recall_samples[i]
                mask = recall >= recall_sample
                if mask.sum() > 0:
                    precision_sample = precision[mask].max()
                    precision_samples[i] = precision_sample
            AP = precision_samples.mean()
        elif method == 'Rall':
            # sorted by recall, from low to high
            sorted_indices = torch.argsort(recall, dim=0, descending=False)
            sorted_precision = precision[sorted_indices]
            sorted_recall = recall[sorted_indices]

            adjusted_precision = sorted_precision.clone()
            max_precision = adjusted_precision[-1]
            for i in range(len(adjusted_precision) - 1, -1, -1):
                max_precision = torch.maximum(max_precision, adjusted_precision[i])
                adjusted_precision[i] = max_precision
            adjusted_precision = torch.cat([adjusted_precision[0:1], adjusted_precision], dim=0)
            adjusted_recall = torch.cat([torch.zeros_like(sorted_recall[0:1]), sorted_recall], dim=0)
            AP = torch.trapz(adjusted_precision, adjusted_recall)
        else:
            raise ValueError(f'Invalid method: {method}')

        return AP

    def compute_metrics(self, eval_cfg):
        metrics = dict()
        mAP = 0.0
        ap_method = eval_cfg['ap_method']
        prefix = eval_cfg['prefix']
        for i in range(len(self.class_names)):
            this_class_name = self.class_names[i]
            this_label = self.class2label[this_class_name]
            this_gt_boxes = []
            this_pred_boxes = []
            this_pred_scores = []
            for result in self.results:
                gt_boxes = result['gt_boxes']
                gt_labels = result['gt_labels']
                gt_mask = gt_labels == this_label
                this_gt_boxes.append(gt_boxes[gt_mask])

                pred_boxes = result['pred_boxes']
                pred_labels = result['pred_labels']
                pred_scores = result['pred_scores']
                pred_mask = pred_labels == this_label
                this_pred_boxes.append(pred_boxes[pred_mask])
                this_pred_scores.append(pred_scores[pred_mask])

            this_iou_threshold = eval_cfg['iou_thresholds'][i]

            this_ap = self.calculate_AP(this_gt_boxes, this_pred_boxes, this_pred_scores,
                                        this_iou_threshold, ap_method)

            metrics[f'{prefix}_AP@{this_iou_threshold * 100:.0f}_{this_class_name}'] = this_ap
            mAP += this_ap
        metrics[f'{prefix}_mAP'] = mAP / len(self.class_names)
        return metrics

    def evaluate(self):
        metrics_list = []
        for eval_cfg in self.eval_cfg_list:
            metrics = self.compute_metrics(eval_cfg)
            metrics_list.append(metrics)

        self.results.clear()

        return metrics_list


class RetrievalEvaluator(object):
    def __init__(self, device=None):
        self.device = device
        self.results = []

    def process(self, sample_idxs, radar_embedding, lidar_embedding):
        for i in range(len(sample_idxs)):
            result = dict()
            result['sample_idx'] = sample_idxs[i] if self.device is None else sample_idxs[i].to(self.device)
            result['radar_embedding'] = radar_embedding[i] if self.device is None else radar_embedding[i].to(
                self.device)
            result['lidar_embedding'] = lidar_embedding[i] if self.device is None else lidar_embedding[i].to(
                self.device)
            self.results.append(result)

    def compute_metrics(self, k_list=[1, 5, 10]):
        metrics = dict()

        radar_embeddings = []
        lidar_embeddings = []
        for result in self.results:
            radar_embeddings.append(result['radar_embedding'])
            lidar_embeddings.append(result['lidar_embedding'])

        radar_embeddings = torch.stack(radar_embeddings, dim=0)
        lidar_embeddings = torch.stack(lidar_embeddings, dim=0)

        num_samples = radar_embeddings.shape[0]
        correct_matches = torch.arange(num_samples, device=radar_embeddings.device)

        similarity_matrix_r2l = radar_embeddings @ lidar_embeddings.T  # (N, N)
        _, sorted_indices_r2l = torch.sort(similarity_matrix_r2l, dim=1, descending=True)

        similarity_matrix_l2r = similarity_matrix_r2l.T
        _, sorted_indices_l2r = torch.sort(similarity_matrix_l2r, dim=1, descending=True)

        for k in k_list:
            # Radar -> Lidar: 检查每个 radar embedding 的正确 lidar 匹配是否在前 K 个结果中
            top_k_indices_r2l = sorted_indices_r2l[:, :k]  # (N, k)
            matches_in_top_k_r2l = (top_k_indices_r2l == correct_matches.unsqueeze(1)).any(dim=1)
            recall_at_k_r2l = matches_in_top_k_r2l.float().mean()
            metrics[f'R@{k}_R2L'] = recall_at_k_r2l

            # Lidar -> Radar: 检查每个 lidar embedding 的正确 radar 匹配是否在前 K 个结果中
            top_k_indices_l2r = sorted_indices_l2r[:, :k]  # (N, k)
            matches_in_top_k_l2r = (top_k_indices_l2r == correct_matches.unsqueeze(1)).any(dim=1)
            recall_at_k_l2r = matches_in_top_k_l2r.float().mean()
            metrics[f'R@{k}_L2R'] = recall_at_k_l2r

            # 双向平均R@k
            metrics[f'R@{k}'] = (recall_at_k_r2l + recall_at_k_l2r) / 2.0

        # 计算 MRR (Mean Reciprocal Rank)
        # Radar -> Lidar: 找到每个正确匹配在排序结果中的位置（rank从1开始）
        ranks_r2l = (sorted_indices_r2l == correct_matches.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1  # (N,)
        reciprocal_ranks_r2l = 1.0 / ranks_r2l.float()  # (N,)
        mrr_r2l = reciprocal_ranks_r2l.mean()
        metrics['MRR_R2L'] = mrr_r2l

        # Lidar -> Radar: 找到每个正确匹配在排序结果中的位置
        ranks_l2r = (sorted_indices_l2r == correct_matches.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1  # (N,)
        reciprocal_ranks_l2r = 1.0 / ranks_l2r.float()  # (N,)
        mrr_l2r = reciprocal_ranks_l2r.mean()
        metrics['MRR_L2R'] = mrr_l2r

        # 双向平均 MRR
        metrics['MRR'] = (mrr_r2l + mrr_l2r) / 2.0

        return metrics

    def evaluate(self):
        metrics_list = []
        metrics = self.compute_metrics()
        metrics_list.append(metrics)

        self.results.clear()

        return metrics_list
