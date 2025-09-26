# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
import mindspore.ops as F
import numpy as np
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss
from scipy.spatial.transform import Rotation as R


@register_loss("mol_confG")
class MolConfGLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.eos_idx = task.dictionary.eos()
        self.bos_idx = task.dictionary.bos()

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample."""
        net_output = model(**sample["net_input"])
        distance_loss, coord_loss = self.compute_loss(
            model, net_output, sample, reduce=reduce
        )
        # 替换torch.size为mindspore.shape，获取批次大小
        sample_size = sample["target"]["coord_target"].shape[0]
        loss = (
            self.args.coord_loss * coord_loss + self.args.distance_loss * distance_loss
        )
        # 移除.data属性，MindSpore张量直接访问
        logging_output = {
            "loss": loss,
            "distance_loss": distance_loss,
            "coord_loss": coord_loss,
            "bsz": sample["target"]["coord_target"].shape[0],
            "sample_size": 1,
            "coord_predict": net_output[-1],
            "coord_target": sample["target"]["coord_target"],
            "distance_predict": net_output[0],
        }
        if not self.training:
            logging_output["smi_name"] = sample["smi_name"]

        return loss, 1, logging_output

    def compute_loss(self, model, net_output, sample, reduce=True):
        distance_predict, coord_predict = net_output[0], net_output[-1]
        # 替换torch.ne为mindspore.ne，逻辑判断保持一致
        token_mask = sample["net_input"]["src_tokens"].ne(self.padding_idx)  # B,L
        token_mask &= sample["net_input"]["src_tokens"].ne(self.eos_idx)
        token_mask &= sample["net_input"]["src_tokens"].ne(self.bos_idx)
        distance_mask, coord_mask = calc_mask(token_mask)
        
        # 调整sum的keepdims参数，MindSpore与PyTorch用法一致
        mean_coord = (coord_mask * coord_predict).sum(dim=1) / token_mask.sum(
            dim=1, keepdims=True
        )
        coord_predict = coord_predict - mean_coord.unsqueeze(dim=1)

        # 距离损失计算，F.l1_loss在MindSpore中功能一致
        distance_predict = distance_predict[distance_mask]
        distance_target = sample["target"]["distance_target"][distance_mask]
        distance_loss = F.l1_loss(
            distance_predict.astype(ms.float32),
            distance_target.astype(ms.float32),
            reduction="mean",
        )

        # 坐标损失计算
        coord_target = sample["target"]["coord_target"]  # B, L, 3
        new_coord_target = realign_coord(coord_predict, coord_target, token_mask)
        coord_predict = coord_predict[coord_mask]
        new_coord_target = new_coord_target[coord_mask]
        coord_loss = F.l1_loss(
            coord_predict.astype(ms.float32),
            new_coord_target.astype(ms.float32),
            reduction="mean",
        )

        return distance_loss, coord_loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=5)
        distance_loss = sum(log.get("distance_loss", 0) for log in logging_outputs)
        if distance_loss > 0:
            metrics.log_scalar(
                "distance_loss", distance_loss / sample_size, sample_size, round=5
            )
        coord_loss = sum(log.get("coord_loss", 0) for log in logging_outputs)
        if coord_loss > 0:
            metrics.log_scalar(
                "coord_loss", coord_loss / sample_size, sample_size, round=5
            )

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """Whether logging outputs can be summed across workers."""
        return is_train


def realign_coord(coord_predict, coord_target, token_mask):
    # 替换torch.zeros_like为mindspore.zeros_like
    new_coord_target = ms.ops.zeros(coord_target.shape, dtype=coord_target.dtype)
    bs = token_mask.shape[0]

    for i in range(bs):
        _coord_predict = coord_predict[i]
        _coord_target = coord_target[i]
        _token_mask = token_mask[i]

        # 替换.detach().cpu().numpy()为.asnumpy()（MindSpore张量转numpy）
        _coord_predict = _coord_predict[_token_mask].asnumpy()
        _coord_target = _coord_target[_token_mask].asnumpy()

        # 使用 scipy.spatial.distance.cdist 计算距离
        try:
            from scipy.spatial.distance import cdist
            
            # 使用Kabsch算法对齐坐标
            # 1. 计算质心
            centroid_predict = _coord_predict.mean(axis=0)
            centroid_target = _coord_target.mean(axis=0)
            
            # 2. 中心化坐标
            centered_predict = _coord_predict - centroid_predict
            centered_target = _coord_target - centroid_target
            
            # 3. 计算协方差矩阵
            H = centered_predict.T @ centered_target
            
            # 4. SVD分解
            U, _, Vt = np.linalg.svd(H)
            
            # 5. 计算旋转矩阵
            R = Vt.T @ U.T
            
            # 确保det(R) = 1
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            
            # 6. 应用变换
            aligned_coord = (centered_predict @ R.T) + centroid_target
            
            # 转换回MindSpore张量
            aligned_tensor = ms.Tensor(aligned_coord, dtype=coord_target.dtype)
            
            # 赋值到对应位置
            new_coord_target[i][_token_mask] = aligned_tensor
            
        except ImportError:
            # 如果没有scipy，使用简单的中心化对齐
            centroid_predict = _coord_predict.mean(axis=0)
            centroid_target = _coord_target.mean(axis=0)
            aligned_coord = _coord_predict - centroid_predict + centroid_target
            aligned_tensor = ms.Tensor(aligned_coord, dtype=coord_target.dtype)
            new_coord_target[i][_token_mask] = aligned_tensor

    return new_coord_target


def calc_mask(token_mask):
    sz = token_mask.shape
    # 替换torch.zeros为mindspore.ops.zeros，保持数据类型一致
    distance_mask = ms.ops.zeros((sz[0], sz[1], sz[1]), dtype=token_mask.dtype)
    distance_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(1)
    coord_mask = ms.ops.zeros((sz[0], sz[1], 3), dtype=token_mask.dtype)
    # 替换masked_fill_（原地操作）为masked_fill（非原地操作）
    coord_mask = coord_mask.masked_fill(token_mask.unsqueeze(-1), ms.Tensor(True, dtype=ms.bool_))
    return distance_mask, coord_mask
