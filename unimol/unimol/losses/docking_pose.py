# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
import mindspore.ops as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss


@register_loss("docking_pose")
class DockingPossLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.eos_idx = task.dictionary.eos()
        self.bos_idx = task.dictionary.bos()
        self.padding_idx = task.dictionary.pad()

    def forward(self, model, sample, reduce=True):
        """Compute the loss for the given sample."""
        net_outputs = model(**sample["net_input"])
        cross_distance_predict, holo_distance_predict = net_outputs[0], net_outputs[1]

        ### distance loss
        # 替换torch.ne为mindspore.ne，逻辑判断保持一致
        distance_mask = sample["target"]["distance_target"].ne(0)  # 0 for padding, BOS and EOS
        # 0 is impossible in the cross distance matrix, all the relevant cross distances are kept
        if self.args.dist_threshold > 0:
            distance_mask &= (
                sample["target"]["distance_target"] < self.args.dist_threshold
            )
        distance_predict = cross_distance_predict[distance_mask]
        distance_target = sample["target"]["distance_target"][distance_mask]
        # 替换F.mse_loss，类型转换用astype(ms.float32)
        distance_loss = F.mse_loss(
            distance_predict.astype(ms.float32),
            distance_target.astype(ms.float32),
            reduction="mean"
        )

        ### holo distance loss
        # 逻辑与操作符&在MindSpore中用法一致
        token_mask = sample["net_input"]["mol_src_tokens"].ne(self.padding_idx) & \
                     sample["net_input"]["mol_src_tokens"].ne(self.eos_idx) & \
                     sample["net_input"]["mol_src_tokens"].ne(self.bos_idx)
        holo_distance_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(1)
        holo_distance_predict_train = holo_distance_predict[holo_distance_mask]
        holo_distance_target = sample["target"]["holo_distance_target"][
            holo_distance_mask
        ]
        # 替换F.smooth_l1_loss，保持参数一致
        holo_distance_loss = F.smooth_l1_loss(
            holo_distance_predict_train.astype(ms.float32),
            holo_distance_target.astype(ms.float32),
            reduction="mean",
            beta=1.0,
        )

        loss = distance_loss + holo_distance_loss
        # 替换size(0)为shape[0]获取维度大小
        sample_size = sample["target"]["holo_coord"].shape[0]
        # 移除.data属性，MindSpore张量直接使用
        logging_output = {
            "loss": loss,
            "cross_loss": distance_loss,
            "holo_loss": holo_distance_loss,
            "bsz": sample_size,
            "sample_size": 1,
        }
        if not self.training:
            logging_output["smi_name"] = sample["smi_name"]
            logging_output["pocket_name"] = sample["pocket_name"]
            # 替换data.detach().cpu()为stop_gradient（分离计算图），无需cpu()适配Ascend NPU
            logging_output["cross_distance_predict"] = ms.ops.stop_gradient(cross_distance_predict)
            logging_output["holo_distance_predict"] = ms.ops.stop_gradient(holo_distance_predict)
            logging_output["atoms"] = ms.ops.stop_gradient(sample["net_input"]["mol_src_tokens"])
            logging_output["pocket_atoms"] = ms.ops.stop_gradient(sample["net_input"]["pocket_src_tokens"])
            logging_output["holo_center_coordinates"] = ms.ops.stop_gradient(sample["holo_center_coordinates"])
            logging_output["holo_coordinates"] = ms.ops.stop_gradient(sample["target"]["holo_coord"])
            logging_output["pocket_coordinates"] = ms.ops.stop_gradient(sample["net_input"]["pocket_src_coord"])

        return loss, 1, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=4)
        metrics.log_scalar(
            f"{split}_loss", loss_sum / sample_size, sample_size, round=4
        )
        cross_loss_sum = sum(log.get("cross_loss", 0) for log in logging_outputs)
        metrics.log_scalar(
            "cross_loss", cross_loss_sum / sample_size, sample_size, round=4
        )
        holo_loss_sum = sum(log.get("holo_loss", 0) for log in logging_outputs)
        metrics.log_scalar(
            "holo_loss", holo_loss_sum / sample_size, sample_size, round=4
        )

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """Whether logging outputs can be summed across workers."""
        return is_train
# import torch
# import torch.nn.functional as F
# from unicore import metrics
# from unicore.losses import UnicoreLoss, register_loss


# @register_loss("docking_pose")
# class DockingPossLoss(UnicoreLoss):
#     def __init__(self, task):
#         super().__init__(task)
#         self.eos_idx = task.dictionary.eos()
#         self.bos_idx = task.dictionary.bos()
#         self.padding_idx = task.dictionary.pad()

#     def forward(self, model, sample, reduce=True):
#         """Compute the loss for the given sample.

#         Returns a tuple with three elements:
#         1) the loss
#         2) the sample size, which is used as the denominator for the gradient
#         3) logging outputs to display while training
#         """
#         net_outputs = model(**sample["net_input"])
#         cross_distance_predict, holo_distance_predict = net_outputs[0], net_outputs[1]

#         ### distance loss
#         distance_mask = sample["target"]["distance_target"].ne(0)  # 0 for padding, BOS and EOS
#         # 0 is impossible in the cross distance matrix, all the relevant cross distances are kept
#         if self.args.dist_threshold > 0:
#             distance_mask &= (
#                 sample["target"]["distance_target"] < self.args.dist_threshold
#             )
#         distance_predict = cross_distance_predict[distance_mask]
#         distance_target = sample["target"]["distance_target"][distance_mask]
#         distance_loss = F.mse_loss(
#             distance_predict.float(), distance_target.float(), reduction="mean"
#         )

#         ### holo distance loss
#         token_mask = sample["net_input"]["mol_src_tokens"].ne(self.padding_idx) & \
#                      sample["net_input"]["mol_src_tokens"].ne(self.eos_idx) & \
#                      sample["net_input"]["mol_src_tokens"].ne(self.bos_idx)
#         holo_distance_mask = token_mask.unsqueeze(-1) & token_mask.unsqueeze(1)
#         holo_distance_predict_train = holo_distance_predict[holo_distance_mask]
#         holo_distance_target = sample["target"]["holo_distance_target"][
#             holo_distance_mask
#         ]
#         holo_distance_loss = F.smooth_l1_loss(
#             holo_distance_predict_train.float(),
#             holo_distance_target.float(),
#             reduction="mean",
#             beta=1.0,
#         )

#         loss = distance_loss + holo_distance_loss
#         sample_size = sample["target"]["holo_coord"].size(0)
#         logging_output = {
#             "loss": loss.data,
#             "cross_loss": distance_loss.data,
#             "holo_loss": holo_distance_loss.data,
#             "bsz": sample_size,
#             "sample_size": 1,
#         }
#         if not self.training:
#             logging_output["smi_name"] = sample["smi_name"]
#             logging_output["pocket_name"] = sample["pocket_name"]
#             logging_output[
#                 "cross_distance_predict"
#             ] = cross_distance_predict.data.detach().cpu()
#             logging_output[
#                 "holo_distance_predict"
#             ] = holo_distance_predict.data.detach().cpu()
#             logging_output["atoms"] = (
#                 sample["net_input"]["mol_src_tokens"].data.detach().cpu()
#             )
#             logging_output["pocket_atoms"] = (
#                 sample["net_input"]["pocket_src_tokens"].data.detach().cpu()
#             )
#             logging_output["holo_center_coordinates"] = (
#                 sample["holo_center_coordinates"].data.detach().cpu()
#             )
#             logging_output["holo_coordinates"] = (
#                 sample["target"]["holo_coord"].data.detach().cpu()
#             )
#             logging_output["pocket_coordinates"] = (
#                 sample["net_input"]["pocket_src_coord"].data.detach().cpu()
#             )

#         return loss, 1, logging_output

#     @staticmethod
#     def reduce_metrics(logging_outputs, split="valid") -> None:
#         """Aggregate logging outputs from data parallel training."""
#         loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
#         sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

#         metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=4)
#         metrics.log_scalar(
#             f"{split}_loss", loss_sum / sample_size, sample_size, round=4
#         )
#         cross_loss_sum = sum(log.get("cross_loss", 0) for log in logging_outputs)
#         metrics.log_scalar(
#             "cross_loss", cross_loss_sum / sample_size, sample_size, round=4
#         )
#         holo_loss_sum = sum(log.get("holo_loss", 0) for log in logging_outputs)
#         metrics.log_scalar(
#             "holo_loss", holo_loss_sum / sample_size, sample_size, round=4
#         )

#     @staticmethod
#     def logging_outputs_can_be_summed(is_train) -> bool:
#         """
#         Whether the logging outputs returned by `forward` can be summed
#         across workers prior to calling `reduce_metrics`. Setting this
#         to True will improves distributed training speed.
#         """
#         return is_train
