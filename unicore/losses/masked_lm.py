# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import math
import mindspore as ms
import mindspore.ops as ops
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss

@register_loss("masked_lm")
class MaskedLMLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()

    def forward(self, model, sample, reduce=True):
        # 替换PyTorch的ne为MindSpore的not_equal
        masked_tokens = sample["target"].not_equal(self.padding_idx)
        # 替换int()为astype(ms.int32)，sum保持一致
        sample_size = masked_tokens.astype(ms.int32).sum()

        # 替换torch.where为ops.where，保持条件逻辑
        masked_tokens = ops.where(
            masked_tokens.any(),
            masked_tokens,
            # 替换new创建张量的方式，保持数据类型一致
            ms.Tensor([True], dtype=masked_tokens.dtype)
        )
        logits = model(** sample["net_input"], masked_tokens=masked_tokens)
        target = sample['target']
        if masked_tokens is not None:
            # MindSpore支持布尔索引，保持索引方式
            target = target[masked_tokens]
        # 替换F.log_softmax为ops.log_softmax，dim→axis，dtype调整为ms.float32
        # 替换F.nll_loss为ops.nll_loss，参数保持一致
        loss = ops.nll_loss(
            ops.log_softmax(logits, axis=-1, dtype=ms.float32),
            target,
            ignore_index=self.padding_idx,
            reduction='sum',
        )
        logging_output = {
            # 替换loss.data为loss.asnumpy()获取数据
            "loss": loss.asnumpy() if isinstance(loss, ms.Tensor) else loss,
            # 替换size(0)为shape[0]
            "bsz": sample["target"].shape[0],
            "sample_size": sample_size,
            # 替换size(1)为shape[1]
            "seq_len": sample["target"].shape[1] * sample["target"].shape[0],
        }
        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split='valid') -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
        # 保持与原逻辑一致，将损失从自然对数转换为以2为底的对数
        metrics.log_scalar(
            "loss", loss_sum / sample_size / math.log(2), sample_size, round=3
        )
        metrics.log_scalar(
            "seq_len", seq_len / bsz, 1, round=3
        )

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return True
# import math
# import torch
# import torch.nn.functional as F
# from unicore import metrics
# from unicore.losses import UnicoreLoss, register_loss

# @register_loss("masked_lm")
# class MaskedLMLoss(UnicoreLoss):
#     def __init__(self, task):
#         super().__init__(task)
#         self.padding_idx = task.dictionary.pad()

#     def forward(self, model, sample, reduce=True):
#         masked_tokens = sample["target"].ne(self.padding_idx)
#         sample_size = masked_tokens.int().sum()

#         masked_tokens = torch.where(
#             masked_tokens.any(),
#             masked_tokens,
#             masked_tokens.new([True]),
#         )
#         logits = model(**sample["net_input"], masked_tokens=masked_tokens)
#         target = sample['target']
#         if masked_tokens is not None:
#             target = target[masked_tokens]
#         loss = F.nll_loss(
#             F.log_softmax(logits, dim=-1, dtype=torch.float32),
#             target,
#             ignore_index=self.padding_idx,
#             reduction='sum',
#         )
#         logging_output = {
#             "loss": loss.data,
#             "bsz": sample["target"].size(0),
#             "sample_size": sample_size,
#             "seq_len": sample["target"].size(1) * sample["target"].size(0),
#         }
#         return loss, sample_size, logging_output

#     @staticmethod
#     def reduce_metrics(logging_outputs, split='valid') -> None:
#         """Aggregate logging outputs from data parallel training."""
#         loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
#         bsz = sum(log.get("bsz", 0) for log in logging_outputs)
#         sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
#         seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
#         # we divide by log(2) to convert the loss from base e to base 2
#         metrics.log_scalar(
#             "loss", loss_sum / sample_size / math.log(2), sample_size, round=3
#         )
#         metrics.log_scalar(
#             "seq_len", seq_len / bsz, 1, round=3
#         )

#     @staticmethod
#     def logging_outputs_can_be_summed(is_train) -> bool:
#         """
#         Whether the logging outputs returned by `forward` can be summed
#         across workers prior to calling `reduce_metrics`. Setting this
#         to True will improves distributed training speed.
#         """
#         return True
