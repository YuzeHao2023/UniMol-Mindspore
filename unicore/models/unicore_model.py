# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Base classes for various unicore models.
"""
import logging

import mindspore as ms
from mindspore.nn import Cell

logger = logging.getLogger(__name__)


class BaseUnicoreModel(Cell):
    """Base class for unicore models (MindSpore version)."""

    def __init__(self):
        super().__init__()
        # 添加模型更新计数器，作为Parameter以便在分布式训练中正确同步
        self._num_updates = ms.Parameter(ms.Tensor(0, ms.int32), requires_grad=False)

    @classmethod
    def add_args(cls, parser):
        """Add model-specific arguments to the parser."""
        pass

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        raise NotImplementedError("Model must implement the build_model method")

    def extract_features(self, *args, **kwargs):
        """Similar to *forward* but only return features."""
        return self(*args, **kwargs)

    def load_state_dict(
        self,
        state_dict,
        strict=True,
        model_args=None,
    ):
        """Copies parameters and buffers from *state_dict* into this module and
        its descendants.

        Overrides the method in :class:`mindspore.nn.Cell`.
        """
        # 适配MindSpore的参数加载机制
        if isinstance(state_dict, dict):
            # 如果是字典格式，使用load_param_into_net
            param_not_load, ckpt_not_load = ms.load_param_into_net(self, state_dict, strict_load=strict)
            return param_not_load, ckpt_not_load
        else:
            # 如果是其他格式，尝试调用父类方法
            return super().load_state_dict(state_dict, strict)

    def set_num_updates(self, num_updates):
        """State from trainer to pass along to model at every update."""
        # 更新模型的训练步数
        self._num_updates.set_data(ms.Tensor(num_updates, ms.int32))
        
        def _apply(m):
            if hasattr(m, "set_num_updates") and m != self:
                m.set_num_updates(num_updates)

        # 递归更新所有子模块的训练步数
        self.apply(_apply)
    
    def get_num_updates(self):
        """Get current number of updates."""
        return self._num_updates.asnumpy().item()
# import logging

# import torch
# import torch.nn as nn

# logger = logging.getLogger(__name__)


# class BaseUnicoreModel(nn.Module):
#     """Base class for unicore models."""

#     def __init__(self):
#         super().__init__()

#     @classmethod
#     def add_args(cls, parser):
#         """Add model-specific arguments to the parser."""
#         pass

#     @classmethod
#     def build_model(cls, args, task):
#         """Build a new model instance."""
#         raise NotImplementedError("Model must implement the build_model method")

#     def extract_features(self, *args, **kwargs):
#         """Similar to *forward* but only return features."""
#         return self(*args, **kwargs)

#     def load_state_dict(
#         self,
#         state_dict,
#         strict=True,
#         model_args = None,
#     ):
#         """Copies parameters and buffers from *state_dict* into this module and
#         its descendants.

#         Overrides the method in :class:`nn.Module`. 
#         """
#         return super().load_state_dict(state_dict, strict)

#     def set_num_updates(self, num_updates):
#         """State from trainer to pass along to model at every update."""

#         def _apply(m):
#             if hasattr(m, "set_num_updates") and m != self:
#                 m.set_num_updates(num_updates)

#         self.apply(_apply)
