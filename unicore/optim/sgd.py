# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore.nn as nn

from . import UnicoreOptimizer, register_optimizer


@register_optimizer("sgd")
class SGD(UnicoreOptimizer):
    def __init__(self, args, params):
        super().__init__(args)
        # 替换为MindSpore的SGD优化器，参数对应PyTorch版本
        self._optimizer = nn.SGD(
            params=params,
            learning_rate=self.args.lr[0],
            momentum=self.args.momentum,
            weight_decay=self.args.weight_decay
        )

    @staticmethod
    def add_args(parser):
        """Add optimizer-specific arguments to the parser."""
        # 参数定义与原PyTorch版本保持一致
        # fmt: off
        parser.add_argument('--momentum', default=0.0, type=float, metavar='M',
                            help='momentum factor')
        parser.add_argument('--weight-decay', '--wd', default=0.0, type=float, metavar='WD',
                            help='weight decay')
        # fmt: on

    @property
    def optimizer_config(self):
        """
        返回用于覆盖检查点中存储的优化器参数的字典，适配MindSpore SGD参数名
        """
        return {
            "learning_rate": self.args.lr[0],  # MindSpore中参数名为learning_rate
            "momentum": self.args.momentum,
            "weight_decay": self.args.weight_decay,
        }

    @property
    def supports_flat_params(self):
        # MindSpore的SGD优化器支持扁平参数
        return True
# import torch.optim

# from . import UnicoreOptimizer, register_optimizer


# @register_optimizer("sgd")
# class SGD(UnicoreOptimizer):
#     def __init__(self, args, params):
#         super().__init__(args)
#         self._optimizer = torch.optim.SGD(params, **self.optimizer_config)

#     @staticmethod
#     def add_args(parser):
#         """Add optimizer-specific arguments to the parser."""
#         # fmt: off
#         parser.add_argument('--momentum', default=0.0, type=float, metavar='M',
#                             help='momentum factor')
#         parser.add_argument('--weight-decay', '--wd', default=0.0, type=float, metavar='WD',
#                             help='weight decay')
#         # fmt: on

#     @property
#     def optimizer_config(self):
#         """
#         Return a kwarg dictionary that will be used to override optimizer
#         args stored in checkpoints. This allows us to load a checkpoint and
#         resume training using a different set of optimizer args, e.g., with a
#         different learning rate.
#         """
#         return {
#             "lr": self.args.lr[0],
#             "momentum": self.args.momentum,
#             "weight_decay": self.args.weight_decay,
#         }

#     @property
#     def supports_flat_params(self):
#         return True
