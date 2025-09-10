# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore.nn as nn

from . import UnicoreOptimizer, register_optimizer


@register_optimizer("adadelta")
class Adadelta(UnicoreOptimizer):
    def __init__(self, args, params):
        super().__init__(args)
        # 替换为MindSpore的Adadelta优化器，参数与PyTorch对应
        self._optimizer = nn.Adadelta(
            params=params,
            learning_rate=self.args.lr[0],
            rho=self.args.adadelta_rho,
            eps=self.args.adadelta_eps,
            weight_decay=self.args.weight_decay
        )

    @staticmethod
    def add_args(parser):
        """Add optimizer-specific arguments to the parser."""
        # 参数定义与PyTorch版本保持一致，无需修改
        # fmt: off
        parser.add_argument('--adadelta-rho', type=float, default=0.9, metavar='RHO',
                            help='coefficient used for computing a running average of squared gradients')
        parser.add_argument('--adadelta-eps', type=float, default=1e-6, metavar='EPS',
                            help='term added to the denominator to improve numerical stability')
        parser.add_argument('--weight-decay', '--wd', default=0.0, type=float, metavar='WD',
                            help='weight decay')
        parser.add_argument('--anneal-eps', action='store_true', help='flag to anneal eps')
        # fmt: on

    @property
    def optimizer_config(self):
        """
        返回用于覆盖检查点中存储的优化器参数的字典，与MindSpore Adadelta参数对应
        """
        return {
            "learning_rate": self.args.lr[0],
            "rho": self.args.adadelta_rho,
            "eps": self.args.adadelta_eps,
            "weight_decay": self.args.weight_decay,
        }

    @property
    def supports_flat_params(self):
        # MindSpore优化器支持扁平参数
        return True
# import torch.optim

# from . import UnicoreOptimizer, register_optimizer


# @register_optimizer("adadelta")
# class Adadelta(UnicoreOptimizer):
#     def __init__(self, args, params):
#         super().__init__(args)
#         self._optimizer = torch.optim.Adadelta(params, **self.optimizer_config)

#     @staticmethod
#     def add_args(parser):
#         """Add optimizer-specific arguments to the parser."""
#         # fmt: off
#         parser.add_argument('--adadelta-rho', type=float, default=0.9, metavar='RHO',
#                             help='coefficient used for computing a running average of squared gradients')
#         parser.add_argument('--adadelta-eps', type=float, default=1e-6, metavar='EPS',
#                             help='term added to the denominator to improve numerical stability')
#         parser.add_argument('--weight-decay', '--wd', default=0.0, type=float, metavar='WD',
#                             help='weight decay')
#         parser.add_argument('--anneal-eps', action='store_true', help='flag to anneal eps')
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
#             "rho": self.args.adadelta_rho,
#             "eps": self.args.adadelta_eps,
#             "weight_decay": self.args.weight_decay,
#         }

#     @property
#     def supports_flat_params(self):
#         return True
