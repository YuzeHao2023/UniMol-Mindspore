# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import logging
import math
from collections.abc import Collection
from typing import List

import mindspore as ms
from mindspore import ops, Tensor
from mindspore.nn.optim import Optimizer
from unicore.optim import UnicoreOptimizer, register_optimizer

logger = logging.getLogger(__name__)


@register_optimizer("adam")
class UnicoreAdam(UnicoreOptimizer):
    """Adam optimizer for unicore, adapted for MindSpore.

    This implementation corresponds to the "AdamW" variant with weight decay,
    analogous to PyTorch's AdamW but adapted for MindSpore and Ascend NPU.
    """

    def __init__(self, args, params):
        super().__init__(args)
        # 移除GPU相关的fused Adam逻辑（不适用Ascend NPU）
        self._optimizer = Adam(params, **self.optimizer_config)

    @staticmethod
    def add_args(parser):
        """Add optimizer-specific arguments to the parser."""
        # 保持参数定义与原版本一致
        # fmt: off
        parser.add_argument('--adam-betas', default='(0.9, 0.999)', metavar='B',
                            help='betas for Adam optimizer')
        parser.add_argument('--adam-eps', type=float, default=1e-8, metavar='D',
                            help='epsilon for Adam optimizer')
        parser.add_argument('--weight-decay', '--wd', default=0.0, type=float, metavar='WD',
                            help='weight decay')
        # fmt: on

    @property
    def optimizer_config(self):
        """Return optimizer config dictionary for checkpoint resumption."""
        return {
            "learning_rate": self.args.lr[0]
            if isinstance(self.args.lr, Collection)
            else self.args.lr,
            "betas": eval(self.args.adam_betas),
            "eps": self.args.adam_eps,
            "weight_decay": self.args.weight_decay,
            "amsgrad": False,  # 原代码默认不启用amsgrad
        }


class Adam(Optimizer):
    r"""Implements Adam algorithm for MindSpore, adapted from PyTorch's AdamW.

    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        learning_rate (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant (default: False)
    """

    def __init__(
        self,
        params,
        learning_rate=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
    ):
        defaults = dict(
            learning_rate=learning_rate,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad
        )
        super(Adam, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True  # 支持混合精度

    @property
    def supports_flat_params(self):
        return True  # 支持扁平参数

    def construct(self, gradients):
        """Performs a single optimization step (MindSpore要求的construct方法)"""
        for group_id, group in enumerate(self.param_groups):
            lr = group["learning_rate"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            amsgrad = group["amsgrad"]

            # 遍历参数组中的参数
            for param_id, param in enumerate(group["params"]):
                grad = gradients[group_id * len(group["params"]) + param_id]
                if grad is None:
                    continue

                # 处理梯度数据类型（转为float32计算）
                if grad.dtype in (ms.float16, ms.bfloat16):
                    grad = ops.cast(grad, ms.float32)

                # 处理参数数据类型（转为float32计算）
                param_data = param.data
                if param_data.dtype in (ms.float16, ms.bfloat16):
                    param_data_fp32 = ops.cast(param_data, ms.float32)
                else:
                    param_data_fp32 = param_data

                # 初始化状态（替代PyTorch的state字典）
                state = self.state[(group_id, param_id)]
                if not state:
                    state["step"] = Tensor(0, ms.int32)
                    # 梯度的指数移动平均
                    state["exp_avg"] = ops.zeros_like(param_data_fp32)
                    # 梯度平方的指数移动平均
                    state["exp_avg_sq"] = ops.zeros_like(param_data_fp32)
                    if amsgrad:
                        # 用于amsgrad的最大平方移动平均
                        state["max_exp_avg_sq"] = ops.zeros_like(param_data_fp32)
                else:
                    # 确保状态张量在正确的设备和类型上
                    state["exp_avg"] = ops.cast(state["exp_avg"], param_data_fp32.dtype)
                    state["exp_avg_sq"] = ops.cast(state["exp_avg_sq"], param_data_fp32.dtype)
                    if amsgrad:
                        state["max_exp_avg_sq"] = ops.cast(state["max_exp_avg_sq"], param_data_fp32.dtype)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                if amsgrad:
                    max_exp_avg_sq = state["max_exp_avg_sq"]

                # 步骤计数加1
                state["step"] += 1
                step = state["step"].asnumpy().item()

                # 计算一阶和二阶矩的移动平均（替换PyTorch的in-place操作）
                exp_avg = exp_avg * beta1 + grad * (1 - beta1)
                exp_avg_sq = exp_avg_sq * beta2 + ops.square(grad) * (1 - beta2)

                # 处理amsgrad
                if amsgrad:
                    max_exp_avg_sq = ops.maximum(max_exp_avg_sq, exp_avg_sq)
                    denom = ops.sqrt(max_exp_avg_sq) + eps
                else:
                    denom = ops.sqrt(exp_avg_sq) + eps

                # 偏差校正
                bias_correction1 = 1 - (beta1 ** step)
                bias_correction2 = 1 - (beta2 ** step)
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                # 权重衰减（AdamW风格）
                if weight_decay != 0:
                    param_data_fp32 = param_data_fp32 - param_data_fp32 * weight_decay * lr

                # 参数更新
                param_data_fp32 = param_data_fp32 - (exp_avg / denom) * step_size

                # 类型转换回原始类型（如果需要）
                if param.data.dtype in (ms.float16, ms.bfloat16):
                    param_data = ops.cast(param_data_fp32, param.data.dtype)
                else:
                    param_data = param_data_fp32

                # 更新参数和状态
                param.set_data(param_data)
                state["exp_avg"] = exp_avg
                state["exp_avg_sq"] = exp_avg_sq
                if amsgrad:
                    state["max_exp_avg_sq"] = max_exp_avg_sq
# import logging
# import math
# from collections.abc import Collection
# from typing import List

# import torch
# import torch.optim
# from unicore.optim import UnicoreOptimizer, register_optimizer
# from unicore.optim.fused_adam import get_fused_adam_class


# logger = logging.getLogger(__name__)


# @register_optimizer("adam")
# class UnicoreAdam(UnicoreOptimizer):
#     """Adam optimizer for unicore.

#     Important note: this optimizer corresponds to the "AdamW" variant of
#     Adam in its weight decay behavior. As such, it is most closely
#     analogous to torch.optim.AdamW from PyTorch.
#     """

#     def __init__(self, args, params):
#         super().__init__(args)
#         fused_adam_cls = get_fused_adam_class()
#         use_fused_adam = (
#             not getattr(args, "use_old_adam", False)
#             and fused_adam_cls is not None
#             and torch.cuda.is_available()
#             and torch.cuda.get_device_capability()[0] >= 7
#         )
#         if use_fused_adam:
#             logger.info("using FusedAdam")
#             self._optimizer = fused_adam_cls(params, **self.optimizer_config)
#         else:
#             self._optimizer = Adam(params, **self.optimizer_config)

#     @staticmethod
#     def add_args(parser):
#         """Add optimizer-specific arguments to the parser."""
#         # fmt: off
#         parser.add_argument('--adam-betas', default='(0.9, 0.999)', metavar='B',
#                             help='betas for Adam optimizer')
#         parser.add_argument('--adam-eps', type=float, default=1e-8, metavar='D',
#                             help='epsilon for Adam optimizer')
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
#             "lr": self.args.lr[0]
#             if isinstance(self.args.lr, Collection)
#             else self.args.lr,
#             "betas": eval(self.args.adam_betas),
#             "eps": self.args.adam_eps,
#             "weight_decay": self.args.weight_decay,
#         }


# class Adam(torch.optim.Optimizer):
#     r"""Implements Adam algorithm.

#     This implementation is modified from torch.optim.Adam based on:
#     `Fixed Weight Decay Regularization in Adam`
#     (see https://arxiv.org/abs/1711.05101)

#     It has been proposed in `Adam: A Method for Stochastic Optimization`_.

#     Args:
#         params (iterable): iterable of parameters to optimize or dicts defining
#             parameter groups
#         lr (float, optional): learning rate (default: 1e-3)
#         betas (Tuple[float, float], optional): coefficients used for computing
#             running averages of gradient and its square (default: (0.9, 0.999))
#         eps (float, optional): term added to the denominator to improve
#             numerical stability (default: 1e-8)
#         weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
#         amsgrad (boolean, optional): whether to use the AMSGrad variant of this
#             algorithm from the paper `On the Convergence of Adam and Beyond`_

#     .. _Adam\: A Method for Stochastic Optimization:
#         https://arxiv.org/abs/1412.6980
#     .. _On the Convergence of Adam and Beyond:
#         https://openreview.net/forum?id=ryQu7f-RZ
#     """

#     def __init__(
#         self,
#         params,
#         lr=1e-3,
#         betas=(0.9, 0.999),
#         eps=1e-8,
#         weight_decay=0,
#         amsgrad=False,
#     ):
#         defaults = dict(
#             lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad
#         )
#         super(Adam, self).__init__(params, defaults)

#     @property
#     def supports_memory_efficient_fp16(self):
#         return True

#     @property
#     def supports_flat_params(self):
#         return True

#     def step(self, closure=None):
#         """Performs a single optimization step.

#         Args:
#             closure (callable, optional): A closure that reevaluates the model
#                 and returns the loss.
#         """
#         loss = None
#         if closure is not None:
#             loss = closure()

#         for group in self.param_groups:
#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 grad = p.grad.data
#                 if grad.dtype in {torch.float16, torch.bfloat16}:
#                     grad = grad.float()
#                 if grad.is_sparse:
#                     raise RuntimeError(
#                         "Adam does not support sparse gradients, please consider SparseAdam instead"
#                     )
#                 amsgrad = group.get("amsgrad", False)

#                 p_data_fp32 = p.data
#                 if p.data.dtype in {torch.float16, torch.bfloat16}:
#                     p_data_fp32 = p_data_fp32.float()

#                 state = self.state[p]

#                 # State initialization
#                 if len(state) == 0:
#                     state["step"] = 0
#                     # Exponential moving average of gradient values
#                     state["exp_avg"] = torch.zeros_like(p_data_fp32)
#                     # Exponential moving average of squared gradient values
#                     state["exp_avg_sq"] = torch.zeros_like(p_data_fp32)
#                     if amsgrad:
#                         # Maintains max of all exp. moving avg. of sq. grad. values
#                         state["max_exp_avg_sq"] = torch.zeros_like(p_data_fp32)
#                 else:
#                     state["exp_avg"] = state["exp_avg"].to(p_data_fp32)
#                     state["exp_avg_sq"] = state["exp_avg_sq"].to(p_data_fp32)
#                     if amsgrad:
#                         state["max_exp_avg_sq"] = state["max_exp_avg_sq"].to(
#                             p_data_fp32
#                         )

#                 exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
#                 if amsgrad:
#                     max_exp_avg_sq = state["max_exp_avg_sq"]
#                 beta1, beta2 = group["betas"]

#                 state["step"] += 1

#                 # Decay the first and second moment running average coefficient
#                 exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
#                 exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
#                 if amsgrad:
#                     # Maintains the maximum of all 2nd moment running avg. till now
#                     torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
#                     # Use the max. for normalizing running avg. of gradient
#                     denom = max_exp_avg_sq.sqrt().add_(group["eps"])
#                 else:
#                     denom = exp_avg_sq.sqrt().add_(group["eps"])

#                 bias_correction1 = 1 - beta1 ** state["step"]
#                 bias_correction2 = 1 - beta2 ** state["step"]
#                 step_size = group["lr"] * math.sqrt(bias_correction2) / bias_correction1

#                 if group["weight_decay"] != 0:
#                     p_data_fp32.add_(
#                         p_data_fp32, alpha=-group["weight_decay"] * group["lr"]
#                     )

#                 p_data_fp32.addcdiv_(exp_avg, denom, value=-step_size)

#                 if p.data.dtype in {torch.float16, torch.bfloat16}:
#                     p.data.copy_(p_data_fp32)

#         return loss
