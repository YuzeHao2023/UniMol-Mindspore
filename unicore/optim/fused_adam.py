# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
from mindspore.nn.optim import Optimizer


def get_fused_adam_class():
    """Ascend NPU不支持基于CUDA的FusedAdam，返回None"""
    return None


class FusedAdam(Optimizer):
    """
    适配MindSpore的FusedAdam类（Ascend NPU环境下不支持CUDA融合操作，仅保留结构）
    
    注意：原PyTorch的FusedAdam依赖CUDA扩展，Ascend NPU无对应实现，此版本仅作为兼容性占位
    """

    def __init__(self, params,
                 learning_rate=1e-3, bias_correction=True,
                 betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0., amsgrad=False):
        if amsgrad:
            raise RuntimeError("FusedAdam does not support the AMSGrad variant.")
        defaults = {
            "learning_rate": learning_rate,
            "bias_correction": bias_correction,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return True

    @property
    def supports_step_with_scale(self):
        return True

    def construct(self, gradients, scale=1.):
        """执行优化步骤（Ascend NPU不支持融合操作，此处简化实现）"""
        for group_id, group in enumerate(self.param_groups):
            combined_scale = scale
            bias_correction = 1 if group.get("bias_correction", 1) else 0
            lr = group["learning_rate"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param_id, param in enumerate(group["params"]):
                grad = gradients[group_id * len(group["params"]) + param_id]
                if grad is None:
                    continue

                # 初始化状态
                state = self.state[(group_id, param_id)]
                if not state:
                    state["step"] = ms.Tensor(0, dtype=ms.int32)
                    # 梯度的指数移动平均（使用float32提高精度）
                    state["exp_avg"] = ms.ops.zeros_like(param, dtype=ms.float32)
                    # 梯度平方的指数移动平均
                    state["exp_avg_sq"] = ms.ops.zeros_like(param, dtype=ms.float32)
                else:
                    state["exp_avg"] = ms.ops.cast(state["exp_avg"], ms.float32)
                    state["exp_avg_sq"] = ms.ops.cast(state["exp_avg_sq"], ms.float32)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"].asnumpy().item()

                # 转换梯度和参数为float32计算（类似原逻辑）
                grad_fp32 = ms.ops.cast(grad, ms.float32) if grad.dtype != ms.float32 else grad
                param_fp32 = ms.ops.cast(param, ms.float32) if param.dtype != ms.float32 else param

                # 计算移动平均（替代原CUDA融合操作）
                exp_avg = exp_avg * beta1 + grad_fp32 * (1 - beta1)
                exp_avg_sq = exp_avg_sq * beta2 + ms.ops.square(grad_fp32) * (1 - beta2)

                # 偏差校正
                if bias_correction:
                    bias_correction1 = 1 - (beta1 ** step)
                    bias_correction2 = 1 - (beta2 ** step)
                    step_size = lr * ms.ops.sqrt(bias_correction2) / bias_correction1
                else:
                    step_size = lr

                # 权重衰减
                if weight_decay != 0:
                    param_fp32 = param_fp32 - param_fp32 * weight_decay * lr

                # 应用梯度缩放
                scaled_exp_avg = exp_avg / combined_scale
                # 参数更新
                param_fp32 = param_fp32 - (scaled_exp_avg / (ms.ops.sqrt(exp_avg_sq) + eps)) * step_size

                # 转回原始数据类型
                param.set_data(ms.ops.cast(param_fp32, param.dtype))
                # 更新状态
                state["exp_avg"] = exp_avg
                state["exp_avg_sq"] = exp_avg_sq
# import torch


# def get_fused_adam_class():
#     try:
#         global unicore_fused_adam
#         import importlib
#         unicore_fused_adam = importlib.import_module("unicore_fused_adam")
#         return FusedAdam
#     except ImportError:
#         pass
#     return None


# class FusedAdam(torch.optim.Optimizer):
#     """
#     Implements Adam algorithm. Currently GPU-only. Requires Apex to be installed via
#     ``python setup.py install --cuda_ext --cpp_ext``.

#     It has been proposed in `Adam: A Method for Stochastic Optimization`_.

#     Compared to the original version in Apex, the unicore version casts grads
#     and params to FP32 internally to support ``--memory-efficient-fp16``.

#     Arguments:
#         params (iterable): iterable of parameters to optimize or dicts defining
#             parameter groups.
#         lr (float, optional): learning rate. (default: 1e-3)
#         betas (Tuple[float, float], optional): coefficients used for computing
#             running averages of gradient and its square. (default: (0.9, 0.999))
#         eps (float, optional): term added to the denominator to improve
#             numerical stability. (default: 1e-8)
#         weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
#         amsgrad (boolean, optional): whether to use the AMSGrad variant of this
#             algorithm from the paper `On the Convergence of Adam and Beyond`_
#             (default: False) NOT SUPPORTED in FusedAdam!
#         eps_inside_sqrt (boolean, optional): in the "update parameters" step,
#             adds eps to the bias-corrected second moment estimate before
#             evaluating square root instead of adding it to the square root of
#             second moment estimate as in the original paper. (default: False)
#     .. _Adam: A Method for Stochastic Optimization:
#         https://arxiv.org/abs/1412.6980
#     .. _On the Convergence of Adam and Beyond:
#         https://openreview.net/forum?id=ryQu7f-RZ
#     """

#     def __init__(self, params,
#                  lr=1e-3, bias_correction=True,
#                  betas=(0.9, 0.999), eps=1e-8,
#                  weight_decay=0., amsgrad=False):
#         global unicore_fused_adam
#         import importlib
#         unicore_fused_adam = importlib.import_module("unicore_fused_adam")

#         if amsgrad:
#             raise RuntimeError("FusedAdam does not support the AMSGrad variant.")
#         defaults = {
#             "lr": lr,
#             "bias_correction": bias_correction,
#             "betas": betas,
#             "eps": eps,
#             "weight_decay": weight_decay,
#         }
#         super().__init__(params, defaults)

#     @property
#     def supports_memory_efficient_fp16(self):
#         return True

#     @property
#     def supports_flat_params(self):
#         return True

#     @property
#     def supports_step_with_scale(self):
#         return True

#     def step(self, closure=None, scale=1.):
#         """Performs a single optimization step.
#         Arguments:
#             closure (callable, optional): A closure that reevaluates the model
#                 and returns the loss.
#             scale (float, optional): factor to divide gradient tensor values
#                 by before applying to weights. (default: 1)
#         """
#         loss = None
#         if closure is not None:
#             loss = closure()

#         for group in self.param_groups:
#             # compute combined scale factor for this group
#             combined_scale = scale
#             bias_correction = 1 if group.get("bias_correction", 1) else 0

#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 grad = p.grad.data
#                 if grad.is_sparse:
#                     raise RuntimeError(
#                         "FusedAdam does not support sparse gradients, "
#                         "please consider SparseAdam instead"
#                     )

#                 state = self.state[p]

#                 # State initialization
#                 if len(state) == 0:
#                     state["step"] = 0
#                     # Exponential moving average of gradient values
#                     state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float)
#                     # Exponential moving average of squared gradient values
#                     state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float)
#                 else:
#                     state["exp_avg"] = state["exp_avg"].to(dtype=torch.float)
#                     state["exp_avg_sq"] = state["exp_avg_sq"].to(dtype=torch.float)

#                 exp_avg = state["exp_avg"]
#                 exp_avg_sq = state["exp_avg_sq"]
#                 beta1, beta2 = group["betas"]

#                 state["step"] += 1

#                 with torch.cuda.device(p.device):
#                     unicore_fused_adam.adam(p.data,
#                                          exp_avg,
#                                          exp_avg_sq,
#                                          grad,
#                                          group["lr"],
#                                          beta1,
#                                          beta2,
#                                          group["eps"],
#                                          combined_scale,
#                                          state["step"],
#                                          bias_correction,
#                                          group["weight_decay"])

#         return loss


