# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
import numbers
from mindspore import Parameter, ops
from mindspore.nn import Cell
from mindspore.common.initializer import initializer, One


try:
    import unicore_fused_rmsnorm
    import unicore_fused_rmsnorm_backward_gamma
    HAS_RMS_NORM = True
except:
    print("fused_rms_norm is not installed correctly")
    HAS_RMS_NORM = False

# 适配MindSpore的设备检查：仅GPU支持融合RMSNorm（参考原逻辑）
device_target = ms.get_context("device_target")
if device_target != "GPU" or (device_target == "GPU" and not ms.cuda.is_available()):  # MindSpore中检查GPU可用性
    HAS_RMS_NORM = False


class FusedRMSNormFastOp(ms.nn.Cell):
    """MindSpore自定义融合RMSNorm算子，对应PyTorch的FusedRMSNormFastFunction"""
    @staticmethod
    def forward(ctx, input, weight, normalized_shape, eps):
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        input = input.contiguous()
        weight = weight.contiguous()
        output, invvar = unicore_fused_rmsnorm.forward(
            input, ctx.normalized_shape, weight, ctx.eps
        )
        ctx.save_for_backward(input, weight, invvar)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input_, weight_, invvar = ctx.saved_tensors
        grad_input = unicore_fused_rmsnorm.backward(
            grad_output.contiguous(),
            invvar,
            input_,
            ctx.normalized_shape,
            weight_,
            ctx.eps,
        )
        grad_weight = unicore_fused_rmsnorm_backward_gamma.backward(
            grad_output.contiguous(),
            invvar,
            input_,
            ctx.normalized_shape,
            weight_,
            ctx.eps,
        )
        return grad_input, grad_weight, None, None


FUSED_RMS_NORM_SUPPORT_DIM = {
    64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2560, 5120
}


class RMSNorm(Cell):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super(RMSNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape  # 替换torch.Size为元组（MindSpore中直接使用元组表示形状）
        self.eps = eps
        assert elementwise_affine, "MindSpore RMSNorm requires elementwise_affine=True"
        
        # 初始化权重参数（对应PyTorch的Parameter）
        self.weight = Parameter(initializer(One(), normalized_shape), name="weight")
        self.reset_parameters()

        # 定义普通RMSNorm函数（对应PyTorch的F.rms_norm）
        def ms_rms_norm(input):
            return ops.rms_norm(
                input,
                self.normalized_shape,
                self.weight.astype(input.dtype),
                self.eps
            )

        # 定义融合RMSNorm函数（使用自定义算子）
        def fused_rms_norm(input):
            if device_target == "GPU":  # 仅GPU使用融合算子（对应原input.is_cuda）
                return FusedRMSNormFastOp.apply(
                    input,
                    self.weight.astype(input.dtype),
                    self.normalized_shape,
                    self.eps,
                )
            else:
                return ms_rms_norm(input)

        # 根据支持情况选择函数（与原逻辑对齐）
        self.func = (
            ms_rms_norm
            if (
                not HAS_RMS_NORM
                or normalized_shape[0] not in FUSED_RMS_NORM_SUPPORT_DIM
            )
            else fused_rms_norm
        )

    def reset_parameters(self):
        """重置权重参数为1（对应PyTorch的init.ones_）"""
        self.weight.set_data(initializer(One(), self.weight.shape))

    def construct(self, input):
        """MindSpore前向计算接口（替代PyTorch的forward）"""
        return self.func(input)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine=True"
# import torch
# import numbers
# from torch.nn.parameter import Parameter
# from torch.nn import init
# from torch.nn import functional as F

# try:
#     import unicore_fused_rmsnorm
#     import unicore_fused_rmsnorm_backward_gamma

#     HAS_RMS_NORM = True
# except:
#     print("fused_rms_norm is not installed corrected")
#     HAS_RMS_NORM = False

# if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 7:
#     HAS_RMS_NORM = False


# class FusedRMSNormFastFunction(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, input, weight, normalized_shape, eps):
#         ctx.normalized_shape = normalized_shape
#         ctx.eps = eps
#         input = input.contiguous()
#         weight = weight.contiguous()
#         output, invvar = unicore_fused_rmsnorm.forward(
#             input, ctx.normalized_shape, weight, ctx.eps
#         )
#         ctx.save_for_backward(input, weight, invvar)
#         return output

#     @staticmethod
#     def backward(ctx, grad_output):
#         input_, weight_, invvar = ctx.saved_tensors
#         grad_input = grad_weight = None
#         grad_input = unicore_fused_rmsnorm.backward(
#             grad_output.contiguous(),
#             invvar,
#             input_,
#             ctx.normalized_shape,
#             weight_,
#             ctx.eps,
#         )
#         grad_weight = unicore_fused_rmsnorm_backward_gamma.backward(
#             grad_output.contiguous(),
#             invvar,
#             input_,
#             ctx.normalized_shape,
#             weight_,
#             ctx.eps,
#         )
#         return grad_input, grad_weight, None, None


# FUSED_RMS_NORM_SUPPORT_DIM = set(
#     [
#         64,
#         128,
#         192,
#         256,
#         320,
#         384,
#         512,
#         640,
#         768,
#         1024,
#         1280,
#         1536,
#         1792,
#         2048,
#         2560,
#         5120,
#     ]
# )


# class RMSNorm(torch.nn.Module):
#     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
#         super(RMSNorm, self).__init__()
#         if isinstance(normalized_shape, numbers.Integral):
#             normalized_shape = (normalized_shape,)
#         self.normalized_shape = torch.Size(normalized_shape)
#         self.eps = eps
#         assert elementwise_affine
#         self.weight = Parameter(torch.Tensor(*normalized_shape))
#         self.reset_parameters()

#         def torch_rms_norm(input):
#             return F.rms_norm(
#                 input,
#                 self.normalized_shape,
#                 self.weight.type(input.dtype),
#                 self.eps,
#             )

#         def fused_rms_norm(input):
#             if input.is_cuda:
#                 return FusedRMSNormFastFunction.apply(
#                     input,
#                     self.weight.type(input.dtype),
#                     self.normalized_shape,
#                     self.eps,
#                 )
#             else:
#                 return F.rms_norm(
#                     input,
#                     self.normalized_shape,
#                     self.weight.type(input.dtype),
#                     self.eps,
#                 )

#         self.func = (
#             torch_rms_norm
#             if (
#                 not HAS_RMS_NORM
#                 or normalized_shape[0] not in FUSED_RMS_NORM_SUPPORT_DIM
#             )
#             else fused_rms_norm
#         )

#     def reset_parameters(self):
#         init.ones_(self.weight)

#     def forward(self, input):
#         return self.func(input)

#     def extra_repr(self):
#         return "{normalized_shape}, eps={eps}, " "elementwise_affine=True".format(
#             **self.__dict__
#         )
