# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
import numbers
from mindspore import Parameter, ops, Tensor
from mindspore.common.initializer import initializer, One, Zero
from mindspore.nn import Cell

try:
    import unicore_fused_layernorm
    import unicore_fused_layernorm_backward_gamma_beta
    HAS_LAYER_NORM = True
except:
    print("fused_layer_norm is not installed correctly")
    HAS_LAYER_NORM = False

# 检查设备是否支持融合层归一化
device_target = ms.get_context("device_target")
if device_target not in ("GPU", "Ascend"):
    HAS_LAYER_NORM = False
else:
    HAS_LAYER_NORM = HAS_LAYER_NORM and device_target == "GPU"  # 仅GPU支持


class FusedLayerNormFastOp(Cell):
    """基于nn.Cell实现的融合层归一化算子（自带反向传播）"""
    def __init__(self):
        super().__init__()
        # 保存正向计算的中间变量（供反向传播使用）
        self.mean = None
        self.invvar = None
        self.input_ = None
        self.weight_ = None
        self.bias_ = None
        self.normalized_shape = None
        self.eps = None

    def construct(self, input, weight, bias, normalized_shape, eps):
        # 正向计算逻辑
        input = input.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        output, mean, invvar = unicore_fused_layernorm.forward(
            input, normalized_shape, weight, bias, eps)
        # 保存中间变量（反向传播需要）
        self.mean = mean
        self.invvar = invvar
        self.input_ = input
        self.weight_ = weight
        self.bias_ = bias
        self.normalized_shape = normalized_shape
        self.eps = eps
        return output

    def bprop(self, input, weight, bias, normalized_shape, eps, out, grad_output):
        """定义反向传播（替代RegisterGradient）"""
        # 从正向保存的变量中获取所需数据
        mean = self.mean
        invvar = self.invvar
        input_ = self.input_
        weight_ = self.weight_
        bias_ = self.bias_
        normalized_shape = self.normalized_shape
        eps = self.eps

        # 计算各输入的梯度
        grad_input = unicore_fused_layernorm.backward(
            grad_output.contiguous(), mean, invvar,
            input_, normalized_shape, weight_, bias_, eps)
        grad_weight, grad_bias = unicore_fused_layernorm_backward_gamma_beta.backward(
            grad_output.contiguous(), mean, invvar,
            input_, normalized_shape, weight_, bias_, eps)
        
        # 返回梯度（与输入参数一一对应，多余参数返回0梯度）
        return (grad_input, grad_weight, grad_bias, 
                Tensor(0.0, dtype=ms.float32),  # normalized_shape的梯度（无意义，返回0）
                Tensor(0.0, dtype=ms.float32))  # eps的梯度（无意义，返回0）


FUSED_LAYER_NORM_SUPPORT_DIM = {64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2560, 5120}


class LayerNorm(Cell):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super(LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps
        assert elementwise_affine, "MindSpore LayerNorm here requires elementwise_affine=True"
        
        # 初始化权重和偏置
        self.weight = Parameter(initializer(One(), normalized_shape), name="weight")
        self.bias = Parameter(initializer(Zero(), normalized_shape), name="bias")
        
        # 定义普通LayerNorm函数（使用原生接口）
        def ms_layer_norm(input):
            return ops.layer_norm(
                input, self.normalized_shape, self.weight.astype(input.dtype), 
                self.bias.astype(input.dtype), self.eps
            )
        
        # 定义融合LayerNorm函数（使用自定义Cell算子）
        def fused_layer_norm(input):
            if device_target == "GPU":
                fused_op = FusedLayerNormFastOp()
                return fused_op(
                    input, self.weight.astype(input.dtype), self.bias.astype(input.dtype),
                    self.normalized_shape, self.eps
                )
            else:
                return ms_layer_norm(input)
        
        # 根据支持情况选择函数
        if HAS_LAYER_NORM and normalized_shape[0] in FUSED_LAYER_NORM_SUPPORT_DIM:
            self.func = fused_layer_norm
        else:
            self.func = ms_layer_norm

    def reset_parameters(self):
        """重置参数"""
        self.weight.set_data(initializer(One(), self.weight.shape))
        self.bias.set_data(initializer(Zero(), self.bias.shape))

    def construct(self, input):
        """前向计算接口"""
        return self.func(input)

    def extra_repr(self):
        return f'{self.normalized_shape}, eps={self.eps}, elementwise_affine=True'
# import torch
# import numbers
# from torch.nn.parameter import Parameter
# from torch.nn import init
# from torch.nn import functional as F

# try:
#     import unicore_fused_layernorm
#     import unicore_fused_layernorm_backward_gamma_beta
#     HAS_LAYER_NORM = True
# except:
#     print("fused_layer_norm is not installed corrected")
#     HAS_LAYER_NORM = False

# if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 7:
#     HAS_LAYER_NORM = False

# class FusedLayerNormFastFunction(torch.autograd.Function):
#   @staticmethod
#   def forward(ctx, input, weight, bias, normalized_shape, eps):
#     ctx.normalized_shape = normalized_shape
#     ctx.eps = eps
#     input = input.contiguous()
#     weight = weight.contiguous()
#     bias = bias.contiguous()
#     output, mean, invvar = unicore_fused_layernorm.forward(
#         input, ctx.normalized_shape, weight, bias, ctx.eps)
#     ctx.save_for_backward(input, weight, bias, mean, invvar)
#     return output
#   @staticmethod
#   def backward(ctx, grad_output):
#     input_, weight_, bias_, mean, invvar = ctx.saved_tensors
#     grad_input = grad_weight = grad_bias = None
#     grad_input = unicore_fused_layernorm.backward(
#         grad_output.contiguous(), mean, invvar,
#         input_, ctx.normalized_shape,
#         weight_, bias_, ctx.eps)
#     grad_weight, grad_bias = unicore_fused_layernorm_backward_gamma_beta.backward(
#         grad_output.contiguous(), mean, invvar,
#         input_, ctx.normalized_shape,
#         weight_, bias_, ctx.eps)
#     return grad_input, grad_weight, grad_bias, None, None

# FUSED_LAYER_NORM_SUPPORT_DIM = set([64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 2560, 5120])

# class LayerNorm(torch.nn.Module):
#     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
#         super(LayerNorm, self).__init__()
#         if isinstance(normalized_shape, numbers.Integral):
#             normalized_shape = (normalized_shape,)
#         self.normalized_shape = torch.Size(normalized_shape)
#         self.eps = eps
#         assert elementwise_affine
#         self.weight = Parameter(torch.Tensor(*normalized_shape))
#         self.bias = Parameter(torch.Tensor(*normalized_shape))
#         self.reset_parameters()
#         def torch_layer_norm(input):
#             return F.layer_norm(
#                 input, self.normalized_shape, self.weight.type(input.dtype), self.bias.type(input.dtype), self.eps)
#         def fused_layer_norm(input):
#             if input.is_cuda:
#                 return FusedLayerNormFastFunction.apply(
#                     input, self.weight.type(input.dtype), self.bias.type(input.dtype), self.normalized_shape, self.eps)
#             else:
#                 return F.layer_norm(
#                     input, self.normalized_shape, self.weight.type(input.dtype), self.bias.type(input.dtype), self.eps)
#         self.func = torch_layer_norm if (not HAS_LAYER_NORM or normalized_shape[0] not in FUSED_LAYER_NORM_SUPPORT_DIM) else fused_layer_norm

#     def reset_parameters(self):
#         init.ones_(self.weight)
#         init.zeros_(self.bias)

#     def forward(self, input):
#         return self.func(input)

#     def extra_repr(self):
#         return '{normalized_shape}, eps={eps}, ' \
#             'elementwise_affine=True'.format(**self.__dict__)
