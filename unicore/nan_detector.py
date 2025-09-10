# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import logging
import mindspore as ms
import mindspore.ops as ops


logger = logging.getLogger(__name__)


class NanDetector:
    """
    Detects the first NaN or Inf in forward and/or backward pass and logs, together with the module name
    """

    def __init__(self, model, forward=True, backward=True):
        self.bhooks = []
        self.fhooks = []
        self.forward = forward
        self.backward = backward
        self.named_parameters = list(model.named_parameters())
        self.reset()

        for name, mod in model.named_modules():
            mod.__module_name = name  # 为模块添加名称属性
            self.add_hooks(mod)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        # 输出所有模型梯度范数以辅助调试
        norm = {}
        gradients = {}
        for name, param in self.named_parameters:
            if param.grad is not None:
                # MindSpore中计算L2范数，转换为float32
                grad_norm = ops.norm(param.grad, p=2).astype(ms.float32)
                norm[name] = grad_norm.asnumpy().item()  # 转换为Python数值
                if ops.isnan(grad_norm).any() or ops.isinf(grad_norm).any():
                    gradients[name] = param.grad

        if len(gradients) > 0:
            logger.info("Detected nan/inf grad norm, dumping norms...")
            logger.info(f"norms: {norm}")
            logger.info(f"gradients: {gradients}")

        self.close()

    def add_hooks(self, module):
        if self.forward:
            # MindSpore注册前向钩子，参数为(net, inputs, outputs)
            self.fhooks.append(module.register_forward_hook(self.fhook_fn))
        if self.backward:
            # MindSpore注册反向钩子，参数为(net, grad_inputs, grad_outputs)
            self.bhooks.append(module.register_backward_hook(self.bhook_fn))

    def reset(self):
        self.has_printed_f = False  # 前向已打印标记
        self.has_printed_b = False  # 反向已打印标记

    def _detect(self, tensor, name, backward):
        err = None
        # 检查浮点类型张量，且元素数量不少于2（单元素张量信息量少）
        if (
            ms.is_floating_point(tensor)
            and tensor.size().prod() >= 2  # MindSpore中用size().prod()替代numel()
        ):
            with ms.no_grad():  # MindSpore无梯度上下文
                if ops.isnan(tensor).any():
                    err = "NaN"
                elif ops.isinf(tensor).any():
                    err = "Inf"
        if err is not None:
            err = f"{err} detected in output of {name}, shape: {tensor.shape}, {'backward' if backward else 'forward'}"
        return err

    def _apply(self, module, inp, x, backward):
        if isinstance(x, ms.Tensor):
            # 处理输入（取第一个输入用于信息打印）
            if isinstance(inp, tuple) and len(inp) > 0:
                inp = inp[0]
            err = self._detect(x, module.__module_name, backward)
            if err is not None:
                # 前向传播时添加输入的最大/最小值信息
                if isinstance(inp, ms.Tensor) and not backward:
                    inp_max = ops.max(inp).asnumpy().item()
                    inp_min = ops.min(inp).asnumpy().item()
                    err += f" input max: {inp_max}, input min: {inp_min}"

                # 记录已打印状态，避免重复输出
                has_printed_attr = "has_printed_b" if backward else "has_printed_f"
                if not getattr(self, has_printed_attr):
                    logger.warning(err)
                    setattr(self, has_printed_attr, True)
        elif isinstance(x, dict):
            # 递归处理字典类型输出
            for v in x.values():
                self._apply(module, inp, v, backward)
        elif isinstance(x, (list, tuple)):
            # 递归处理列表/元组类型输出
            for v in x:
                self._apply(module, inp, v, backward)

    def fhook_fn(self, module, inp, output):
        """前向钩子函数"""
        if not self.has_printed_f:
            self._apply(module, inp, output, backward=False)

    def bhook_fn(self, module, grad_in, grad_out):
        """反向钩子函数（MindSpore中输入为梯度输入和梯度输出）"""
        if not self.has_printed_b:
            # 反向传播中检测梯度输出
            self._apply(module, grad_in, grad_out, backward=True)

    def close(self):
        """移除所有钩子"""
        for hook in self.fhooks + self.bhooks:
            hook.remove()
# import logging

# import torch


# logger = logging.getLogger(__name__)


# class NanDetector:
#     """
#     Detects the first NaN or Inf in forward and/or backward pass and logs, together with the module name
#     """

#     def __init__(self, model, forward=True, backward=True):
#         self.bhooks = []
#         self.fhooks = []
#         self.forward = forward
#         self.backward = backward
#         self.named_parameters = list(model.named_parameters())
#         self.reset()

#         for name, mod in model.named_modules():
#             mod.__module_name = name
#             self.add_hooks(mod)

#     def __enter__(self):
#         return self

#     def __exit__(self, exc_type, exc_value, exc_traceback):
#         # Dump out all model gnorms to enable better debugging
#         norm = {}
#         gradients = {}
#         for name, param in self.named_parameters:
#             if param.grad is not None:
#                 grad_norm = torch.norm(param.grad.data, p=2, dtype=torch.float32)
#                 norm[name] = grad_norm.item()
#                 if torch.isnan(grad_norm).any() or torch.isinf(grad_norm).any():
#                     gradients[name] = param.grad.data
#         if len(gradients) > 0:
#             logger.info("Detected nan/inf grad norm, dumping norms...")
#             logger.info(f"norms: {norm}")
#             logger.info(f"gradients: {gradients}")

#         self.close()

#     def add_hooks(self, module):
#         if self.forward:
#             self.fhooks.append(module.register_forward_hook(self.fhook_fn))
#         if self.backward:
#             self.bhooks.append(module.register_backward_hook(self.bhook_fn))

#     def reset(self):
#         self.has_printed_f = False
#         self.has_printed_b = False

#     def _detect(self, tensor, name, backward):
#         err = None
#         if (
#             torch.is_floating_point(tensor)
#             # single value tensors (like the loss) will not provide much info
#             and tensor.numel() >= 2
#         ):
#             with torch.no_grad():
#                 if torch.isnan(tensor).any():
#                     err = "NaN"
#                 elif torch.isinf(tensor).any():
#                     err = "Inf"
#         if err is not None:
#             err = f"{err} detected in output of {name}, shape: {tensor.shape}, {'backward' if backward else 'forward'}"
#         return err

#     def _apply(self, module, inp, x, backward):
#         if torch.is_tensor(x):
#             if isinstance(inp, tuple) and len(inp) > 0:
#                 inp = inp[0]
#             err = self._detect(x, module.__module_name, backward)
#             if err is not None:
#                 if torch.is_tensor(inp) and not backward:
#                     err += (
#                         f" input max: {inp.max().item()}, input min: {inp.min().item()}"
#                     )

#                 has_printed_attr = "has_printed_b" if backward else "has_printed_f"
#                 logger.warning(err)
#                 setattr(self, has_printed_attr, True)
#         elif isinstance(x, dict):
#             for v in x.values():
#                 self._apply(module, inp, v, backward)
#         elif isinstance(x, list) or isinstance(x, tuple):
#             for v in x:
#                 self._apply(module, inp, v, backward)

#     def fhook_fn(self, module, inp, output):
#         if not self.has_printed_f:
#             self._apply(module, inp, output, backward=False)

#     def bhook_fn(self, module, inp, output):
#         if not self.has_printed_b:
#             self._apply(module, inp, output, backward=True)

#     def close(self):
#         for hook in self.fhooks + self.bhooks:
#             hook.remove()
