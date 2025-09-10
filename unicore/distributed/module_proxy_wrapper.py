# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from mindspore import nn


class ModuleProxyWrapper(nn.Cell):
    """
    Wrap a DistributedDataParallel cell and forward requests for missing
    attributes to the cell wrapped by DDP (the twice-wrapped cell).
    Also forward calls to :func:`parameters_dict` and :func:`load_parameters`.

    Usage::

        cell.xyz = "hello world"
        wrapped_cell = nn.DistributedDataParallel(cell, **ddp_args)
        wrapped_cell = ModuleProxyWrapper(wrapped_cell)
        assert wrapped_cell.xyz == "hello world"
        assert wrapped_cell.parameters_dict().keys() == cell.parameters_dict().keys()

    Args:
        cell (nn.Cell): cell to wrap
    """

    def __init__(self, cell: nn.Cell):
        super().__init__()
        assert hasattr(cell, "cell"), \
            "ModuleProxyWrapper expects input to wrap another cell"  # MindSpore的DDP内部属性为cell，对应PyTorch的module
        self.cell = cell  # 这里用cell替代PyTorch的module，保持命名一致性

    def __getattr__(self, name):
        """Forward missing attributes to twice-wrapped cell."""
        try:
            # defer to nn.Cell's logic
            return super().__getattr__(name)
        except AttributeError:
            try:
                # forward to the once-wrapped cell
                return getattr(self.cell, name)
            except AttributeError:
                # forward to the twice-wrapped cell
                return getattr(self.cell.cell, name)  # 访问DDP内部包装的cell

    def parameters_dict(self, *args, **kwargs):
        """Forward to the twice-wrapped cell (MindSpore中对应state_dict的方法为parameters_dict)。"""
        return self.cell.cell.parameters_dict(*args, **kwargs)

    def load_parameters(self, *args, **kwargs):
        """Forward to the twice-wrapped cell (MindSpore中对应load_state_dict的方法为load_parameters)。"""
        return self.cell.cell.load_parameters(*args, **kwargs)

    def construct(self, *args, **kwargs):  # MindSpore中用construct替代forward
        return self.cell(*args, **kwargs)

    def bfloat16(self):
        return self.cell.cell.bfloat16()  # 转发类型转换方法到内部cell

    def half(self):
        return self.cell.cell.half()  # 转发类型转换方法到内部cell
# from torch import nn


# class ModuleProxyWrapper(nn.Module):
#     """
#     Wrap a DistributedDataParallel module and forward requests for missing
#     attributes to the module wrapped by DDP (the twice-wrapped module).
#     Also forward calls to :func:`state_dict` and :func:`load_state_dict`.

#     Usage::

#         module.xyz = "hello world"
#         wrapped_module = DistributedDataParallel(module, **ddp_args)
#         wrapped_module = ModuleProxyWrapper(wrapped_module)
#         assert wrapped_module.xyz == "hello world"
#         assert wrapped_module.state_dict().keys() == module.state_dict().keys()

#     Args:
#         module (nn.Module): module to wrap
#     """

#     def __init__(self, module: nn.Module):
#         super().__init__()
#         assert hasattr(module, "module"), \
#             "ModuleProxyWrapper expects input to wrap another module"
#         self.module = module

#     def __getattr__(self, name):
#         """Forward missing attributes to twice-wrapped module."""
#         try:
#             # defer to nn.Module's logic
#             return super().__getattr__(name)
#         except AttributeError:
#             try:
#                 # forward to the once-wrapped module
#                 return getattr(self.module, name)
#             except AttributeError:
#                 # forward to the twice-wrapped module
#                 return getattr(self.module.module, name)

#     def state_dict(self, *args, **kwargs):
#         """Forward to the twice-wrapped module."""
#         return self.module.module.state_dict(*args, **kwargs)

#     def load_state_dict(self, *args, **kwargs):
#         """Forward to the twice-wrapped module."""
#         return self.module.module.load_state_dict(*args, **kwargs)

#     def forward(self, *args, **kwargs):
#         return self.module(*args, **kwargs)

#     def bfloat16(self):
#         return self.module.module.bfloat16()

#     def half(self):
#         return self.module.module.half()
