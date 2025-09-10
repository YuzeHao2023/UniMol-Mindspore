# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
A modified version of the legacy DistributedDataParallel module that uses c10d
communication primitives. This version is simpler than the latest PyTorch
version and is useful for debugging. Notably it does not overlap gradient
communication with the backward pass, which makes it slower but more robust
than the PyTorch version.

This version also supports the *no_sync* context manager, which allows faster
training with `--update-freq`.
"""
from collections import OrderedDict
from contextlib import contextmanager

import mindspore as ms
from mindspore import nn, ops
# 单卡环境移除分布式通信相关导入（注释掉）
# from mindspore.communication import all_reduce
# from mindspore.parallel._utils import _get_device_num

from unicore.distributed import utils


class LegacyDistributedDataParallel(nn.Cell):
    """Implements distributed data parallelism at the cell level.

    适配单卡Ascend NPU环境：移除多卡并行逻辑，保留单卡运行核心逻辑
    """

    # 单卡环境无需process_group参数（注释原参数）
    def __init__(self, cell,  # process_group, 
                 buffer_size=2** 28):
        super().__init__()

        self.cell = cell
        # 单卡环境无需通信组（注释掉）
        # self.process_group = process_group
        # 单卡环境世界大小固定为1（注释原多卡逻辑）
        # self.world_size = _get_device_num()  # 获取世界大小，对应PyTorch的get_world_size
        self.world_size = 1  # 单卡环境

        # 保留缓冲区大小计算（单卡下仅作兼容）
        self.buffer_size = min(buffer_size, sum(p.size for p in cell.get_parameters()))
        self.buffer = None

        # 单卡环境无需累积梯度同步（保留属性，注释原逻辑说明）
        self.accumulate_grads = False  # 控制是否累积梯度，单卡环境下无实际意义

        # 单卡环境无需按设备分组（注释原多卡分组逻辑）
        # 按设备分组参数（多卡逻辑）
        # paramlists = OrderedDict()
        # for param in self.cell.get_parameters():
        #     device = param.device_info  # 获取参数所在设备，对应PyTorch的param.device
        #     if paramlists.get(device) is None:
        #         paramlists[device] = []
        #     paramlists[device] += [param]
        # self.per_device_params = list(paramlists.values())
        
        # 单卡环境：所有参数在同一设备，直接收集需要梯度的参数
        self.per_device_params = [[param for param in cell.get_parameters() if param.requires_grad]]

    @contextmanager
    def no_sync(self):
        """A context manager to disable gradient synchronization.
        单卡环境无需同步逻辑，保留空实现
        """
        # 多卡逻辑（注释掉）
        # old_accumulate_grads = self.accumulate_grads
        # self.accumulate_grads = True
        yield
        # self.accumulate_grads = old_accumulate_grads

    def construct(self, *inputs, **kwargs):  # MindSpore中用construct替代forward
        return self.cell(*inputs, **kwargs)

    def all_reduce_params(self, params):
        """单卡环境无需梯度同步，仅确保梯度存在"""
        if self.accumulate_grads:
            return
        
        # 多卡缓冲区及all-reduce逻辑（注释掉）
        # buffer = self.buffer
        # nonzero_buffer = False
        # if len(params) > 1:
        #     offset = 0
        #     for p in params:
        #         sz = p.size  # 替代numel()，获取参数元素数量
        #         if p.grad is not None:
        #             # 复制梯度到缓冲区，reshape替代view
        #             buffer[offset : offset + sz] = p.grad.reshape(-1)
        #             nonzero_buffer = True
        #         else:
        #             buffer[offset : offset + sz] = 0  # 零初始化
        #         offset += sz
        # else:
        #     # 单个梯度的all-reduce
        #     p = params[0]
        #     if p.grad is not None:
        #         buffer = p.grad
        #         nonzero_buffer = True
        #     elif p.size <= self.buffer.size:
        #         buffer = buffer[: p.size]
        #         buffer = ops.zeros_like(buffer)  # 替代torch.zeros_like
        #     else:
        #         buffer = ops.zeros_like(p)  # 替代torch.zeros_like

        # if nonzero_buffer:
        #     buffer = buffer / self.world_size  # 除以世界大小

        # # 执行all-reduce操作，对应PyTorch的all_reduce（单卡无需）
        # all_reduce(buffer, group=self.process_group)

        # # 将all-reduce后的梯度复制回原参数（单卡无需）
        # offset = 0
        # for p in params:
        #     sz = p.size
        #     if p.grad is not None:
        #         # reshape替代view_as
        #         p.grad = buffer[offset : offset + sz].reshape(p.shape)
        #     else:
        #         # 克隆梯度，替代clone()
        #         p.grad = buffer[offset : offset + sz].reshape(p.shape).copy()
        #     offset += sz

        # 单卡逻辑：确保每个参数都有梯度（无同步操作）
        for p in params:
            if p.grad is None:
                p.grad = ops.zeros_like(p)  # 初始化零梯度

    def all_reduce_grads(self):
        """
        This function must be called explicitly after backward to reduce
        gradients.
        单卡环境无需梯度同步，仅处理本地梯度
        """

        def reduction_fn():
            if self.accumulate_grads:
                return

            # 单卡环境初始化缓冲区（仅作兼容，实际很少使用）
            if self.buffer is None and self.per_device_params:
                first_param = next(param for param in self.cell.get_parameters() if param.requires_grad)
                self.buffer = ms.Tensor(shape=(self.buffer_size,), dtype=first_param.dtype)  # 单卡无需指定device

            for params in self.per_device_params:
                # 多卡按桶进行梯度all-reduce逻辑（注释掉）
                # offset = 0
                # buffered_params = []
                # for param in params:
                #     if not param.requires_grad:
                #         continue
                #     if param.grad is None:
                #         param.grad = ops.zeros_like(param)  # 替代torch.zeros_like

                #     if hasattr(param, "expert"):
                #         # 跳过非共享参数的梯度同步
                #         continue

                #     if param.grad.requires_grad:
                #         raise RuntimeError(
                #             "DistributedDataParallel only works "
                #             "with gradients that don't require "
                #             "grad"
                #         )
                #     sz = param.size
                #     if sz > self.buffer.size:
                #         # 大参数直接进行all-reduce
                #         self.all_reduce_params([param])
                #     else:
                #         if offset + sz > self.buffer.size:
                #             self.all_reduce_params(buffered_params)
                #             offset = 0
                #             buffered_params.clear()
                #         buffered_params.append(param)
                #         offset += sz

                # if len(buffered_params) > 0:
                #     self.all_reduce_params(buffered_params)

                # 单卡逻辑：直接处理所有参数梯度（无需分桶）
                for param in params:
                    if not param.requires_grad:
                        continue
                    if param.grad is None:
                        param.grad = ops.zeros_like(param)  # 确保梯度存在
                    
                    if hasattr(param, "expert"):
                        continue  # 保留过滤逻辑
                    
                    if param.grad.requires_grad:
                        raise RuntimeError("单卡环境下梯度不应需要梯度")

        reduction_fn()
# from collections import OrderedDict
# from contextlib import contextmanager

# import torch
# from torch import nn

# from unicore.distributed import utils


# class LegacyDistributedDataParallel(nn.Module):
#     """Implements distributed data parallelism at the module level.

#     A simplified version of :class:`torch.nn.parallel.DistributedDataParallel`.
#     This version uses a c10d process group for communication and does not
#     broadcast buffers.

#     Args:
#         module (~torch.nn.Module): module to be parallelized
#         process_group: the c10d process group to be used for distributed data
#             parallel all-reduction.
#         buffer_size (int, optional): number of elements to buffer before
#             performing all-reduce (default: 256M).
#     """

#     def __init__(self, module, process_group, buffer_size=2 ** 28):
#         super().__init__()

#         self.module = module
#         self.process_group = process_group
#         self.world_size = utils.get_world_size(self.process_group)

#         # Never use a bigger buffer than the number of model params
#         self.buffer_size = min(buffer_size, sum(p.numel() for p in module.parameters()))
#         self.buffer = None

#         # We can also forcibly accumulate grads locally and only do the
#         # all-reduce at some later time
#         self.accumulate_grads = False

#         # make per-device lists of parameters
#         paramlists = OrderedDict()
#         for param in self.module.parameters():
#             device = param.device
#             if paramlists.get(device) is None:
#                 paramlists[device] = []
#             paramlists[device] += [param]
#         self.per_device_params = list(paramlists.values())

#     @contextmanager
#     def no_sync(self):
#         """A context manager to disable gradient synchronization."""
#         old_accumulate_grads = self.accumulate_grads
#         self.accumulate_grads = True
#         yield
#         self.accumulate_grads = old_accumulate_grads

#     def forward(self, *inputs, **kwargs):
#         return self.module(*inputs, **kwargs)

#     def all_reduce_params(self, params):
#         if self.accumulate_grads:
#             return
#         buffer = self.buffer
#         nonzero_buffer = False
#         if len(params) > 1:
#             offset = 0
#             for p in params:
#                 sz = p.numel()
#                 if p.grad is not None:
#                     buffer[offset : offset + sz].copy_(p.grad.data.view(-1))
#                     nonzero_buffer = True
#                 else:
#                     buffer[offset : offset + sz].zero_()
#                 offset += sz
#         else:
#             # we only have a single grad to all-reduce
#             p = params[0]
#             if p.grad is not None:
#                 buffer = p.grad.data
#                 nonzero_buffer = True
#             elif p.numel() <= self.buffer.numel():
#                 buffer = buffer[: p.numel()]
#                 buffer.zero_()
#             else:
#                 buffer = torch.zeros_like(p)

#         if nonzero_buffer:
#             buffer.div_(self.world_size)

#         utils.all_reduce(buffer, self.process_group)

#         # copy all-reduced grads back into their original place
#         offset = 0
#         for p in params:
#             sz = p.numel()
#             if p.grad is not None:
#                 p.grad.data.copy_(buffer[offset : offset + sz].view_as(p))
#             else:
#                 p.grad = buffer[offset : offset + sz].view_as(p).clone()
#             offset += sz

#     def all_reduce_grads(self):
#         """
#         This function must be called explicitly after backward to reduce
#         gradients. There is no automatic hook like c10d.
#         """

#         def reduction_fn():
#             # This function only needs to be called once
#             if self.accumulate_grads:
#                 return

#             if self.buffer is None:
#                 self.buffer = next(self.module.parameters()).new(self.buffer_size)
#             for params in self.per_device_params:
#                 # All-reduce the gradients in buckets
#                 offset = 0
#                 buffered_params = []
#                 for param in params:
#                     if not param.requires_grad:
#                         continue
#                     if param.grad is None:
#                         param.grad = torch.zeros_like(param)

#                     if hasattr(param, "expert"):
#                         # Skip gradient sync for unshared parameters
#                         continue

#                     if param.grad.requires_grad:
#                         raise RuntimeError(
#                             "DistributedDataParallel only works "
#                             "with gradients that don't require "
#                             "grad"
#                         )
#                     sz = param.numel()
#                     if sz > self.buffer.numel():
#                         # all-reduce big params directly
#                         self.all_reduce_params([param])
#                     else:
#                         if offset + sz > self.buffer.numel():
#                             self.all_reduce_params(buffered_params)
#                             offset = 0
#                             buffered_params.clear()
#                         buffered_params.append(param)
#                         offset += sz

#                 if len(buffered_params) > 0:
#                     self.all_reduce_params(buffered_params)

#         reduction_fn()