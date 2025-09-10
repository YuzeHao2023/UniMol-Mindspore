# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import logging

import mindspore as ms
from mindspore.nn import Cell

# 移除分布式相关导入，因为单卡环境不需要
# 保留可能需要的ModuleProxyWrapper（如果存在）
try:
    from unicore.distributed import ModuleProxyWrapper
except ImportError:
    # 如果没有ModuleProxyWrapper，定义一个简单的替代类
    class ModuleProxyWrapper:
        def __init__(self, module):
            self.module = module
        
        def __getattr__(self, name):
            try:
                return getattr(self.module, name)
            except AttributeError:
                return getattr(self, name)


logger = logging.getLogger(__name__)

def DistributedUnicoreModel(args, model, process_group=None, device=None):
    """
    适配单卡Ascend NPU的模型包装，移除所有分布式相关代码
    
    Args:
        args: 配置参数
        model: 待包装的模型（MindSpore Cell）
        process_group: 分布式进程组（单卡环境中忽略）
        device: 设备信息（单卡环境中自动获取）
    """
    assert isinstance(model, Cell), "模型必须是MindSpore的Cell类型"
    
    # 单卡环境下不需要分布式包装，仅处理设备迁移
    if device is None:
        # 自动获取当前设备（Ascend环境）
        device_id = ms.get_context("device_id")
        device = f"Ascend:{device_id}"
    
    # 将模型迁移到目标设备
    model = model.to(device)
    
    # 日志提示当前为单卡模式
    logger.info(f"使用单卡Ascend模式，设备: {device}")
    
    # 如果需要保留包装器接口，使用ModuleProxyWrapper
    if 'ModuleProxyWrapper' in globals():
        return ModuleProxyWrapper(model)
    return model

# import logging

# import mindspore as ms
# from mindspore.nn import Cell
# from mindspore.nn import DistributedDataParallel

# from unicore.distributed import (
#     ModuleProxyWrapper, LegacyDistributedDataParallel  # 假设unicore中已有适配MindSpore的实现
# )


# logger = logging.getLogger(__name__)

# def DistributedUnicoreModel(args, model, process_group, device):
#     """
#     Wrap a *model* to support distributed data parallel training.

#     适配MindSpore的分布式模型包装，功能与原PyTorch版本一致。
#     """
#     assert isinstance(model, Cell), "模型必须是MindSpore的Cell类型"
    
#     if args.ddp_backend in {"c10d", "pytorch_ddp"}:
#         # 替换PyTorch的DistributedDataParallel为MindSpore的对应类
#         wrapped_model = DistributedDataParallel(
#             network=model.to(device),  # MindSpore中模型设备迁移使用to(device)
#             device_ids=[args.device_id],
#             output_device=args.device_id,
#             broadcast_buffers=args.broadcast_buffers,
#             bucket_cap_mb=args.bucket_cap_mb,
#             process_group=process_group,
#             find_unused_parameters=args.find_unused_parameters,
#         )
#         # 保留属性转发包装器
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
    
#     elif args.ddp_backend in {'apex'}:
#         # MindSpore不直接支持Apex，此处可根据实际需求替换为MindSpore的分布式实现
#         logger.warning("MindSpore暂不支持apex后端，已自动切换为原生DDP")
#         wrapped_model = DistributedDataParallel(
#             network=model.to(device),
#             device_ids=[args.device_id],
#             process_group=process_group,
#         )
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
    
#     elif args.ddp_backend in {"no_c10d", "legacy_ddp"}:
#         # 替换LegacyDistributedDataParallel为MindSpore兼容实现
#         wrapped_model = LegacyDistributedDataParallel(
#             network=model.to(device),
#             buffer_size=2 **28,
#             process_group=process_group,
#         )
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
    
#     else:
#         raise ValueError(f"未知的--ddp-backend: {args.ddp_backend}")

#     return wrapped_model
# import logging

# import torch
# import torch.nn as nn
# from torch.nn.parallel import DistributedDataParallel

# from unicore.distributed import (
#     ModuleProxyWrapper, LegacyDistributedDataParallel
# )


# logger = logging.getLogger(__name__)

# def DistributedUnicoreModel(args, model, process_group, device):
#     """
#     Wrap a *model* to support distributed data parallel training.

#     This is similar to the built-in DistributedDataParallel, but allows
#     additional configuration of the DistributedDataParallel class to
#     use, and also provides easier access to the wrapped model by
#     forwarding requests for missing attributes to the wrapped model.

#     Args:
#         args (argparse.Namespace): unicore args
#         model (BaseUnicoreModel): model to wrap
#         process_group: the c10d process group to be used for distributed data
#             parallel all-reduction.
#         device: device to move model to
#     """
#     assert isinstance(model, nn.Module)
#     if args.ddp_backend in {"c10d", "pytorch_ddp"}:
#         wrapped_model = DistributedDataParallel(
#             module=model.to(device),
#             device_ids=[args.device_id],
#             output_device=args.device_id,
#             broadcast_buffers=args.broadcast_buffers,
#             bucket_cap_mb=args.bucket_cap_mb,
#             process_group=process_group,
#             find_unused_parameters=args.find_unused_parameters,
#         )
#         # forward missing getattr and state_dict/load_state_dict to orig model
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
#     elif args.ddp_backend in {'apex'}:
#         import apex
#         wrapped_model = apex.parallel.DistributedDataParallel(
#             module=model.to(device)
#         )
#         # forward missing getattr and state_dict/load_state_dict to orig model
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
#     elif args.ddp_backend in {"no_c10d", "legacy_ddp"}:
#         wrapped_model = LegacyDistributedDataParallel(
#             module=model.to(device),
#             buffer_size=2 ** 28,
#             process_group=process_group,
#         )
#         # forward missing getattr and state_dict/load_state_dict to orig model
#         wrapped_model = ModuleProxyWrapper(wrapped_model)
#     else:
#         raise ValueError("Unknown --ddp-backend: " + args.ddp_backend)

#     return wrapped_model
