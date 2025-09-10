# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import contextlib
import logging

import numpy as np
import mindspore as ms  # 替换torch为mindspore
from mindspore import ops  # 导入MindSpore算子库


logger = logging.getLogger(__name__)


def collate_tokens(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of 1d tensors into a padded 2d tensor."""
    # 替换v.size(0)为v.shape[0]（获取张量第一维长度）
    size = max(v.shape[0] for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    
    # 替换torch.Tensor.new()创建同类型张量：MindSpore通过指定dtype实现
    # 先获取原张量数据类型，再创建填充pad_idx的新张量
    dtype = values[0].dtype
    res = ms.Tensor(np.full((len(values), size), pad_idx, dtype=np.int64), dtype=dtype)

    def copy_tensor(src, dst):
        assert dst.size == src.size  # MindSpore中用size属性（总元素数）替代numel()
        dst.assign(src)  # 替换torch.copy_()为MindSpore的assign()方法

    for i, v in enumerate(values):
        # 调整切片逻辑，保持与原逻辑一致
        if left_pad:
            copy_tensor(v, res[i, size - len(v):])  # MindSpore用逗号分隔维度
        else:
            copy_tensor(v, res[i, :len(v)])
    return res


def collate_tokens_2d(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of 2d tensors into a padded 3d tensor."""
    size = max(v.shape[0] for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    
    # 创建三维填充张量
    dtype = values[0].dtype
    res = ms.Tensor(np.full((len(values), size, size), pad_idx, dtype=np.int64), dtype=dtype)

    def copy_tensor(src, dst):
        assert dst.size == src.size
        dst.assign(src)

    for i, v in enumerate(values):
        if left_pad:
            # 2D张量的切片逻辑
            copy_tensor(v, res[i, size - len(v):, size - len(v):])
        else:
            copy_tensor(v, res[i, :len(v), :len(v)])
    return res


def collate_dict(
    values,
    dim=0,
):
    if len(values) <= 0:
        return values
    ret = {}
    keys = values[0].keys()
    for key in keys:
        # 替换torch.stack为mindspore.stack（映射表中功能一致）
        ret[key] = ops.stack([v[key] for v in values], axis=dim)  # MindSpore用axis参数
    return ret


def str_hash(text: str):
    hash_val = 0
    for ch in text:
        hash_val = (hash_val * 281 ^ ord(ch) * 997) & 0xFFFFFFFF
    return hash_val


@contextlib.contextmanager
def numpy_seed(seed, *addl_seeds, key=None):
    """Context manager which seeds the NumPy PRNG with the specified seed and
    restores the state afterward"""
    if seed is None:
        yield
        return
    def check_seed(s):
        assert type(s) == int or type(s) == np.int32 or type(s) == np.int64
    check_seed(seed)
    if len(addl_seeds) > 0:
        for s in addl_seeds:
            check_seed(s)
        seed = int(hash((seed, *addl_seeds)) % 1e8)
    if key is not None:
        seed = int(hash((seed, str_hash(key))) % 1e8)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def batch_by_size(
    indices,
    batch_size=None,
    required_batch_size_multiple=1,
):
    """
    Yield mini-batches of indices bucketed by size. Batches may contain
    sequences of different lengths.

    Args:
        indices (List[int]): ordered list of dataset indices
        batch_size (int, optional): max number of sentences in each
            batch (default: None).
        required_batch_size_multiple (int, optional): require batch size to
            be less than N or a multiple of N (default: 1).
    """

    batch_size = batch_size if batch_size is not None else 1
    bsz_mult = required_batch_size_multiple

    step = ((batch_size + bsz_mult - 1) // bsz_mult) * bsz_mult

    if not isinstance(indices, np.ndarray):
        indices = np.fromiter(indices, dtype=np.int64, count=-1)

    num_batches = (len(indices) + step - 1) // step
    steps = np.arange(num_batches - 1) + 1
    steps *= step
    batch_indices = np.split(indices, steps)
    assert len(batch_indices) == num_batches
    # validation or test data size is smaller than a mini-batch size in some downstream tasks.
    assert batch_indices[0].shape[0] <= step
    return batch_indices
# import contextlib
# import logging

# import numpy as np
# import torch


# logger = logging.getLogger(__name__)


# def collate_tokens(
#     values,
#     pad_idx,
#     left_pad=False,
#     pad_to_length=None,
#     pad_to_multiple=1,
# ):
#     """Convert a list of 1d tensors into a padded 2d tensor."""
#     size = max(v.size(0) for v in values)
#     size = size if pad_to_length is None else max(size, pad_to_length)
#     if pad_to_multiple != 1 and size % pad_to_multiple != 0:
#         size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
#     res = values[0].new(len(values), size).fill_(pad_idx)

#     def copy_tensor(src, dst):
#         assert dst.numel() == src.numel()
#         dst.copy_(src)

#     for i, v in enumerate(values):
#         copy_tensor(v, res[i][size - len(v) :] if left_pad else res[i][: len(v)])
#     return res


# def collate_tokens_2d(
#     values,
#     pad_idx,
#     left_pad=False,
#     pad_to_length=None,
#     pad_to_multiple=1,
# ):
#     """Convert a list of 1d tensors into a padded 2d tensor."""
#     size = max(v.size(0) for v in values)
#     size = size if pad_to_length is None else max(size, pad_to_length)
#     if pad_to_multiple != 1 and size % pad_to_multiple != 0:
#         size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
#     res = values[0].new(len(values), size, size).fill_(pad_idx)

#     def copy_tensor(src, dst):
#         assert dst.numel() == src.numel()
#         dst.copy_(src)

#     for i, v in enumerate(values):
#         copy_tensor(v, res[i][size - len(v):, size - len(v):] if left_pad else res[i][:len(v), :len(v)])
#     return res


# def collate_dict(
#     values,
#     dim=0,
# ):
#     if len(values) <= 0:
#         return values
#     ret = {}
#     keys = values[0].keys()
#     for key in keys:
#         ret[key] = torch.stack([v[key] for v in values], dim=dim)
#     return ret


# def str_hash(text:str):
#   hash=0
#   for ch in text:
#     hash = ( hash*281  ^ ord(ch)*997) & 0xFFFFFFFF
#   return hash


# @contextlib.contextmanager
# def numpy_seed(seed, *addl_seeds, key=None):
#     """Context manager which seeds the NumPy PRNG with the specified seed and
#     restores the state afterward"""
#     if seed is None:
#         yield
#         return
#     def check_seed(s):
#         assert type(s) == int or type(s) == np.int32 or type(s) == np.int64
#     check_seed(seed)
#     if len(addl_seeds) > 0:
#         for s in addl_seeds:
#             check_seed(s)
#         seed = int(hash((seed, *addl_seeds)) % 1e8)
#     if key is not None:
#         seed = int(hash((seed, str_hash(key))) % 1e8)
#     state = np.random.get_state()
#     np.random.seed(seed)
#     try:
#         yield
#     finally:
#         np.random.set_state(state)


# def batch_by_size(
#     indices,
#     batch_size=None,
#     required_batch_size_multiple=1,
# ):
#     """
#     Yield mini-batches of indices bucketed by size. Batches may contain
#     sequences of different lengths.

#     Args:
#         indices (List[int]): ordered list of dataset indices
#         batch_size (int, optional): max number of sentences in each
#             batch (default: None).
#         required_batch_size_multiple (int, optional): require batch size to
#             be less than N or a multiple of N (default: 1).
#     """

#     batch_size = batch_size if batch_size is not None else 1
#     bsz_mult = required_batch_size_multiple

#     step = ((batch_size + bsz_mult - 1) // bsz_mult) * bsz_mult

#     if not isinstance(indices, np.ndarray):
#         indices = np.fromiter(indices, dtype=np.int64, count=-1)

#     num_batches = (len(indices) + step - 1) // step
#     steps = np.arange(num_batches - 1) + 1
#     steps *= step
#     batch_indices = np.split(indices, steps)
#     assert len(batch_indices) == num_batches
#     # validation or test data size is smaller than a mini-batch size in some downstream tasks.
#     assert batch_indices[0].shape[0] <= step
#     return batch_indices
