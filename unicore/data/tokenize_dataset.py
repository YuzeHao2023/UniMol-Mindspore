# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from functools import lru_cache

import mindspore as ms  # 替换torch导入为mindspore
from unicore.data import Dictionary
from . import BaseWrapperDataset


class TokenizeDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset: ms.dataset.Dataset,  # 替换PyTorch数据集类型为MindSpore数据集类型
        dictionary: Dictionary,
        max_seq_len: int = 512,
    ):
        self.dataset = dataset
        self.dictionary = dictionary
        self.max_seq_len = max_seq_len

    @lru_cache(maxsize=16)
    def __getitem__(self, index: int):
        raw_data = self.dataset[index]
        assert len(raw_data) < self.max_seq_len and len(raw_data) > 0
        # 替换torch.from_numpy为mindspore.Tensor，.long()对应指定dtype为int64
        return ms.Tensor(self.dictionary.vec_index(raw_data), dtype=ms.int64)
# from functools import lru_cache

# import torch
# from unicore.data import Dictionary
# from functools import lru_cache
# from . import BaseWrapperDataset


# class TokenizeDataset(BaseWrapperDataset):
#     def __init__(
#         self,
#         dataset: torch.utils.data.Dataset,
#         dictionary: Dictionary,
#         max_seq_len: int=512,
#     ):
#         self.dataset = dataset
#         self.dictionary = dictionary
#         self.max_seq_len = max_seq_len

#     @lru_cache(maxsize=16)
#     def __getitem__(self, index: int):
#         raw_data = self.dataset[index]
#         assert len(raw_data) < self.max_seq_len and len(raw_data) > 0
#         return torch.from_numpy(self.dictionary.vec_index(raw_data)).long()