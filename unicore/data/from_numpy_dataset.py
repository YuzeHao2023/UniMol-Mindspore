# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms  # 替换torch为mindspore
from functools import lru_cache

from . import BaseWrapperDataset


class FromNumpyDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        # 替换torch.from_numpy为mindspore.Tensor，功能一致（将numpy数组转换为张量）
        return ms.Tensor(self.dataset[idx])
# import torch
# from functools import lru_cache

# from . import BaseWrapperDataset


# class FromNumpyDataset(BaseWrapperDataset):
#     def __init__(self, dataset):
#         super().__init__(dataset)

#     @lru_cache(maxsize=16)
#     def __getitem__(self, idx):
#         return torch.from_numpy(self.dataset[idx])


