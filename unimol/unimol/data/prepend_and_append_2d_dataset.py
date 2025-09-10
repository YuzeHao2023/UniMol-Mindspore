# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
from functools import lru_cache
from unicore.data import BaseWrapperDataset


class PrependAndAppend2DDataset(BaseWrapperDataset):
    def __init__(self, dataset, token=None):
        super().__init__(dataset)
        self.token = token

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if self.token is not None:
            # 获取2D数据的高度和宽度（替换torch.size为mindspore的shape属性）
            h, w = item.shape[-2], item.shape[-1]
            # 创建填充指定token的新张量（替换torch.full为mindspore.ops.full，保持数据类型一致）
            new_item = ms.ops.full((h + 2, w + 2), self.token, dtype=item.dtype)
            # 将原始数据填充到新张量的中间区域
            new_item[1:-1, 1:-1] = item
            return new_item
        return item
# import torch
# from functools import lru_cache
# from unicore.data import BaseWrapperDataset


# class PrependAndAppend2DDataset(BaseWrapperDataset):
#     def __init__(self, dataset, token=None):
#         super().__init__(dataset)
#         self.token = token

#     @lru_cache(maxsize=16)
#     def __getitem__(self, idx):
#         item = self.dataset[idx]
#         if self.token is not None:
#             h, w = item.size(-2), item.size(-1)
#             new_item = torch.full((h + 2, w + 2), self.token).type_as(item)
#             new_item[1:-1, 1:-1] = item
#             return new_item
#         return item
