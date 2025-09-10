# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import numpy as np
import mindspore as ms  # 替换PyTorch为MindSpore

from . import BaseWrapperDataset


class NumelDataset(BaseWrapperDataset):
    def __init__(self, dataset, reduce=False):
        super().__init__(dataset)
        self.reduce = reduce

    def __getitem__(self, index):
        item = self.dataset[index]
        if ms.is_tensor(item):  # 替换torch.is_tensor为mindspore.is_tensor
            return item.numel()  # MindSpore张量的numel()方法，替代torch.numel()
        else:
            return np.size(item)  # numpy操作保持不变

    def __len__(self):
        return len(self.dataset)

    def collater(self, samples):
        if self.reduce:
            return sum(samples)
        else:
            return ms.Tensor(samples)  # 替换torch.tensor为mindspore.Tensor
# import numpy as np
# import torch

# from . import BaseWrapperDataset


# class NumelDataset(BaseWrapperDataset):
#     def __init__(self, dataset, reduce=False):
#         super().__init__(dataset)
#         self.reduce = reduce

#     def __getitem__(self, index):
#         item = self.dataset[index]
#         if torch.is_tensor(item):
#             return torch.numel(item)
#         else:
#             return np.size(item)

#     def __len__(self):
#         return len(self.dataset)

#     def collater(self, samples):
#         if self.reduce:
#             return sum(samples)
#         else:
#             return torch.tensor(samples)
