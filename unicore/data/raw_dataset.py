# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import mindspore as ms
from functools import lru_cache
from . import UnicoreDataset


# 实现MindSpore版本的默认数据拼接函数，替代PyTorch的default_collate
def default_collate(batch):
    if not batch:
        return None
    elem = batch[0]
    # 处理MindSpore张量
    if isinstance(elem, ms.Tensor):
        return ms.ops.cat(batch)  # 张量拼接使用mindspore.ops.cat
    # 处理列表类型
    elif isinstance(elem, list):
        if isinstance(elem[0], ms.Tensor):
            return [default_collate([d[i] for d in batch]) for i in range(len(elem))]
        else:
            return batch
    # 处理字典类型
    elif isinstance(elem, dict):
        return {key: default_collate([d[key] for d in batch]) for key in elem}
    # 其他类型直接返回
    else:
        return batch


class RawLabelDataset(UnicoreDataset):
    def __init__(self, labels):
        super().__init__()
        self.labels = labels
    
    @lru_cache(maxsize=16)
    def __getitem__(self, index):
        return self.labels[index]

    def __len__(self):
        return len(self.labels)

    def collater(self, samples):
        # 替换torch.tensor为mindspore.Tensor
        return ms.Tensor(samples)


class RawArrayDataset(UnicoreDataset):

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
    
    @lru_cache(maxsize=16)
    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

    def collater(self, samples):
        if hasattr(self.dataset, 'collater'):
            return self.dataset.collater(samples)
        else:
            # 使用MindSpore版本的default_collate
            return default_collate(samples)


class RawNumpyDataset(UnicoreDataset):

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    @lru_cache(maxsize=16)
    def __getitem__(self, index):
        # 替换torch.from_numpy为mindspore.Tensor（直接从numpy数组创建Tensor）
        return ms.Tensor(self.dataset[index])

    def __len__(self):
        return len(self.dataset)

    def collater(self, samples):
        if hasattr(self.dataset, 'collater'):
            return self.dataset.collater(samples)
        else:
            # 使用MindSpore版本的default_collate
            return default_collate(samples)
# import torch
# from torch.utils.data.dataloader import default_collate
# from functools import lru_cache
# from . import UnicoreDataset


# class RawLabelDataset(UnicoreDataset):
#     def __init__(self, labels):
#         super().__init__()
#         self.labels = labels
    
#     @lru_cache(maxsize=16)
#     def __getitem__(self, index):
#         return self.labels[index]

#     def __len__(self):
#         return len(self.labels)

#     def collater(self, samples):
#         return torch.tensor(samples)


# class RawArrayDataset(UnicoreDataset):

#     def __init__(self, dataset):
#         super().__init__()
#         self.dataset = dataset
    
#     @lru_cache(maxsize=16)
#     def __getitem__(self, index):
#         return self.dataset[index]

#     def __len__(self):
#         return len(self.dataset)

#     def collater(self, samples):
#         if hasattr(self.dataset, 'collater'):
#             return self.dataset.collater(samples)
#         else:
#             return default_collate(samples)


# class RawNumpyDataset(UnicoreDataset):

#     def __init__(self, dataset):
#         super().__init__()
#         self.dataset = dataset

#     @lru_cache(maxsize=16)
#     def __getitem__(self, index):
#         return torch.from_numpy(self.dataset[index])

#     def __len__(self):
#         return len(self.dataset)

#     def collater(self, samples):
#         if hasattr(self.dataset, 'collater'):
#             return self.dataset.collater(samples)
#         else:
#             return default_collate(samples)
