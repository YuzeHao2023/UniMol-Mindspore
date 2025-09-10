# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Dict, Optional

import mindspore as ms
from mindspore import Tensor, nn, ops
from .softmax_dropout import softmax_dropout  # 假设已适配为MindSpore版本


class SelfMultiheadAttention(nn.Cell):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        scaling_factor=1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.num_heads = num_heads
        self.dropout = dropout

        self.head_dim = embed_dim // num_heads
        assert (
            self.head_dim * num_heads == self.embed_dim
        ), "embed_dim must be divisible by num_heads"
        self.scaling = (self.head_dim * scaling_factor) ** -0.5

        # MindSpore中nn.Dense对应PyTorch的nn.Linear，has_bias对应bias参数
        self.in_proj = nn.Dense(embed_dim, embed_dim * 3, has_bias=bias)
        self.out_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)

    def construct(  # MindSpore中前向计算用construct替代forward
        self,
        query,
        key_padding_mask: Optional[Tensor] = None,
        attn_bias: Optional[Tensor] = None,
        return_attn: bool = False,
    ) -> Tensor:

        bsz, tgt_len, embed_dim = query.shape  # size()替换为shape
        assert embed_dim == self.embed_dim

        # chunk替换为split，dim替换为axis
        q, k, v = self.in_proj(query).split(3, axis=-1)

        # view替换为reshape，transpose替换为swapaxes，contiguous保持不变
        q = (
            q.reshape(bsz, tgt_len, self.num_heads, self.head_dim)
            .swapaxes(1, 2)
            .contiguous()
            .reshape(bsz * self.num_heads, -1, self.head_dim)
            * self.scaling
        )
        if k is not None:
            k = (
                k.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                .contiguous()
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )
        if v is not None:
            v = (
                v.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                .contiguous()
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )

        assert k is not None
        src_len = k.shape[1]  # size()替换为shape

        # 处理key_padding_mask的维度检查
        if key_padding_mask is not None and key_padding_mask.ndim == 0:  # dim替换为ndim
            key_padding_mask = None

        if key_padding_mask is not None:
            assert key_padding_mask.shape[0] == bsz
            assert key_padding_mask.shape[1] == src_len

        # torch.bmm替换为ops.bmm
        attn_weights = ops.bmm(q, k.swapaxes(1, 2))  # transpose替换为swapaxes

        assert list(attn_weights.shape) == [bsz * self.num_heads, tgt_len, src_len]

        if key_padding_mask is not None:
            # 掩码填充：masked_fill_替换为masked_fill（MindSpore非in-place操作）
            attn_weights = attn_weights.reshape(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2).astype(ms.bool_),  # torch.bool替换为ms.bool_
                ms.Tensor(float("-inf"), dtype=attn_weights.dtype)
            )
            attn_weights = attn_weights.reshape(bsz * self.num_heads, tgt_len, src_len)

        if not return_attn:
            attn = softmax_dropout(
                attn_weights, self.dropout, self.training, bias=attn_bias,
            )
        else:
            attn_weights += attn_bias
            attn = softmax_dropout(
                attn_weights, self.dropout, self.training, inplace=False,
            )

        o = ops.bmm(attn, v)
        assert list(o.shape) == [bsz * self.num_heads, tgt_len, self.head_dim]

        o = (
            o.reshape(bsz, self.num_heads, tgt_len, self.head_dim)
            .swapaxes(1, 2)
            .contiguous()
            .reshape(bsz, tgt_len, embed_dim)
        )
        o = self.out_proj(o)
        if not return_attn:
            return o
        else:
            return o, attn_weights, attn


class CrossMultiheadAttention(nn.Cell):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.1,
        bias=True,
        scaling_factor=1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.num_heads = num_heads
        self.dropout = dropout

        self.head_dim = embed_dim // num_heads
        assert (
            self.head_dim * num_heads == self.embed_dim
        ), "embed_dim must be divisible by num_heads"
        self.scaling = (self.head_dim * scaling_factor) ** -0.5

        # 替换nn.Linear为nn.Dense
        self.q_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        self.k_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        self.v_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)

        self.out_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)

    def construct(  # 前向计算接口替换为construct
        self,
        query,
        key,
        value,
        key_padding_mask: Optional[Tensor] = None,
        attn_bias: Optional[Tensor] = None,
    ) -> Tensor:

        bsz, tgt_len, embed_dim = query.shape  # size()替换为shape
        assert embed_dim == self.embed_dim

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = (
            q.reshape(bsz, tgt_len, self.num_heads, self.head_dim)
            .swapaxes(1, 2)
            .contiguous()
            .reshape(bsz * self.num_heads, -1, self.head_dim)
            * self.scaling
        )
        if k is not None:
            k = (
                k.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                .contiguous()
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )
        if v is not None:
            v = (
                v.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                .contiguous()
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )

        assert k is not None
        src_len = k.shape[1]  # size()替换为shape

        if key_padding_mask is not None and key_padding_mask.ndim == 0:  # dim替换为ndim
            key_padding_mask = None

        if key_padding_mask is not None:
            assert key_padding_mask.shape[0] == bsz
            assert key_padding_mask.shape[1] == src_len

        attn_weights = ops.bmm(q, k.swapaxes(1, 2))  # transpose替换为swapaxes，bmm替换为ops.bmm

        assert list(attn_weights.shape) == [bsz * self.num_heads, tgt_len, src_len]

        if key_padding_mask is not None:
            # 掩码填充处理
            attn_weights = attn_weights.reshape(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2).astype(ms.bool_),  # 类型转换适配
                ms.Tensor(float("-inf"), dtype=attn_weights.dtype)
            )
            attn_weights = attn_weights.reshape(bsz * self.num_heads, tgt_len, src_len)

        attn = softmax_dropout(attn_weights, self.dropout, self.training, bias=attn_bias)

        o = ops.bmm(attn, v)
        assert list(o.shape) == [bsz * self.num_heads, tgt_len, self.head_dim]

        o = (
            o.reshape(bsz, self.num_heads, tgt_len, self.head_dim)
            .swapaxes(1, 2)
            .contiguous()
            .reshape(bsz, tgt_len, embed_dim)
        )
        o = self.out_proj(o)
        return o
# from typing import Dict, Optional

# import torch
# from torch import Tensor, nn
# from .softmax_dropout import softmax_dropout


# class SelfMultiheadAttention(nn.Module):
#     def __init__(
#         self,
#         embed_dim,
#         num_heads,
#         dropout=0.1,
#         bias=True,
#         scaling_factor=1,
#     ):
#         super().__init__()
#         self.embed_dim = embed_dim

#         self.num_heads = num_heads
#         self.dropout = dropout

#         self.head_dim = embed_dim // num_heads
#         assert (
#             self.head_dim * num_heads == self.embed_dim
#         ), "embed_dim must be divisible by num_heads"
#         self.scaling = (self.head_dim * scaling_factor) ** -0.5

#         self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
#         self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

#     def forward(
#         self,
#         query,
#         key_padding_mask: Optional[Tensor] = None,
#         attn_bias: Optional[Tensor] = None,
#         return_attn: bool = False,
#     ) -> Tensor:

#         bsz, tgt_len, embed_dim = query.size()
#         assert embed_dim == self.embed_dim

#         q, k, v = self.in_proj(query).chunk(3, dim=-1)

#         q = (
#             q.view(bsz, tgt_len, self.num_heads, self.head_dim)
#             .transpose(1, 2)
#             .contiguous()
#             .view(bsz * self.num_heads, -1, self.head_dim)
#             * self.scaling
#         )
#         if k is not None:
#             k = (
#                 k.view(bsz, -1, self.num_heads, self.head_dim)
#                 .transpose(1, 2)
#                 .contiguous()
#                 .view(bsz * self.num_heads, -1, self.head_dim)
#             )
#         if v is not None:
#             v = (
#                 v.view(bsz, -1, self.num_heads, self.head_dim)
#                 .transpose(1, 2)
#                 .contiguous()
#                 .view(bsz * self.num_heads, -1, self.head_dim)
#             )

#         assert k is not None
#         src_len = k.size(1)

#         # This is part of a workaround to get around fork/join parallelism
#         # not supporting Optional types.
#         if key_padding_mask is not None and key_padding_mask.dim() == 0:
#             key_padding_mask = None

#         if key_padding_mask is not None:
#             assert key_padding_mask.size(0) == bsz
#             assert key_padding_mask.size(1) == src_len

#         attn_weights = torch.bmm(q, k.transpose(1, 2))

#         assert list(attn_weights.size()) == [bsz * self.num_heads, tgt_len, src_len]

#         if key_padding_mask is not None:
#             # don't attend to padding symbols
#             attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
#             attn_weights.masked_fill_(
#                 key_padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf")
#             )
#             attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

#         if not return_attn:
#             attn = softmax_dropout(
#                 attn_weights, self.dropout, self.training, bias=attn_bias,
#             )
#         else:
#             attn_weights += attn_bias
#             attn = softmax_dropout(
#                 attn_weights, self.dropout, self.training, inplace=False,
#             )

#         o = torch.bmm(attn, v)
#         assert list(o.size()) == [bsz * self.num_heads, tgt_len, self.head_dim]

#         o = (
#             o.view(bsz, self.num_heads, tgt_len, self.head_dim)
#             .transpose(1, 2)
#             .contiguous()
#             .view(bsz, tgt_len, embed_dim)
#         )
#         o = self.out_proj(o)
#         if not return_attn:
#             return o
#         else:
#             return o, attn_weights, attn


# class CrossMultiheadAttention(nn.Module):
#     def __init__(
#         self,
#         embed_dim,
#         num_heads,
#         dropout=0.1,
#         bias=True,
#         scaling_factor=1,
#     ):
#         super().__init__()
#         self.embed_dim = embed_dim

#         self.num_heads = num_heads
#         self.dropout = dropout

#         self.head_dim = embed_dim // num_heads
#         assert (
#             self.head_dim * num_heads == self.embed_dim
#         ), "embed_dim must be divisible by num_heads"
#         self.scaling = (self.head_dim * scaling_factor) ** -0.5

#         self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
#         self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
#         self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

#         self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

#     def forward(
#         self,
#         query,
#         key,
#         value,
#         key_padding_mask: Optional[Tensor] = None,
#         attn_bias: Optional[Tensor] = None,
#     ) -> Tensor:

#         bsz, tgt_len, embed_dim = query.size()
#         assert embed_dim == self.embed_dim

#         q = self.q_proj(query)
#         k = self.k_proj(key)
#         v = self.v_proj(value)

#         q = (
#             q.view(bsz, tgt_len, self.num_heads, self.head_dim)
#             .transpose(1, 2)
#             .contiguous()
#             .view(bsz * self.num_heads, -1, self.head_dim)
#             * self.scaling
#         )
#         if k is not None:
#             k = (
#                 k.view(bsz, -1, self.num_heads, self.head_dim)
#                 .transpose(1, 2)
#                 .contiguous()
#                 .view(bsz * self.num_heads, -1, self.head_dim)
#             )
#         if v is not None:
#             v = (
#                 v.view(bsz, -1, self.num_heads, self.head_dim)
#                 .transpose(1, 2)
#                 .contiguous()
#                 .view(bsz * self.num_heads, -1, self.head_dim)
#             )

#         assert k is not None
#         src_len = k.size(1)

#         # This is part of a workaround to get around fork/join parallelism
#         # not supporting Optional types.
#         if key_padding_mask is not None and key_padding_mask.dim() == 0:
#             key_padding_mask = None

#         if key_padding_mask is not None:
#             assert key_padding_mask.size(0) == bsz
#             assert key_padding_mask.size(1) == src_len

#         attn_weights = torch.bmm(q, k.transpose(1, 2))

#         assert list(attn_weights.size()) == [bsz * self.num_heads, tgt_len, src_len]

#         if key_padding_mask is not None:
#             # don't attend to padding symbols
#             attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
#             attn_weights.masked_fill_(
#                 key_padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf")
#             )
#             attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

#         attn = softmax_dropout(attn_weights, self.dropout, self.training, bias=attn_bias)

#         o = torch.bmm(attn, v)
#         assert list(o.size()) == [bsz * self.num_heads, tgt_len, self.head_dim]

#         o = (
#             o.view(bsz, self.num_heads, tgt_len, self.head_dim)
#             .transpose(1, 2)
#             .contiguous()
#             .view(bsz, tgt_len, embed_dim)
#         )
#         o = self.out_proj(o)
#         return o
