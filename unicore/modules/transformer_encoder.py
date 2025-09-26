# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Optional

import math
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from . import TransformerEncoderLayer, LayerNorm  # 假设已适配为MindSpore版本


def init_bert_params(module):
    if not getattr(module, 'can_global_init', True):
        return
    
    def normal_(data):
        # MindSpore中无in-place操作，替换torch.normal_为标准正态分布初始化
        from mindspore.common.initializer import initializer, Normal
        normal_data = initializer(Normal(sigma=0.02), data.shape, data.dtype)
        data.assign_value(normal_data)
    
    if isinstance(module, nn.Dense):
        normal_(module.weight)
        if module.bias is not None:
            module.bias.assign_value(ops.zeros(module.bias.shape, dtype=module.bias.dtype))  # 替换zero_为assign zeros
    if isinstance(module, nn.Embedding):
        normal_(module.embedding_table)  # MindSpore Embedding使用embedding_table
        if hasattr(module, 'padding_idx') and module.padding_idx is not None:
            # 对padding_idx位置的权重置零
            weight_data = module.embedding_table.asnumpy()
            weight_data[module.padding_idx, :] = 0.0
            module.embedding_table.set_data(ms.Tensor(weight_data, dtype=module.embedding_table.dtype))


def relative_position_bucket(relative_position, num_buckets=32, max_distance=128):
    sign = ops.sign(relative_position)
    num_buckets //= 2
    n = ops.abs(relative_position)

    # 一半桶用于精确位置增量
    max_exact = num_buckets // 2
    is_small = n < max_exact
    max_bucket_val = num_buckets - 1 - max_exact
    
    # 另一半桶用于对数级增长的位置区间（直到max_distance）
    # 替换torch.log为ops.log，torch.ceil为ops.ceil，.long()为astype(ms.int64)
    val_if_large = max_exact + ops.ceil(
        ops.log(n.astype(ms.float32) / max_exact) / math.log((max_distance - 1) / max_exact) * (max_bucket_val)
    ).astype(ms.int64)
    val_if_large = ops.minimum(val_if_large, ops.full_like(val_if_large, num_buckets - 1, dtype=ms.int64))
    
    # 替换torch.where为ops.where
    ret = ops.where(is_small, n, val_if_large) * sign
    return ret


class TransformerEncoder(nn.Cell):
    def __init__(
        self,
        encoder_layers: int = 6,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        emb_dropout: float = 0.1,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        max_seq_len: int = 256,
        activation_fn: str = "gelu",
        rel_pos: bool = True,
        rel_pos_bins: int = 32,
        max_rel_pos: int = 128,
        post_ln: bool = False,
    ) -> None:

        super().__init__()
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = LayerNorm(self.embed_dim)
        
        # 最终层归一化
        if not post_ln:
            self.final_layer_norm = LayerNorm(self.embed_dim)
        else:
            self.final_layer_norm = None

        # 替换nn.ModuleList为nn.CellList
        self.layers = nn.CellList(
            [
                TransformerEncoderLayer(
                    embed_dim=self.embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
                )
                for _ in range(encoder_layers)
            ]
        )

        self.rel_pos = rel_pos

        if self.rel_pos:
            assert rel_pos_bins % 2 == 0
            self.rel_pos_bins = rel_pos_bins
            self.max_rel_pos = max_rel_pos
            # 替换nn.Embedding为mindspore.nn.Embedding
            self.relative_attention_bias = nn.Embedding(self.rel_pos_bins, self.attention_heads)
            seq_len = self.max_seq_len
            # 替换torch.arange为ops.arange，dtype=torch.long改为ms.int64
            context_position = ops.arange(seq_len, dtype=ms.int64)[:, None]
            memory_position = ops.arange(seq_len, dtype=ms.int64)[None, :]
            relative_position = memory_position - context_position
            self.rp_bucket = relative_position_bucket(
                relative_position,
                num_buckets=self.rel_pos_bins,
                max_distance=self.max_rel_pos
            )
            self.rp_bucket -= self.rp_bucket.min()

    def get_rel_pos_bias(self, x):
        # 设备适配（MindSpore张量支持to方法）
        if self.rp_bucket.device != x.device:
            self.rp_bucket = self.rp_bucket.to(x.device)
        seq_len = x.shape[1]  # 替换size(1)为shape[1]
        rp_bucket = self.rp_bucket[:seq_len, :seq_len]
        # 替换F.embedding为ops.embedding
        values = ops.embedding(rp_bucket, self.relative_attention_bias.weight)
        values = values.permute(2, 0, 1)  # 维度交换保持一致
        return values.contiguous()

    def construct(  # 替换forward为construct
        self,
        emb: ms.Tensor,
        attn_mask: Optional[ms.Tensor] = None,
        padding_mask: Optional[ms.Tensor] = None,
    ) -> ms.Tensor:
        
        seq_len = emb.shape[1]  # 替换size(1)为shape[1]
        x = self.emb_layer_norm(emb)
        # 替换F.dropout为ops.dropout
        x = ops.dropout(x, p=self.emb_dropout, training=self.training)

        # 处理padding mask（替换type_as为astype）
        if padding_mask is not None:
            x = x * (1 - padding_mask.unsqueeze(-1).astype(x.dtype))

        # 计算相对位置偏置
        rel_pos_bias = self.get_rel_pos_bias(x).repeat(x.shape[0], 1, 1) if self.rel_pos else None
        if attn_mask is None:
            attn_mask = rel_pos_bias
        elif rel_pos_bias is not None:
            attn_mask += rel_pos_bias

        # 合并padding mask和attn_mask（替换in-place操作masked_fill_为masked_fill）
        if attn_mask is not None and padding_mask is not None:
            attn_mask = attn_mask.view(x.shape[0], -1, seq_len, seq_len)
            attn_mask = attn_mask.masked_fill(
                padding_mask.unsqueeze(1).unsqueeze(2).astype(ms.bool_),  # 替换to(torch.bool)为astype(ms.bool_)
                float("-inf")
            )
            attn_mask = attn_mask.view(-1, seq_len, seq_len)
            padding_mask = None
            
        # 逐层处理
        for layer in self.layers:   
            x = layer(x, padding_mask=padding_mask, attn_bias=attn_mask)
        
        # 最终层归一化
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)

        return x
# from typing import Optional

# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from . import TransformerEncoderLayer, LayerNorm


# def init_bert_params(module):
#     if not getattr(module, 'can_global_init', True):
#         return
#     def normal_(data):
#         data.copy_(
#             data.cpu().normal_(mean=0.0, std=0.02).to(data.device)
#         )
#     if isinstance(module, nn.Linear):
#         normal_(module.weight.data)
#         if module.bias is not None:
#             module.bias.data.zero_()
#     if isinstance(module, nn.Embedding):
#         normal_(module.weight.data)
#         if module.padding_idx is not None:
#             module.weight.data[module.padding_idx].zero_()


# def relative_position_bucket(relative_position, num_buckets=32, max_distance=128):
#     sign = torch.sign(relative_position)
#     num_buckets //= 2
#     n = torch.abs(relative_position)

#     # half of the buckets are for exact increments in positions
#     max_exact = num_buckets // 2
#     is_small = n < max_exact
#     max_bucket_val = num_buckets - 1 - max_exact
#     # The other half of the buckets are for logarithmically bigger bins in positions up to max_distance
#     val_if_large = max_exact + torch.ceil(
#         torch.log(n.float() / max_exact) / math.log((max_distance - 1) / max_exact) * (max_bucket_val)
#     ).long()
#     val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
#     ret = torch.where(is_small, n, val_if_large) * sign
#     return ret


# class TransformerEncoder(nn.Module):
#     def __init__(
#         self,
#         encoder_layers: int = 6,
#         embed_dim: int = 768,
#         ffn_embed_dim: int = 3072,
#         attention_heads: int = 8,
#         emb_dropout: float = 0.1,
#         dropout: float = 0.1,
#         attention_dropout: float = 0.1,
#         activation_dropout: float = 0.0,
#         max_seq_len: int = 256,
#         activation_fn: str = "gelu",
#         rel_pos: bool = True,
#         rel_pos_bins: int = 32,
#         max_rel_pos: int = 128,
#         post_ln: bool = False,
#     ) -> None:

#         super().__init__()
#         self.emb_dropout = emb_dropout
#         self.max_seq_len = max_seq_len
#         self.embed_dim = embed_dim
#         self.attention_heads = attention_heads
#         self.emb_layer_norm = LayerNorm(self.embed_dim)
#         if not post_ln:
#             self.final_layer_norm = LayerNorm(self.embed_dim)
#         else:
#             self.final_layer_norm = None

#         self.layers = nn.ModuleList(
#             [
#                 TransformerEncoderLayer(
#                     embed_dim=self.embed_dim,
#                     ffn_embed_dim=ffn_embed_dim,
#                     attention_heads=attention_heads,
#                     dropout=dropout,
#                     attention_dropout=attention_dropout,
#                     activation_dropout=activation_dropout,
#                     activation_fn=activation_fn,
#                     post_ln=post_ln,
                    
#                 )
#                 for _ in range(encoder_layers)
#             ]
#         )

#         self.rel_pos = rel_pos

#         if self.rel_pos:
#             assert rel_pos_bins % 2 == 0
#             self.rel_pos_bins = rel_pos_bins
#             self.max_rel_pos = max_rel_pos
#             self.relative_attention_bias = nn.Embedding(self.rel_pos_bins, self.attention_heads)
#             seq_len = self.max_seq_len
#             context_position = torch.arange(seq_len, dtype=torch.long)[:, None]
#             memory_position = torch.arange(seq_len, dtype=torch.long)[None, :]
#             relative_position = memory_position - context_position
#             self.rp_bucket = relative_position_bucket(
#                 relative_position,
#                 num_buckets=self.rel_pos_bins,
#                 max_distance=self.max_rel_pos
#             )
#             self.rp_bucket -= self.rp_bucket.min()

#     def get_rel_pos_bias(self, x):
#         # Assume the input is ordered. If your input token is permuted, you may need to update this accordingly
#         if self.rp_bucket.device != x.device:
#             self.rp_bucket = self.rp_bucket.to(x.device)
#         seq_len = x.size(1)
#         rp_bucket = self.rp_bucket[:seq_len, :seq_len]
#         values = F.embedding(rp_bucket, self.relative_attention_bias.weight)
#         values = values.permute([2, 0, 1])
#         return values.contiguous()

#     def forward(
#         self,
#         emb: torch.Tensor,
#         attn_mask: Optional[torch.Tensor] = None,
#         padding_mask: Optional[torch.Tensor] = None,
#     ) -> torch.Tensor:
        
#         seq_len = emb.size(1)        
#         x = self.emb_layer_norm(emb)
#         x = F.dropout(x, p=self.emb_dropout, training=self.training)

#         # account for padding while computing the representation
#         if padding_mask is not None:
#             x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))

#         rel_pos_bias = self.get_rel_pos_bias(x).repeat(x.size(0), 1, 1) if self.rel_pos else None
#         if attn_mask is None:
#             attn_mask = rel_pos_bias
#         elif rel_pos_bias is not None:
#             attn_mask += rel_pos_bias

#         if attn_mask is not None and padding_mask is not None:
#             # merge key_padding_mask and attn_mask
#             attn_mask = attn_mask.view(x.size(0), -1, seq_len, seq_len)
#             attn_mask.masked_fill_(
#                 padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool),
#                 float("-inf")
#             )
#             attn_mask = attn_mask.view(-1, seq_len, seq_len)
#             padding_mask = None
            
#         for layer in self.layers:   
#             x = layer(x, padding_mask=padding_mask, attn_bias=attn_mask)
        
#         if self.final_layer_norm is not None:
#             x = self.final_layer_norm(x)

#         return x