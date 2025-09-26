# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Optional
import math
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn as nn
import mindspore.mint.nn.functional as F
from mindspore.nn import CellList
from unicore.modules import TransformerEncoderLayer, LayerNorm


class TransformerEncoderWithPair(nn.Cell):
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
        post_ln: bool = False,
        no_final_head_layer_norm: bool = False,
    ) -> None:

        super().__init__()
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = LayerNorm((self.embed_dim,))
        if not post_ln:
            self.final_layer_norm = LayerNorm((self.embed_dim,))
        else:
            self.final_layer_norm = None

        if not no_final_head_layer_norm:
            self.final_head_layer_norm = LayerNorm((attention_heads,))
        else:
            self.final_head_layer_norm = None

        # MindSpore中用CellList替代ModuleList
        self.layers = CellList(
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

    def construct(
        self,
        emb: ms.Tensor,
        attn_mask: Optional[ms.Tensor] = None,
        padding_mask: Optional[ms.Tensor] = None,
    ) -> ms.Tensor:

        bsz = emb.shape[0]  # 替换size为shape
        seq_len = emb.shape[1]  # 替换size为shape
        x = self.emb_layer_norm(emb)
        x = F.dropout(x, p=self.emb_dropout, training=self.training)

        # 处理padding mask
        if padding_mask is not None:
            # 替换type_as为astype
            # 需要转换padding_mask从(batch, seq)到(seq, batch, 1)以匹配x的格式
            padding_mask_expanded = padding_mask.swapaxes(0, 1).unsqueeze(-1)  # (seq, batch, 1)
            x = x * (1 - padding_mask_expanded.astype(x.dtype))
        input_attn_mask = attn_mask
        input_padding_mask = padding_mask

        def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
            if attn_mask is not None and padding_mask is not None:
                # 合并key_padding_mask和attn_mask
                # 替换view为reshape，size为shape
                attn_mask = attn_mask.reshape(bsz, -1, seq_len, seq_len)
                # 使用mint.where替代masked_fill解决兼容性问题
                mask = ms.ops.unsqueeze(ms.ops.unsqueeze(padding_mask, 1), 2).astype(ms.bool_)
                attn_mask = mint.where(mask, fill_val, attn_mask)
                attn_mask = attn_mask.reshape(-1, seq_len, seq_len)  # 替换view为reshape
                padding_mask = None
            return attn_mask, padding_mask

        assert attn_mask is not None
        attn_mask, padding_mask = fill_attn_mask(attn_mask, padding_mask)

        for i in range(len(self.layers)):
            x, attn_weights = self.layers[i](
                x, padding_mask=padding_mask, attn_bias=attn_mask, return_attn=True
            )

        def norm_loss(x, eps=1e-10, tolerance=1.0):
            x = x.astype(ms.float32)  # 替换float()为astype
            max_norm = x.shape[-1] ** 0.5
            # 替换torch.sqrt和torch.sum为ms.ops.sqrt和ms.ops.sum
            norm = ms.ops.sqrt(ms.ops.sum(x**2, dim=-1) + eps)
            # 替换torch.nn.functional.relu为F.relu
            error = F.relu((norm - max_norm).abs() - tolerance)
            return error

        def masked_mean(mask, value, dim=-1, eps=1e-10):
            # 替换torch.sum和torch.mean为ms.ops.sum和ms.ops.mean
            return (
                ms.ops.sum(mask * value, dim=dim) / (eps + ms.ops.sum(mask, dim=dim))
            ).mean()

        x_norm = norm_loss(x)
        if input_padding_mask is not None:
            token_mask = 1.0 - input_padding_mask.astype(ms.float32)  # 替换float()为astype
        else:
            # 替换torch.ones_like和device为ms.ops.ones_like
            token_mask = ms.ops.ones_like(x_norm, dtype=ms.float32)
        x_norm = masked_mean(token_mask, x_norm)

        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)

        delta_pair_repr = attn_mask - input_attn_mask
        delta_pair_repr, _ = fill_attn_mask(delta_pair_repr, input_padding_mask, 0)
        # MindSpore中张量默认连续，不需要contiguous操作
        attn_mask = ms.ops.permute(
            attn_mask.reshape(bsz, -1, seq_len, seq_len),
            (0, 2, 3, 1)
        )
        delta_pair_repr = ms.ops.permute(
            delta_pair_repr.reshape(bsz, -1, seq_len, seq_len),
            (0, 2, 3, 1)
        )

        pair_mask = token_mask[..., None] * token_mask[..., None, :]
        delta_pair_repr_norm = norm_loss(delta_pair_repr)
        delta_pair_repr_norm = masked_mean(
            pair_mask, delta_pair_repr_norm, dim=(-1, -2)
        )

        if self.final_head_layer_norm is not None:
            delta_pair_repr = self.final_head_layer_norm(delta_pair_repr)

        return x, attn_mask, delta_pair_repr, x_norm, delta_pair_repr_norm
# from typing import Optional

# import math
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from unicore.modules import TransformerEncoderLayer, LayerNorm


# class TransformerEncoderWithPair(nn.Module):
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
#         post_ln: bool = False,
#         no_final_head_layer_norm: bool = False,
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

#         if not no_final_head_layer_norm:
#             self.final_head_layer_norm = LayerNorm(attention_heads)
#         else:
#             self.final_head_layer_norm = None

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

#     def forward(
#         self,
#         emb: torch.Tensor,
#         attn_mask: Optional[torch.Tensor] = None,
#         padding_mask: Optional[torch.Tensor] = None,
#     ) -> torch.Tensor:

#         bsz = emb.size(0)
#         seq_len = emb.size(1)
#         x = self.emb_layer_norm(emb)
#         x = F.dropout(x, p=self.emb_dropout, training=self.training)

#         # account for padding while computing the representation
#         if padding_mask is not None:
#             x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
#         input_attn_mask = attn_mask
#         input_padding_mask = padding_mask

#         def fill_attn_mask(attn_mask, padding_mask, fill_val=float("-inf")):
#             if attn_mask is not None and padding_mask is not None:
#                 # merge key_padding_mask and attn_mask
#                 attn_mask = attn_mask.view(x.size(0), -1, seq_len, seq_len)
#                 attn_mask.masked_fill_(
#                     padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool),
#                     fill_val,
#                 )
#                 attn_mask = attn_mask.view(-1, seq_len, seq_len)
#                 padding_mask = None
#             return attn_mask, padding_mask

#         assert attn_mask is not None
#         attn_mask, padding_mask = fill_attn_mask(attn_mask, padding_mask)

#         for i in range(len(self.layers)):
#             x, attn_mask, _ = self.layers[i](
#                 x, padding_mask=padding_mask, attn_bias=attn_mask, return_attn=True
#             )

#         def norm_loss(x, eps=1e-10, tolerance=1.0):
#             x = x.float()
#             max_norm = x.shape[-1] ** 0.5
#             norm = torch.sqrt(torch.sum(x**2, dim=-1) + eps)
#             error = torch.nn.functional.relu((norm - max_norm).abs() - tolerance)
#             return error

#         def masked_mean(mask, value, dim=-1, eps=1e-10):
#             return (
#                 torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))
#             ).mean()

#         x_norm = norm_loss(x)
#         if input_padding_mask is not None:
#             token_mask = 1.0 - input_padding_mask.float()
#         else:
#             token_mask = torch.ones_like(x_norm, device=x_norm.device)
#         x_norm = masked_mean(token_mask, x_norm)

#         if self.final_layer_norm is not None:
#             x = self.final_layer_norm(x)

#         delta_pair_repr = attn_mask - input_attn_mask
#         delta_pair_repr, _ = fill_attn_mask(delta_pair_repr, input_padding_mask, 0)
#         attn_mask = (
#             attn_mask.view(bsz, -1, seq_len, seq_len).permute(0, 2, 3, 1).contiguous()
#         )
#         delta_pair_repr = (
#             delta_pair_repr.view(bsz, -1, seq_len, seq_len)
#             .permute(0, 2, 3, 1)
#             .contiguous()
#         )

#         pair_mask = token_mask[..., None] * token_mask[..., None, :]
#         delta_pair_repr_norm = norm_loss(delta_pair_repr)
#         delta_pair_repr_norm = masked_mean(
#             pair_mask, delta_pair_repr_norm, dim=(-1, -2)
#         )

#         if self.final_head_layer_norm is not None:
#             delta_pair_repr = self.final_head_layer_norm(delta_pair_repr)

#         return x, attn_mask, delta_pair_repr, x_norm, delta_pair_repr_norm
