# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Dict, Optional

import mindspore as ms
import mindspore.ops as ops
from unicore import utils  # 假设已适配为MindSpore版本
from mindspore import nn
from . import LayerNorm, SelfMultiheadAttention  # 假设已适配为MindSpore版本


class TransformerEncoderLayer(nn.Cell):
    """
    Implements a Transformer Encoder Layer used in BERT/XLM style pre-trained
    models.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_fn: str = "gelu",
        post_ln=False,
    ) -> None:
        super().__init__()

        # Initialize parameters
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.attention_dropout = attention_dropout

        self.dropout = dropout
        self.activation_dropout = activation_dropout
        self.activation_fn = utils.get_activation_fn(activation_fn)  # 假设utils已适配

        self.self_attn = SelfMultiheadAttention(
            self.embed_dim,
            attention_heads,
            dropout=attention_dropout,
        )
        # layer norm associated with the self attention layer
        self.self_attn_layer_norm = LayerNorm((self.embed_dim,))
        # 替换nn.Linear为nn.Dense
        self.fc1 = nn.Dense(self.embed_dim, ffn_embed_dim)
        self.fc2 = nn.Dense(ffn_embed_dim, self.embed_dim)
        self.final_layer_norm = LayerNorm((self.embed_dim,))
        self.post_ln = post_ln

    def construct(  # 替换forward为construct
        self,
        x: ms.Tensor,
        attn_bias: Optional[ms.Tensor] = None,
        padding_mask: Optional[ms.Tensor] = None,
        return_attn: bool = False,
    ) -> ms.Tensor:
        """
        LayerNorm is applied either before or after the self-attention/ffn
        modules similar to the original Transformer implementation.
        """
        residual = x
        if not self.post_ln:
            x = self.self_attn_layer_norm(x)
        # 自注意力计算
        attn_weights = None
        attn_probs = None
        x = self.self_attn(
            query=x,
            key_padding_mask=padding_mask,
            attn_bias=attn_bias,
            return_attn=return_attn,
        )
        if return_attn:
            x, attn_weights = x
        # 替换F.dropout为ops.dropout
        x = ops.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)

        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = ops.dropout(x, p=self.activation_dropout, training=self.training)
        x = self.fc2(x)
        x = ops.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
        if not return_attn:
            return x
        else:
            return x, attn_weights
# from typing import Dict, Optional

# import torch
# import torch.nn.functional as F
# from unicore import utils
# from torch import nn
# from . import LayerNorm, SelfMultiheadAttention

# class TransformerEncoderLayer(nn.Module):
#     """
#     Implements a Transformer Encoder Layer used in BERT/XLM style pre-trained
#     models.
#     """

#     def __init__(
#         self,
#         embed_dim: int = 768,
#         ffn_embed_dim: int = 3072,
#         attention_heads: int = 8,
#         dropout: float = 0.1,
#         attention_dropout: float = 0.1,
#         activation_dropout: float = 0.0,
#         activation_fn: str = "gelu",
#         post_ln = False,
#     ) -> None:
#         super().__init__()

#         # Initialize parameters
#         self.embed_dim = embed_dim
#         self.attention_heads = attention_heads
#         self.attention_dropout = attention_dropout

#         self.dropout = dropout
#         self.activation_dropout = activation_dropout
#         self.activation_fn = utils.get_activation_fn(activation_fn)

#         self.self_attn = SelfMultiheadAttention(
#             self.embed_dim,
#             attention_heads,
#             dropout=attention_dropout,
#         )
#         # layer norm associated with the self attention layer
#         self.self_attn_layer_norm = LayerNorm(self.embed_dim)
#         self.fc1 = nn.Linear(self.embed_dim, ffn_embed_dim)
#         self.fc2 = nn.Linear(ffn_embed_dim, self.embed_dim)
#         self.final_layer_norm = LayerNorm(self.embed_dim)
#         self.post_ln = post_ln


#     def forward(
#         self,
#         x: torch.Tensor,
#         attn_bias: Optional[torch.Tensor] = None,
#         padding_mask: Optional[torch.Tensor] = None,
#         return_attn: bool=False,
#     ) -> torch.Tensor:
#         """
#         LayerNorm is applied either before or after the self-attention/ffn
#         modules similar to the original Transformer implementation.
#         """
#         residual = x
#         if not self.post_ln:
#             x = self.self_attn_layer_norm(x)
#         # new added
#         x = self.self_attn(
#             query=x,
#             key_padding_mask=padding_mask,
#             attn_bias=attn_bias,
#             return_attn=return_attn,
#         )
#         if return_attn:
#             x, attn_weights, attn_probs = x
#         x = F.dropout(x, p=self.dropout, training=self.training)
#         x = residual + x
#         if self.post_ln:
#             x = self.self_attn_layer_norm(x)

#         residual = x
#         if not self.post_ln:
#             x = self.final_layer_norm(x)
#         x = self.fc1(x)
#         x = self.activation_fn(x)
#         x = F.dropout(x, p=self.activation_dropout, training=self.training)
#         x = self.fc2(x)
#         x = F.dropout(x, p=self.dropout, training=self.training)
#         x = residual + x
#         if self.post_ln:
#             x = self.final_layer_norm(x)
#         if not return_attn:
#             return x
#         else:
#             return x, attn_weights
                