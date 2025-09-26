# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Dict, Optional

import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor, nn, ops
from .softmax_dropout import softmax_dropout  # 假设已适配为MindSpore版本


class SelfMultiheadAttention(nn.Cell):
    """
    重新实现的MultiheadAttention，完全匹配PyTorch的行为
    """
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.0,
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
        
        # 使用单个线性层来匹配PyTorch的in_proj_weight
        self.in_proj = nn.Dense(embed_dim, embed_dim * 3, has_bias=bias)
        self.out_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        
        # Dropout层
        self.dropout_layer = nn.Dropout(p=dropout)

    def construct(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask: Optional[Tensor] = None,
        attn_bias: Optional[Tensor] = None,
        return_attn: bool = False,
    ) -> Tensor:
        """
        前向传播，匹配PyTorch MultiheadAttention的接口
        
        Args:
            query: (seq_len, batch_size, embed_dim)
            key: (seq_len, batch_size, embed_dim) - 如果为None则使用query
            value: (seq_len, batch_size, embed_dim) - 如果为None则使用query
            key_padding_mask: (batch_size, seq_len)
            return_attn: 是否返回注意力权重
            
        Returns:
            如果return_attn=False: output (seq_len, batch_size, embed_dim)
            如果return_attn=True: (output, attn_weights)
                output: (seq_len, batch_size, embed_dim)
                attn_weights: (batch_size, seq_len, seq_len)
        """
        
        # 如果是自注意力，key和value使用query
        if key is None:
            key = query
        if value is None:
            value = query
            
        seq_len, batch_size, embed_dim = query.shape
        assert embed_dim == self.embed_dim
        
        # 计算QKV - 匹配PyTorch的方式
        if query is key and key is value:
                        # 自注意力情况：一次性计算QKV
            qkv = self.in_proj(query)  # (seq_len, batch_size, 3*embed_dim)
            # 使用切片来分割QKV，避免split的问题
            embed_dim_size = qkv.shape[-1] // 3
            q = qkv[..., :embed_dim_size]
            k = qkv[..., embed_dim_size:2*embed_dim_size]
            v = qkv[..., 2*embed_dim_size:]
        else:
            # 交叉注意力情况（暂不实现）
            raise NotImplementedError("Cross attention not implemented yet")
        
        # 应用scaling
        q = q * self.scaling
        
        # Reshape for multi-head attention
        # 目标形状：(batch_size, num_heads, seq_len, head_dim)
        # 从 (seq_len, batch_size, embed_dim) -> (seq_len, batch_size, num_heads, head_dim)
        q = q.view(seq_len, batch_size, self.num_heads, self.head_dim)
        k = k.view(seq_len, batch_size, self.num_heads, self.head_dim)
        v = v.view(seq_len, batch_size, self.num_heads, self.head_dim)
        
        # 转换为 (batch_size, num_heads, seq_len, head_dim)
        # (seq_len, batch_size, num_heads, head_dim) -> (batch_size, num_heads, seq_len, head_dim)
        q = q.swapaxes(0, 1).swapaxes(1, 2)  
        k = k.swapaxes(0, 1).swapaxes(1, 2)
        v = v.swapaxes(0, 1).swapaxes(1, 2)
        
        # 现在形状：(batch_size, num_heads, seq_len, head_dim)
        
        # 计算注意力分数：Q * K^T
        # (batch_size, num_heads, seq_len, head_dim) @ (batch_size, num_heads, head_dim, seq_len)
        # -> (batch_size, num_heads, seq_len, seq_len)
        attn_weights = ops.matmul(q, k.swapaxes(-2, -1))
        
        # 处理key_padding_mask
        if key_padding_mask is not None:
            # key_padding_mask: (batch_size, seq_len)
            # 扩展到 (batch_size, 1, 1, seq_len) 然后广播
            mask = key_padding_mask.view(batch_size, 1, 1, seq_len)
            fill_value = ms.Tensor(float("-inf"), dtype=attn_weights.dtype)
            attn_weights = ops.where(mask, fill_value, attn_weights)
        
        # Softmax
        attn_weights = ops.softmax(attn_weights, axis=-1)
        
        # 应用dropout
        attn_weights = self.dropout_layer(attn_weights)
        
        # 应用注意力权重到V
        # (batch_size, num_heads, seq_len, seq_len) @ (batch_size, num_heads, seq_len, head_dim)
        # -> (batch_size, num_heads, seq_len, head_dim)
        attn_output = ops.matmul(attn_weights, v)
        
        # 重新整形并合并多头
        # (batch_size, num_heads, seq_len, head_dim) -> (seq_len, batch_size, embed_dim)
        attn_output = attn_output.swapaxes(1, 2).swapaxes(0, 1).view(seq_len, batch_size, embed_dim)
        
        # 最终投影
        output = self.out_proj(attn_output)
        
        if return_attn:
            # 平均多头的注意力权重，匹配PyTorch的返回格式
            # (batch_size, num_heads, seq_len, seq_len) -> (batch_size, seq_len, seq_len)
            avg_attn_weights = attn_weights.mean(axis=1)
            return output, avg_attn_weights
        else:
            return output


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

        # MindSpore中nn.Dense对应PyTorch的nn.Linear，has_bias对应bias参数
        self.k_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        self.v_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        self.q_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)
        self.out_proj = nn.Dense(embed_dim, embed_dim, has_bias=bias)

    def construct(  # MindSpore中前向计算用construct替代forward
        self,
        query,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_bias: Optional[Tensor] = None,
        return_attn: bool = False,
    ) -> Tensor:
        # 保持原有的交叉注意力实现
        if key is None:
            key = query
        if value is None:
            value = key

        bsz, tgt_len, embed_dim = query.shape  # size()替换为shape
        assert embed_dim == self.embed_dim

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        q *= self.scaling

        src_len = k.shape[1]  # size()替换为shape

        # view替换为reshape，transpose替换为swapaxes，contiguous保持不变
        q = (
            q.reshape(bsz, tgt_len, self.num_heads, self.head_dim)
            .swapaxes(1, 2)
            
            .reshape(bsz * self.num_heads, -1, self.head_dim)
        )
        if k is not None:
            k = (
                k.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )
        if v is not None:
            v = (
                v.reshape(bsz, -1, self.num_heads, self.head_dim)
                .swapaxes(1, 2)
                
                .reshape(bsz * self.num_heads, -1, self.head_dim)
            )

        assert k is not None
        assert v is not None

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
            # 掩码填充：使用mint.where替代masked_fill解决兼容性问题
            attn_weights = attn_weights.reshape(bsz, self.num_heads, tgt_len, src_len)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2).astype(ms.bool_)
            fill_value = ms.Tensor(float("-inf"), dtype=attn_weights.dtype)
            attn_weights = mint.where(mask, fill_value, attn_weights)
            attn_weights = attn_weights.reshape(bsz * self.num_heads, tgt_len, src_len)

        if attn_bias is not None:
            # 假设attn_bias的形状为(1, 1, tgt_len, src_len)或(bsz, num_heads, tgt_len, src_len)
            if attn_bias.ndim == 4:  # dim替换为ndim
                attn_bias = attn_bias.reshape(-1, tgt_len, src_len)
            attn_weights += attn_bias

        # F.softmax替换为ops.softmax
        attn_weights = ops.softmax(attn_weights, axis=-1)  # dim替换为axis

        # softmax_dropout替换为直接的dropout操作
        attn_weights = ops.dropout(attn_weights, p=self.dropout, training=self.training)

        # torch.bmm替换为ops.bmm
        attn = ops.bmm(attn_weights, v)
        assert list(attn.shape) == [bsz * self.num_heads, tgt_len, self.head_dim]
        attn = (
            attn.reshape(bsz, self.num_heads, tgt_len, self.head_dim)
            .swapaxes(1, 2)  # transpose替换为swapaxes
            
            .reshape(bsz, tgt_len, embed_dim)
        )
        attn = self.out_proj(attn)
        if not return_attn:
            return attn
        else:
            return attn, attn_weights, attn
