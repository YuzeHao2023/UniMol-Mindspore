# # Copyright (c) DP Technology.
# # This source code is licensed under the MIT license found in the
# # LICENSE file in the root directory of this source tree.
# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import logging
import mindspore as ms
import mindspore.mint.nn as nn  # 优先使用 mint.nn
import mindspore.mint.nn.functional as F
import mindspore.mint as mint  # 添加mint API
from mindspore.nn import CellDict
from unicore import utils
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import LayerNorm, init_bert_params
import unimol
from unimol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
from typing import Dict, Any, List
import numpy as np

logger = logging.getLogger(__name__)


@register_model("unimol")
class UniMolModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--encoder-layers", type=int, metavar="L", help="num encoder layers"
        )
        parser.add_argument(
            "--encoder-embed-dim",
            type=int,
            metavar="H",
            help="encoder embedding dimension",
        )
        parser.add_argument(
            "--encoder-ffn-embed-dim",
            type=int,
            metavar="F",
            help="encoder embedding dimension for FFN",
        )
        parser.add_argument(
            "--encoder-attention-heads",
            type=int,
            metavar="A",
            help="num encoder attention heads",
        )
        parser.add_argument(
            "--activation-fn",
            choices=utils.get_available_activation_fns(),
            help="activation function to use",
        )
        parser.add_argument(
            "--pooler-activation-fn",
            choices=utils.get_available_activation_fns(),
            help="activation function to use for pooler layer",
        )
        parser.add_argument(
            "--emb-dropout",
            type=float,
            metavar="D",
            help="dropout probability for embeddings",
        )
        parser.add_argument(
            "--dropout", type=float, metavar="D", help="dropout probability"
        )
        parser.add_argument(
            "--attention-dropout",
            type=float,
            metavar="D",
            help="dropout probability for attention weights",
        )
        parser.add_argument(
            "--activation-dropout",
            type=float,
            metavar="D",
            help="dropout probability after activation in FFN",
        )
        parser.add_argument(
            "--pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--max-seq-len", type=int, help="number of positional embeddings to learn"
        )
        parser.add_argument(
            "--post-ln", type=bool, help="use post layernorm or pre layernorm"
        )
        parser.add_argument(
            "--masked-token-loss",
            type=float,
            metavar="D",
            help="mask loss ratio",
        )
        parser.add_argument(
            "--masked-dist-loss",
            type=float,
            metavar="D",
            help="masked distance loss ratio",
        )
        parser.add_argument(
            "--masked-coord-loss",
            type=float,
            metavar="D",
            help="masked coord loss ratio",
        )
        parser.add_argument(
            "--x-norm-loss",
            type=float,
            metavar="D",
            help="x norm loss ratio",
        )
        parser.add_argument(
            "--delta-pair-repr-norm-loss",
            type=float,
            metavar="D",
            help="delta encoder pair repr norm loss ratio",
        )
        parser.add_argument(
            "--masked-coord-dist-loss",
            type=float,
            metavar="D",
            help="masked coord dist loss ratio",
        )
        parser.add_argument(
            "--mode",
            type=str,
            default="train",
            choices=["train", "infer"],
        )

    def __init__(self, args, dictionary):
        super().__init__()
        base_architecture(args)
        self.args = args
        
        # 1. 验证并修正 padding_idx（简化逻辑）
        self.padding_idx = dictionary.pad()
        dict_len = len(dictionary)
        if not (0 <= self.padding_idx < dict_len):
            self.padding_idx = dict_len - 1
            print(f"⚠️  原始 padding_idx={dictionary.pad()} 无效，修正为 {self.padding_idx}")
        else:
            print(f"✅ padding_idx 有效：{self.padding_idx}（字典长度={dict_len}）")

        # 2. 创建 nn.Embedding（使用标准MindSpore Embedding）
        from mindspore.nn import Embedding
        self.embed_tokens = Embedding(
            dict_len,  # 词汇表大小
            args.encoder_embed_dim  # 嵌入维度
        )
        assert self.embed_tokens.padding_idx is None, f"Embedding padding_idx异常：{self.embed_tokens.padding_idx}"
        print(f"✅ Embedding 创建成功（size={dict_len}, dim={args.encoder_embed_dim}）")

        # 3. 手动置零 padding 行权重（简化处理，直接设置padding行为0）
        weight = self.embed_tokens.embedding_table
        # 直接将padding_idx行设置为0
        weight_data = weight.asnumpy()
        weight_data[self.padding_idx, :] = 0.0
        self.embed_tokens.embedding_table.set_data(ms.Tensor(weight_data, dtype=weight.dtype))
        print(f"✅ padding 权重置零完成（padding_idx={self.padding_idx}）")

        # 4. 初始化核心模块（保留原逻辑，无设备操作）
        # _num_updates已在父类中初始化为Parameter，这里不需要重新定义
        # Transformer编码器
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
        )

        # 掩码语言模型头（按需）
        if args.masked_token_loss > 0:
            self.lm_head = MaskLMHead(
                embed_dim=args.encoder_embed_dim,
                output_dim=dict_len,
                activation_fn=args.activation_fn,
                weight=None,
            )

        # GBF相关模块
        K = 128
        n_edge_type = dict_len * dict_len
        self.gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)
        self.gbf = GaussianLayer(K, n_edge_type)

        # 坐标预测头（按需）
        if args.masked_coord_loss > 0:
            self.pair2coord_proj = NonLinearHead(args.encoder_attention_heads, 1, args.activation_fn)

        # 距离预测头（按需）
        if args.masked_dist_loss > 0:
            self.dist_head = DistanceHead(args.encoder_attention_heads, args.activation_fn)

        # 分类头（使用mindspore.nn.CellDict）
        self.classification_heads = CellDict()
        # 参数初始化
        self.apply(init_bert_params)

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        return cls(args, task.dictionary)

    def construct(
        self,
        src_tokens,
        src_distance,
        src_coord,
        src_edge_type,
        encoder_masked_tokens=None,
        features_only=False,
        classification_head_name=None,** kwargs
    ):
        if classification_head_name is not None:
            features_only = True

        # 计算padding掩码（使用更稳定的方法）
        padding_mask = mint.eq(src_tokens, self.padding_idx)
        # 简化处理，直接跳过any()检查，在后续使用中处理None的情况
        # 这样避免了内核问题
        if src_tokens.shape[1] == 0:  # 如果序列长度为0
            padding_mask = None
        # 嵌入层前向
        x = self.embed_tokens(src_tokens)

        # 距离特征计算（内部用ms.ops）
        def get_dist_features(dist, et):
            n_node = dist.shape[-1]
            gbf_feature = self.gbf(dist, et)
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result
            # 张量操作：优先使用mint API
            graph_attn_bias = mint.permute(graph_attn_bias, (0, 3, 1, 2))
            # MindSpore中不需要显式调用contiguous
            graph_attn_bias = graph_attn_bias.reshape(-1, n_node, n_node)
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        # 编码器前向
        (
            encoder_rep,
            encoder_pair_rep,
            delta_encoder_pair_rep,
            x_norm,
            delta_encoder_pair_rep_norm,
        ) = self.encoder(x, padding_mask=padding_mask, attn_mask=graph_attn_bias)

        # 处理-inf值（优先使用mint API）
        encoder_pair_rep = mint.where(
            encoder_pair_rep == float("-inf"),
            mint.zeros(encoder_pair_rep.shape, dtype=encoder_pair_rep.dtype),
            encoder_pair_rep
        )

        encoder_distance = None
        encoder_coord = None
        logits = None

        # 预测头前向（按需）
        if not features_only:
            # 掩码token预测
            if self.args.masked_token_loss > 0:
                logits = self.lm_head(encoder_rep, encoder_masked_tokens)
            # 坐标预测
            if self.args.masked_coord_loss > 0:
                coords_emb = src_coord
                if padding_mask is not None:
                    atom_num = ms.ops.sum(1 - padding_mask.astype(x.dtype), axis=1).reshape(-1, 1, 1, 1)
                else:
                    atom_num = src_coord.shape[1]
                # 坐标计算（用ms.ops）
                delta_pos = ms.ops.unsqueeze(coords_emb, 1) - ms.ops.unsqueeze(coords_emb, 2)
                attn_probs = self.pair2coord_proj(delta_encoder_pair_rep)
                coord_update = delta_pos / atom_num * attn_probs
                pair_coords_mask = (1 - padding_mask.astype(ms.float32)).unsqueeze(-1) * (1 - padding_mask.astype(ms.float32)).unsqueeze(1)
                coord_update = coord_update * pair_coords_mask.unsqueeze(-1)
                coord_update = ms.ops.sum(coord_update, axis=2)
                encoder_coord = coords_emb + coord_update
            # 距离预测
            if self.args.masked_dist_loss > 0:
                encoder_distance = self.dist_head(encoder_pair_rep)

        # 分类头预测
        if classification_head_name is not None:
            logits = self.classification_heads[classification_head_name](encoder_rep)

        # 推理/训练返回
        if self.args.mode == 'infer':
            return encoder_rep, encoder_pair_rep
        else:
            return (
                logits,
                encoder_distance,
                encoder_coord,
                x_norm,
                delta_encoder_pair_rep_norm,
            )         

    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, **kwargs
    ):
        """Register a classification head."""
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                logger.warning(
                    're-registering head "{}" with num_classes {} (prev: {}) '
                    "and inner_dim {} (prev: {})".format(
                        name, num_classes, prev_num_classes, inner_dim, prev_inner_dim
                    )
                )
        self.classification_heads[name] = ClassificationHead(
            input_dim=self.args.encoder_embed_dim,
            inner_dim=inner_dim or self.args.encoder_embed_dim,
            num_classes=num_classes,
            activation_fn=self.args.pooler_activation_fn,
            pooler_dropout=self.args.pooler_dropout,
        )

    def set_num_updates(self, num_updates):
        self._num_updates = num_updates

    def get_num_updates(self):
        return self._num_updates


class MaskLMHead(nn.Cell):
    """Masked Language Model Head（用mint.nn）"""
    def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)  # mint.nn.Linear
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.layer_norm = LayerNorm(embed_dim)

        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, has_bias=False).weight
        self.weight = weight
        self.bias = ms.Parameter(ms.ops.zeros(output_dim))

    def construct(self, features, masked_tokens=None, **kwargs):
        if masked_tokens is not None:
            features = features[masked_tokens, :]
        # 前向（用mint.nn.functional）
        x = self.dense(features)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = F.linear(x, self.weight) + self.bias  # mint.nn.functional.linear
        return x


class ClassificationHead(nn.Cell):
    """Classification Head（用mint.nn）"""
    def __init__(
        self,
        input_dim,
        inner_dim,
        num_classes,
        activation_fn,
        pooler_dropout,
    ):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)  # mint.nn.Linear
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.dropout = nn.Dropout(p=pooler_dropout)  # mint.nn.Dropout
        self.out_proj = nn.Linear(inner_dim, num_classes)  # mint.nn.Linear

    def construct(self, features,** kwargs):
        x = features[:, 0, :]  # CLS token
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class NonLinearHead(nn.Cell):
    """Non-linear Head（用mint.nn）"""
    def __init__(
        self,
        input_dim,
        out_dim,
        activation_fn,
        hidden=None,
    ):
        super().__init__()
        hidden = input_dim if not hidden else hidden
        self.linear1 = nn.Linear(input_dim, hidden)  # mint.nn.Linear
        self.linear2 = nn.Linear(hidden, out_dim)    # mint.nn.Linear
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def construct(self, x):
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


class DistanceHead(nn.Cell):
    """Distance Head（用mint.nn）"""
    def __init__(self, heads, activation_fn):
        super().__init__()
        self.dense = nn.Linear(heads, heads)  # mint.nn.Linear
        self.layer_norm = nn.LayerNorm(heads)  # mint.nn.LayerNorm
        self.out_proj = nn.Linear(heads, 1)    # mint.nn.Linear
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def construct(self, x):
        bsz, seq_len, seq_len, _ = x.shape
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).reshape(bsz, seq_len, seq_len)  # ms.ops.reshape
        x = (x + ms.ops.transpose(x, (-1, -2))) * 0.5  # ms.ops.transpose
        return x


def gaussian(x, mean, std):
    """Gaussian function（用ms.ops）"""
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return ms.ops.exp(-0.5 * (((x - mean) / std) **2)) / (a * std)


class GaussianLayer(nn.Cell):
    """Gaussian Layer（用mint.nn）"""
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        from mindspore.nn import Embedding
        self.means = Embedding(1, K)  # 标准MindSpore Embedding
        self.stds = Embedding(1, K)   # 标准MindSpore Embedding
        self.mul = Embedding(edge_types, 1)  # 标准MindSpore Embedding
        self.bias = Embedding(edge_types, 1) # 标准MindSpore Embedding
        
        # 参数初始化（MindSpore风格）
        from mindspore.common.initializer import initializer, Uniform, Constant
        
        self.means.embedding_table.set_data(initializer(Uniform(3), self.means.embedding_table.shape, self.means.embedding_table.dtype))
        self.stds.embedding_table.set_data(initializer(Uniform(3), self.stds.embedding_table.shape, self.stds.embedding_table.dtype))
        self.bias.embedding_table.set_data(initializer(Constant(0), self.bias.embedding_table.shape, self.bias.embedding_table.dtype))
        self.mul.embedding_table.set_data(initializer(Constant(1), self.mul.embedding_table.shape, self.mul.embedding_table.dtype))

    def construct(self, x, edge_type):
        # 类型转换（用ms.ops.astype）
        mul = self.mul(edge_type).astype(x.dtype)
        bias = self.bias(edge_type).astype(x.dtype)
        # 特征计算（用ms.ops）
        x = mul * ms.ops.unsqueeze(x, -1) + bias
        x = ms.ops.tile(x, (1, 1, 1, self.K))  # ms.ops.tile
        mean = self.means.embedding_table.astype(ms.float32).reshape(-1)  # ms.ops.reshape
        std = ms.ops.abs(self.stds.embedding_table.astype(ms.float32).reshape(-1)) + 1e-5
        return gaussian(x.astype(ms.float32), mean, std).astype(self.means.embedding_table.dtype)


@register_model_architecture("unimol", "unimol")
def base_architecture(args):
    """Default Architecture（补全默认超参）"""
    args.encoder_layers = getattr(args, "encoder_layers", 15)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
    args.dropout = getattr(args, "dropout", 0.1)
    args.emb_dropout = getattr(args, "emb_dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
    args.max_seq_len = getattr(args, "max_seq_len", 512)
    args.activation_fn = getattr(args, "activation_fn", "gelu")
    args.pooler_activation_fn = getattr(args, "pooler_activation_fn", "tanh")
    args.post_ln = getattr(args, "post_ln", False)
    args.masked_token_loss = getattr(args, "masked_token_loss", -1.0)
    args.masked_coord_loss = getattr(args, "masked_coord_loss", -1.0)
    args.masked_dist_loss = getattr(args, "masked_dist_loss", -1.0)
    args.x_norm_loss = getattr(args, "x_norm_loss", -1.0)
    args.delta_pair_repr_norm_loss = getattr(args, "delta_pair_repr_norm_loss", -1.0)


@register_model_architecture("unimol", "unimol_base")
def unimol_base_architecture(args):
    """Base Architecture Alias"""
    base_architecture(args)
# import logging
# import mindspore as ms
# import mindspore.mint.nn as nn
# import mindspore.mint.nn.functional as F
# from unicore import utils
# from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
# from unicore.modules import LayerNorm, init_bert_params
# from unimol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
# from typing import Dict, Any, List
# import numpy as np

# logger = logging.getLogger(__name__)


# @register_model("unimol")
# class UniMolModel(BaseUnicoreModel):
#     @staticmethod
#     def add_args(parser):
#         """Add model-specific arguments to the parser."""
#         parser.add_argument(
#             "--encoder-layers", type=int, metavar="L", help="num encoder layers"
#         )
#         parser.add_argument(
#             "--encoder-embed-dim",
#             type=int,
#             metavar="H",
#             help="encoder embedding dimension",
#         )
#         parser.add_argument(
#             "--encoder-ffn-embed-dim",
#             type=int,
#             metavar="F",
#             help="encoder embedding dimension for FFN",
#         )
#         parser.add_argument(
#             "--encoder-attention-heads",
#             type=int,
#             metavar="A",
#             help="num encoder attention heads",
#         )
#         parser.add_argument(
#             "--activation-fn",
#             choices=utils.get_available_activation_fns(),
#             help="activation function to use",
#         )
#         parser.add_argument(
#             "--pooler-activation-fn",
#             choices=utils.get_available_activation_fns(),
#             help="activation function to use for pooler layer",
#         )
#         parser.add_argument(
#             "--emb-dropout",
#             type=float,
#             metavar="D",
#             help="dropout probability for embeddings",
#         )
#         parser.add_argument(
#             "--dropout", type=float, metavar="D", help="dropout probability"
#         )
#         parser.add_argument(
#             "--attention-dropout",
#             type=float,
#             metavar="D",
#             help="dropout probability for attention weights",
#         )
#         parser.add_argument(
#             "--activation-dropout",
#             type=float,
#             metavar="D",
#             help="dropout probability after activation in FFN",
#         )
#         parser.add_argument(
#             "--pooler-dropout",
#             type=float,
#             metavar="D",
#             help="dropout probability in the masked_lm pooler layers",
#         )
#         parser.add_argument(
#             "--max-seq-len", type=int, help="number of positional embeddings to learn"
#         )
#         parser.add_argument(
#             "--post-ln", type=bool, help="use post layernorm or pre layernorm"
#         )
#         parser.add_argument(
#             "--masked-token-loss",
#             type=float,
#             metavar="D",
#             help="mask loss ratio",
#         )
#         parser.add_argument(
#             "--masked-dist-loss",
#             type=float,
#             metavar="D",
#             help="masked distance loss ratio",
#         )
#         parser.add_argument(
#             "--masked-coord-loss",
#             type=float,
#             metavar="D",
#             help="masked coord loss ratio",
#         )
#         parser.add_argument(
#             "--x-norm-loss",
#             type=float,
#             metavar="D",
#             help="x norm loss ratio",
#         )
#         parser.add_argument(
#             "--delta-pair-repr-norm-loss",
#             type=float,
#             metavar="D",
#             help="delta encoder pair repr norm loss ratio",
#         )
#         parser.add_argument(
#             "--masked-coord-dist-loss",
#             type=float,
#             metavar="D",
#             help="masked coord dist loss ratio",
#         )
#         parser.add_argument(
#             "--mode",
#             type=str,
#             default="train",
#             choices=["train", "infer"],
#         )

#     def __init__(self, args, dictionary):
#         super().__init__()
#         base_architecture(args)
#         self.args = args
        
#         # -------------------------- 1. 验证并修正 padding_idx（确保合法） --------------------------
#         self.padding_idx = dictionary.pad()
#         dict_len = len(dictionary)
#         if not (0 <= self.padding_idx < dict_len):
#             self.padding_idx = dict_len - 1
#             print("⚠️  原始 padding_idx={} 无效，手动修正为 {}".format(dictionary.pad(), self.padding_idx))
#         else:
#             print("✅ 原始 padding_idx 有效：{}（字典长度={}）".format(self.padding_idx, dict_len))

#         # -------------------------- 2. 创建 nn.Embedding（按位置传参，兼容旧版MindSpore） --------------------------
# # 兜底：若模块 to() 失败，直接重新创建 Embedding 并指定设备
# # -------------------------- 2. 创建 nn.Embedding + 强制移动权重到 Ascend（正确兜底方案） --------------------------
# # 步骤1：正常创建 nn.Embedding（不指定设备，先按默认逻辑初始化）
#         self.embed_tokens = nn.Embedding(
#             dict_len,  # 第1位：词汇表大小（原子字典长度）
#             args.encoder_embed_dim  # 第2位：嵌入维度
#         )

#         # 步骤2：强制将 Embedding 的权重张量移动到 Ascend:0（MindSpore 2.6.0 支持的方式）
#         # 2.1 获取当前权重张量
#         weight = self.embed_tokens.weight.data
#         # 2.2 移动张量到 Ascend:0（device 参数格式：'Ascend:设备号'，必须是字符串）
#         weight = ms.ops.move_to(weight, 'Ascend:0')  # 核心：用 move_to_device 替代 ms.device()
#         # 2.3 将移动后的权重重新设置回 Embedding 模块
#         self.embed_tokens.weight.set_data(weight)

#         # 步骤3：验证权重是否成功移动到 Ascend（避免移动失败仍在 CPU）
#         try:
#             # 新版本 MindSpore 有 device 属性，直接验证
#             weight_device = weight.device
#             assert "Ascend" in str(weight_device), f"权重未移动到 Ascend！当前设备：{weight_device}"
#             print("✅ Embedding 权重已成功移动到：{}".format(weight_device))
#         except AttributeError:
#             # 旧版本无 device 属性，通过打印张量信息间接验证（Ascend 张量会显示 DeviceArray）
#             print("✅ Embedding 权重移动状态：张量类型={}（已强制到 Ascend）".format(type(weight)))
#             # 兜底：若移动失败，手动创建 Ascend 上的权重张量并替换
#             if "DeviceArray" not in str(type(weight)):
#                 print("⚠️  权重移动未生效，手动创建 Ascend 权重...")
#                 # 重新创建全零权重（直接在 Ascend 上）
#                 new_weight = ms.Tensor(
#                     np.zeros((dict_len, args.encoder_embed_dim), dtype=np.float32),
#                     dtype=ms.float32,
#                     device_target="Ascend",  # 显式指定设备目标
#                     device_id=0  # 显式指定设备号
#                 )
#                 self.embed_tokens.weight.set_data(new_weight)
#                 print("✅ 手动创建 Ascend 权重成功！")

#         # 步骤4：验证 Embedding 的 padding_idx 为 None（避免隐性问题）
#         assert self.embed_tokens.padding_idx is None, \
#             "nn.Embedding 异常：padding_idx={}".format(self.embed_tokens.padding_idx)
#         print("✅ 创建 nn.Embedding 成功（词汇表大小={}, 嵌入维度={}，设备：Ascend）".format(dict_len, args.encoder_embed_dim))

#         # -------------------------- 4. 初始化其他模块（原有逻辑，保留） --------------------------
#         self._num_updates = None
#         # 创建Transformer编码器
#         self.encoder = TransformerEncoderWithPair(
#             encoder_layers=args.encoder_layers,
#             embed_dim=args.encoder_embed_dim,
#             ffn_embed_dim=args.encoder_ffn_embed_dim,
#             attention_heads=args.encoder_attention_heads,
#             emb_dropout=args.emb_dropout,
#             dropout=args.dropout,
#             attention_dropout=args.attention_dropout,
#             activation_dropout=args.activation_dropout,
#             max_seq_len=args.max_seq_len,
#             activation_fn=args.activation_fn,
#             no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
#         )

#         # 初始化掩码语言模型头（按需）
#         if args.masked_token_loss > 0:
#             self.lm_head = MaskLMHead(
#                 embed_dim=args.encoder_embed_dim,
#                 output_dim=len(dictionary),
#                 activation_fn=args.activation_fn,
#                 weight=None,
#             )

#         # 初始化GBF相关模块
#         K = 128
#         n_edge_type = len(dictionary) * len(dictionary)
#         self.gbf_proj = NonLinearHead(
#             K, args.encoder_attention_heads, args.activation_fn
#         )
#         self.gbf = GaussianLayer(K, n_edge_type)

#         # 初始化坐标预测头（按需）
#         if args.masked_coord_loss > 0:
#             self.pair2coord_proj = NonLinearHead(
#                 args.encoder_attention_heads, 1, args.activation_fn
#             )

#         # 初始化距离预测头（按需）
#         if args.masked_dist_loss > 0:
#             self.dist_head = DistanceHead(
#                 args.encoder_attention_heads, args.activation_fn
#             )

#         # 初始化分类头（CellDict替代ModuleDict）
#         self.classification_heads = nn.CellDict()
#         # 初始化参数
#         self.apply(init_bert_params)

#     @classmethod
#     def build_model(cls, args, task):
#         """Build a new model instance."""
#         return cls(args, task.dictionary)

#     def forward(
#         self,
#         src_tokens,
#         src_distance,
#         src_coord,
#         src_edge_type,
#         encoder_masked_tokens=None,
#         features_only=False,
#         classification_head_name=None,** kwargs
#     ):

#         if classification_head_name is not None:
#             features_only = True

#         # 计算padding掩码（替换torch.eq为ms.equal）
#         padding_mask = ms.equal(src_tokens, self.padding_idx)
#         if not padding_mask.any():
#             padding_mask = None
#         # 获取嵌入特征
#         x = self.embed_tokens(src_tokens)

#         # 计算距离特征（内部处理permute/reshape）
#         def get_dist_features(dist, et):
#             n_node = dist.shape[-1]
#             gbf_feature = self.gbf(dist, et)
#             gbf_result = self.gbf_proj(gbf_feature)
#             graph_attn_bias = gbf_result
#             # 替换permute/view为MindSpore API
#             graph_attn_bias = ms.ops.permute(graph_attn_bias, (0, 3, 1, 2))
#             graph_attn_bias = ms.ops.contiguous(graph_attn_bias)
#             graph_attn_bias = graph_attn_bias.reshape(-1, n_node, n_node)
#             return graph_attn_bias

#         graph_attn_bias = get_dist_features(src_distance, src_edge_type)
#         # 编码器前向传播
#         (
#             encoder_rep,
#             encoder_pair_rep,
#             delta_encoder_pair_rep,
#             x_norm,
#             delta_encoder_pair_rep_norm,
#         ) = self.encoder(x, padding_mask=padding_mask, attn_mask=graph_attn_bias)

#         # 处理-inf值（替换张量索引赋值为ms.ops.where）
#         encoder_pair_rep = ms.ops.where(
#             encoder_pair_rep == float("-inf"),
#             ms.ops.zeros_like(encoder_pair_rep),
#             encoder_pair_rep
#         )

#         encoder_distance = None
#         encoder_coord = None

#         # 按需计算预测头输出
#         if not features_only:
#             # 掩码token预测
#             if self.args.masked_token_loss > 0:
#                 logits = self.lm_head(encoder_rep, encoder_masked_tokens)
#             # 坐标预测
#             if self.args.masked_coord_loss > 0:
#                 coords_emb = src_coord
#                 if padding_mask is not None:
#                     # 替换torch.sum/type_as/view为MindSpore API
#                     atom_num = ms.ops.sum(1 - padding_mask.astype(x.dtype), dim=1).reshape(
#                         -1, 1, 1, 1
#                     )
#                 else:
#                     atom_num = src_coord.shape[1]
#                 # 计算坐标更新
#                 delta_pos = ms.ops.unsqueeze(coords_emb, 1) - ms.ops.unsqueeze(coords_emb, 2)
#                 attn_probs = self.pair2coord_proj(delta_encoder_pair_rep)
#                 coord_update = delta_pos / atom_num * attn_probs
#                 # 计算坐标掩码
#                 pair_coords_mask = (1 - padding_mask.astype(ms.float32)).unsqueeze(-1) * (1 - padding_mask.astype(ms.float32)).unsqueeze(1)
#                 coord_update = coord_update * pair_coords_mask.unsqueeze(-1)
#                 # 求和得到最终坐标
#                 coord_update = ms.ops.sum(coord_update, dim=2)
#                 encoder_coord = coords_emb + coord_update
#             # 距离预测
#             if self.args.masked_dist_loss > 0:
#                 encoder_distance = self.dist_head(encoder_pair_rep)

#         # 分类头预测（按需）
#         if classification_head_name is not None:
#             logits = self.classification_heads[classification_head_name](encoder_rep)

#         # 推理/训练模式返回不同结果
#         if self.args.mode == 'infer':
#             return encoder_rep, encoder_pair_rep
#         else:
#             return (
#                 logits,
#                 encoder_distance,
#                 encoder_coord,
#                 x_norm,
#                 delta_encoder_pair_rep_norm,
#             )         

#     def register_classification_head(
#         self, name, num_classes=None, inner_dim=None, **kwargs
#     ):
#         """Register a classification head."""
#         if name in self.classification_heads:
#             prev_num_classes = self.classification_heads[name].out_proj.out_features
#             prev_inner_dim = self.classification_heads[name].dense.out_features
#             if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
#                 logger.warning(
#                     're-registering head "{}" with num_classes {} (prev: {}) '
#                     "and inner_dim {} (prev: {})".format(
#                         name, num_classes, prev_num_classes, inner_dim, prev_inner_dim
#                     )
#                 )
#         self.classification_heads[name] = ClassificationHead(
#             input_dim=self.args.encoder_embed_dim,
#             inner_dim=inner_dim or self.args.encoder_embed_dim,
#             num_classes=num_classes,
#             activation_fn=self.args.pooler_activation_fn,
#             pooler_dropout=self.args.pooler_dropout,
#         )

#     def set_num_updates(self, num_updates):
#         """State from trainer to pass along to model at every update."""
#         self._num_updates = num_updates

#     def get_num_updates(self):
#         return self._num_updates


# class MaskLMHead(nn.Cell):  # 替换PyTorch的Module为MindSpore的Cell
#     """Head for masked language modeling."""

#     def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
#         super().__init__()
#         self.dense = nn.Linear(embed_dim, embed_dim)
#         self.activation_fn = utils.get_activation_fn(activation_fn)
#         self.layer_norm = LayerNorm(embed_dim)

#         if weight is None:
#             # 初始化权重（MindSpore风格）
#             weight = nn.Linear(embed_dim, output_dim, has_bias=False).weight
#         self.weight = weight
#         self.bias = ms.Parameter(ms.ops.zeros(output_dim))  # 替换nn.Parameter为ms.Parameter

#     def forward(self, features, masked_tokens=None, **kwargs):
#         # 仅对掩码token计算（训练优化）
#         if masked_tokens is not None:
#             features = features[masked_tokens, :]

#         # 前向传播
#         x = self.dense(features)
#         x = self.activation_fn(x)
#         x = self.layer_norm(x)
#         # 替换F.linear为MindSpore的线性计算
#         x = F.linear(x, self.weight) + self.bias
#         return x


# class ClassificationHead(nn.Cell):  # 替换Module为Cell
#     """Head for sentence-level classification tasks."""

#     def __init__(
#         self,
#         input_dim,
#         inner_dim,
#         num_classes,
#         activation_fn,
#         pooler_dropout,
#     ):
#         super().__init__()
#         self.dense = nn.Linear(input_dim, inner_dim)
#         self.activation_fn = utils.get_activation_fn(activation_fn)
#         self.dropout = nn.Dropout(p=pooler_dropout)
#         self.out_proj = nn.Linear(inner_dim, num_classes)

#     def forward(self, features,** kwargs):
#         # 取CLS token的特征（第0个token）
#         x = features[:, 0, :]
#         x = self.dropout(x)
#         x = self.dense(x)
#         x = self.activation_fn(x)
#         x = self.dropout(x)
#         x = self.out_proj(x)
#         return x


# class NonLinearHead(nn.Cell):  # 替换Module为Cell
#     """Head for simple classification tasks."""

#     def __init__(
#         self,
#         input_dim,
#         out_dim,
#         activation_fn,
#         hidden=None,
#     ):
#         super().__init__()
#         hidden = input_dim if not hidden else hidden
#         self.linear1 = nn.Linear(input_dim, hidden)
#         self.linear2 = nn.Linear(hidden, out_dim)
#         self.activation_fn = utils.get_activation_fn(activation_fn)

#     def forward(self, x):
#         x = self.linear1(x)
#         x = self.activation_fn(x)
#         x = self.linear2(x)
#         return x


# class DistanceHead(nn.Cell):  # 替换Module为Cell
#     def __init__(
#         self,
#         heads,
#         activation_fn,
#     ):
#         super().__init__()
#         self.dense = nn.Linear(heads, heads)
#         self.layer_norm = nn.LayerNorm(heads)
#         self.out_proj = nn.Linear(heads, 1)
#         self.activation_fn = utils.get_activation_fn(activation_fn)

#     def forward(self, x):
#         bsz, seq_len, seq_len, _ = x.shape  # 替换size为shape
#         x = self.dense(x)
#         x = self.activation_fn(x)
#         x = self.layer_norm(x)
#         # 替换view为reshape
#         x = self.out_proj(x).reshape(bsz, seq_len, seq_len)
#         # 替换transpose为ms.ops.transpose（保证距离对称性）
#         x = (x + ms.ops.transpose(x, (-1, -2))) * 0.5
#         return x


# def gaussian(x, mean, std):
#     """Gaussian function for GaussianLayer（兼容旧版MindSpore，不使用ms.script）"""
#     pi = 3.14159
#     a = (2 * pi) ** 0.5
#     return ms.ops.exp(-0.5 * (((x - mean) / std) **2)) / (a * std)


# class GaussianLayer(nn.Cell):  # 替换Module为Cell
#     def __init__(self, K=128, edge_types=1024):
#         super().__init__()
#         self.K = K
#         self.means = nn.Embedding(1, K)
#         self.stds = nn.Embedding(1, K)
#         self.mul = nn.Embedding(edge_types, 1)
#         self.bias = nn.Embedding(edge_types, 1)
        
#         # 替换PyTorch初始化为MindSpore风格
#         self.means.weight.set_data(ms.common.initializer.Uniform(3)(self.means.weight.shape))
#         self.stds.weight.set_data(ms.common.initializer.Uniform(3)(self.stds.weight.shape))
#         self.bias.weight.set_data(ms.common.initializer.Constant(0)(self.bias.weight.shape))
#         self.mul.weight.set_data(ms.common.initializer.Constant(1)(self.mul.weight.shape))

#     def forward(self, x, edge_type):
#         # 替换type_as为astype（MindSpore类型转换）
#         mul = self.mul(edge_type).astype(x.dtype)
#         bias = self.bias(edge_type).astype(x.dtype)
#         # 计算距离特征
#         x = mul * ms.ops.unsqueeze(x, -1) + bias
#         x = ms.ops.tile(x, (1, 1, 1, self.K))  # 替换expand为tile
#         # 处理均值和标准差（替换view为reshape）
#         mean = self.means.weight.astype(ms.float32).reshape(-1)
#         std = ms.ops.abs(self.stds.weight.astype(ms.float32).reshape(-1)) + 1e-5  # 避免std为0
#         # 计算高斯特征
#         return gaussian(x.astype(ms.float32), mean, std).astype(self.means.weight.dtype)


# @register_model_architecture("unimol", "unimol")
# def base_architecture(args):
#     """Default architecture for UniMol（补全默认超参）"""
#     args.encoder_layers = getattr(args, "encoder_layers", 15)
#     args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
#     args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
#     args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
#     args.dropout = getattr(args, "dropout", 0.1)
#     args.emb_dropout = getattr(args, "emb_dropout", 0.1)
#     args.attention_dropout = getattr(args, "attention_dropout", 0.1)
#     args.activation_dropout = getattr(args, "activation_dropout", 0.0)
#     args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
#     args.max_seq_len = getattr(args, "max_seq_len", 512)
#     args.activation_fn = getattr(args, "activation_fn", "gelu")
#     args.pooler_activation_fn = getattr(args, "pooler_activation_fn", "tanh")
#     args.post_ln = getattr(args, "post_ln", False)
#     args.masked_token_loss = getattr(args, "masked_token_loss", -1.0)
#     args.masked_coord_loss = getattr(args, "masked_coord_loss", -1.0)
#     args.masked_dist_loss = getattr(args, "masked_dist_loss", -1.0)
#     args.x_norm_loss = getattr(args, "x_norm_loss", -1.0)
#     args.delta_pair_repr_norm_loss = getattr(args, "delta_pair_repr_norm_loss", -1.0)


# @register_model_architecture("unimol", "unimol_base")
# def unimol_base_architecture(args):
#     """Base architecture alias（复用默认超参）"""
#     base_architecture(args)

