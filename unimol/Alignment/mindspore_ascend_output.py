import sys
import os
import argparse
import numpy as np
import mindspore as ms
import mindspore.mint.nn as nn
import mindspore.mint.nn.functional as F
from unicore import utils
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import LayerNorm, init_bert_params
from unimol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
from typing import Dict, Any, List
from unicore.data import Dictionary
from unimol.data.add_2d_conformer_dataset import Add2DConformerDataset
from unimol.losses.conf_gen import MolConfGLoss

# -------------------------- 1. 辅助函数（内置） --------------------------
def set_seed(seed=42):
    """固定随机种子（确保结果可复现）"""
    np.random.seed(seed)
    ms.set_seed(seed)

def save_output(output_data, module_name, sample_idx, save_dir):
    """
    保存UniMol的输出为numpy的npz格式
    """
    module_save_dir = os.path.join(save_dir, module_name)
    os.makedirs(module_save_dir, exist_ok=True)
    save_path = os.path.join(module_save_dir, f"sample_{sample_idx}.npz")
    
    if isinstance(output_data, dict):
        np.savez_compressed(save_path, **output_data)
    else:
        np.savez_compressed(save_path, output=output_data)
    
    print(f"✅ UniMol输出已保存：{os.path.abspath(save_path)}")


# -------------------------- 2. 模型定义（修正 `unimol.py`） --------------------------
@register_model("unimol")
class UniMolModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument("--encoder-layers", type=int, metavar="L", help="num encoder layers")
        parser.add_argument("--encoder-embed-dim", type=int, metavar="H", help="encoder embedding dimension")
        parser.add_argument("--encoder-ffn-embed-dim", type=int, metavar="F", help="encoder embedding dimension for FFN")
        parser.add_argument("--encoder-attention-heads", type=int, metavar="A", help="num encoder attention heads")
        parser.add_argument("--activation-fn", choices=utils.get_available_activation_fns(), help="activation function to use")
        parser.add_argument("--pooler-activation-fn", choices=utils.get_available_activation_fns(), help="activation function to use for pooler layer")
        parser.add_argument("--emb-dropout", type=float, metavar="D", help="dropout probability for embeddings")
        parser.add_argument("--dropout", type=float, metavar="D", help="dropout probability")
        parser.add_argument("--attention-dropout", type=float, metavar="D", help="dropout probability for attention weights")
        parser.add_argument("--activation-dropout", type=float, metavar="D", help="dropout probability after activation in FFN")
        parser.add_argument("--pooler-dropout", type=float, metavar="D", help="dropout probability in the masked_lm pooler layers")
        parser.add_argument("--max-seq-len", type=int, help="number of positional embeddings to learn")
        parser.add_argument("--post-ln", type=bool, help="use post layernorm or pre layernorm")
        parser.add_argument("--masked-token-loss", type=float, metavar="D", help="mask loss ratio")
        parser.add_argument("--masked-dist-loss", type=float, metavar="D", help="masked distance loss ratio")
        parser.add_argument("--masked-coord-loss", type=float, metavar="D", help="masked coord loss ratio")
        parser.add_argument("--x-norm-loss", type=float, metavar="D", help="x norm loss ratio")
        parser.add_argument("--delta-pair-repr-norm-loss", type=float, metavar="D", help="delta encoder pair repr norm loss ratio")
        parser.add_argument("--masked-coord-dist-loss", type=float, metavar="D", help="masked coord dist loss ratio")
        parser.add_argument("--mode", type=str, default="train", choices=["train", "infer"])

    def __init__(self, args, dictionary):
        super().__init__()
        base_architecture(args)
        self.args = args
        self.padding_idx = dictionary.pad()
        dict_len = len(dictionary)
        if not (0 <= self.padding_idx < dict_len):
            self.padding_idx = dict_len - 1
            print(f"⚠️ 原始 padding_idx={dictionary.pad()} 无效，修正为 {self.padding_idx}")
        else:
            print(f"✅ padding_idx 有效：{self.padding_idx}（字典长度={dict_len}）")

        # 核心改动：移除了手动设置 nn.Embedding 权重的部分
        # 这一步可能导致 Ascend 上的内存访问问题，我们让 MindSpore 自动处理初始化
        self.embed_tokens = nn.Embedding(dict_len, args.encoder_embed_dim)
        
        print(f"✅ Embedding 创建成功（size={dict_len}, dim={args.encoder_embed_dim}）")

        self._num_updates = None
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

        if args.masked_token_loss > 0:
            self.lm_head = MaskLMHead(embed_dim=args.encoder_embed_dim, output_dim=dict_len, activation_fn=args.activation_fn, weight=None)

        K = 128
        n_edge_type = dict_len * dict_len
        self.gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)
        self.gbf = GaussianLayer(K, n_edge_type)

        if args.masked_coord_loss > 0:
            self.pair2coord_proj = NonLinearHead(args.encoder_attention_heads, 1, args.activation_fn)

        if args.masked_dist_loss > 0:
            self.dist_head = DistanceHead(args.encoder_attention_heads, args.activation_fn)

        self.classification_heads = nn.CellDict()
        self.apply(init_bert_params)

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task.dictionary)

    def forward(self, src_tokens, src_distance, src_coord, src_edge_type, encoder_masked_tokens=None, features_only=False, classification_head_name=None, **kwargs):
        if classification_head_name is not None:
            features_only = True
        
        padding_mask = ms.ops.equal(src_tokens, self.padding_idx)
        if not padding_mask.any():
            padding_mask = None
        x = self.embed_tokens(src_tokens)

        def get_dist_features(dist, et):
            n_node = dist.shape[-1]
            gbf_feature = self.gbf(dist, et)
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result
            graph_attn_bias = ms.ops.permute(graph_attn_bias, (0, 3, 1, 2))
            graph_attn_bias = ms.ops.contiguous(graph_attn_bias)
            graph_attn_bias = graph_attn_bias.reshape(-1, n_node, n_node)
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        (
            encoder_rep,
            encoder_pair_rep,
            delta_encoder_pair_rep,
            x_norm,
            delta_encoder_pair_rep_norm,
        ) = self.encoder(x, padding_mask=padding_mask, attn_mask=graph_attn_bias)

        encoder_pair_rep = ms.ops.where(
            encoder_pair_rep == float("-inf"),
            ms.ops.zeros_like(encoder_pair_rep),
            encoder_pair_rep
        )

        encoder_distance = None
        encoder_coord = None

        if not features_only:
            if self.args.masked_token_loss > 0:
                logits = self.lm_head(encoder_rep, encoder_masked_tokens)
            if self.args.masked_coord_loss > 0:
                coords_emb = src_coord
                if padding_mask is not None:
                    atom_num = ms.ops.sum(1 - padding_mask.astype(x.dtype), dim=1).reshape(-1, 1, 1, 1)
                else:
                    atom_num = src_coord.shape[1]
                delta_pos = ms.ops.unsqueeze(coords_emb, 1) - ms.ops.unsqueeze(coords_emb, 2)
                attn_probs = self.pair2coord_proj(delta_encoder_pair_rep)
                coord_update = delta_pos / atom_num * attn_probs
                pair_coords_mask = (1 - padding_mask.astype(ms.float32)).unsqueeze(-1) * (1 - padding_mask.astype(ms.float32)).unsqueeze(1)
                coord_update = coord_update * pair_coords_mask.unsqueeze(-1)
                coord_update = ms.ops.sum(coord_update, dim=2)
                encoder_coord = coords_emb + coord_update
            if self.args.masked_dist_loss > 0:
                encoder_distance = self.dist_head(encoder_pair_rep)

        if classification_head_name is not None:
            logits = self.classification_heads[classification_head_name](encoder_rep)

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

    def register_classification_head(self, name, num_classes=None, inner_dim=None, **kwargs):
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                print(f're-registering head "{name}" with num_classes {num_classes} (prev: {prev_num_classes}) and inner_dim {inner_dim} (prev: {prev_inner_dim})')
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
    def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.layer_norm = LayerNorm(embed_dim)

        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, has_bias=False).weight
        self.weight = weight
        self.bias = ms.Parameter(ms.ops.zeros(output_dim))

    def forward(self, features, masked_tokens=None, **kwargs):
        if masked_tokens is not None:
            features = features[masked_tokens, :]
        x = self.dense(features)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = F.linear(x, self.weight) + self.bias
        return x


class ClassificationHead(nn.Cell):
    def __init__(self, input_dim, inner_dim, num_classes, activation_fn, pooler_dropout):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class NonLinearHead(nn.Cell):
    def __init__(self, input_dim, out_dim, activation_fn, hidden=None):
        super().__init__()
        hidden = input_dim if not hidden else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


class DistanceHead(nn.Cell):
    def __init__(self, heads, activation_fn):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.shape
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).reshape(bsz, seq_len, seq_len)
        x = (x + ms.ops.transpose(x, (-1, -2))) * 0.5
        return x


def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return ms.ops.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Cell):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        
        self.means.weight.set_data(ms.common.initializer.Uniform(3)(self.means.weight.shape))
        self.stds.weight.set_data(ms.common.initializer.Uniform(3)(self.stds.weight.shape))
        self.bias.weight.set_data(ms.common.initializer.Constant(0)(self.bias.weight.shape))
        self.mul.weight.set_data(ms.common.initializer.Constant(1)(self.mul.weight.shape))

    def forward(self, x, edge_type):
        mul = self.mul(edge_type).astype(x.dtype)
        bias = self.bias(edge_type).astype(x.dtype)
        x = mul * ms.ops.unsqueeze(x, -1) + bias
        x = ms.ops.tile(x, (1, 1, 1, self.K))
        mean = self.means.weight.astype(ms.float32).reshape(-1)
        std = ms.ops.abs(self.stds.weight.astype(ms.float32).reshape(-1)) + 1e-5
        return gaussian(x.astype(ms.float32), mean, std).astype(self.means.weight.dtype)


@register_model_architecture("unimol", "unimol")
def base_architecture(args):
    """Default Architecture"""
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


# -------------------------- 3. 主程序（修复后的推理脚本） --------------------------
if __name__ == "__main__":
    # 更新全局上下文配置，使用非弃用API
    ms.set_device(device_target="Ascend", device_id=0)
    ms.set_context(mode=1)
    # ms.set_context(jit_config={"jit_level": "O0"}) # 暂时关闭jit以方便调试，确定没有segfault后再打开
    set_seed(seed=42)
    print(f"✅ 全局配置完成：Ascend:0，图模式")

    # 添加unimol路径
    UNIMOL_ROOT = "/home/ma-user/work/Uni-Mol/unimol"
    if UNIMOL_ROOT not in sys.path:
        sys.path.insert(0, UNIMOL_ROOT)
        print(f"✅ 添加unimol路径：{UNIMOL_ROOT}")
    else:
        print(f"✅ unimol路径已存在：{UNIMOL_ROOT}")

    # 配置路径
    TEST_DATA_PATH = "/home/ma-user/work/Uni-Mol/unimol/Alignment/uni_mol_test_data.npz"
    DICTIONARY_PATH = "/home/ma-user/work/Uni-Mol/unimol/example_data/molecule/dict.txt"
    OUTPUT_DIR = "./mindspore_ascend_outputs"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✅ 输出目录创建完成：{OUTPUT_DIR}")

    # 加载数据与字典
    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError(f"测试数据不存在：{TEST_DATA_PATH}")
    test_data = np.load(TEST_DATA_PATH, allow_pickle=True)["test_data"]
    print(f"✅ 加载测试集：共{len(test_data)}个样本")

    if not os.path.exists(DICTIONARY_PATH):
        raise FileNotFoundError(f"字典不存在：{DICTIONARY_PATH}")
    atom_dict = Dictionary.load(DICTIONARY_PATH)
    pad_idx = atom_dict.pad()
    dict_len = len(atom_dict)
    assert 0 <= pad_idx < dict_len, f"无效padding_idx：{pad_idx}（字典长度{dict_len}）"
    print(f"✅ 加载字典：{dict_len}个原子类型，padding_idx={pad_idx}")

    # 构造模型配置
    args = argparse.Namespace()
    args.encoder_layers = 6
    args.encoder_embed_dim = 256
    args.encoder_ffn_embed_dim = 1024
    args.encoder_attention_heads = 8
    args.dropout = 0.1
    args.emb_dropout = 0.1
    args.attention_dropout = 0.1
    args.activation_dropout = 0.0
    args.max_seq_len = 256
    args.activation_fn = "gelu"
    args.mode = "infer"
    args.masked_token_loss = -1.0
    args.masked_coord_loss = -1.0
    args.masked_dist_loss = -1.0
    args.delta_pair_repr_norm_loss = -1.0
    base_architecture(args)
    print(f"✅ 模型配置完成：层数{args.encoder_layers}，维度{args.encoder_embed_dim}")

    # 创建模拟task与初始化模型
    class MockTask:
        def __init__(self, dictionary):
            self.dictionary = dictionary

    mock_task = MockTask(dictionary=atom_dict)
    ms_model = UniMolModel.build_model(args=args, task=mock_task)
    ms_model.set_train(False)
    print(f"✅ UniMolModel 初始化成功！")

    # 批量处理样本
    for sample_idx, sample in enumerate(test_data):
        print(f"\n=== 处理第{sample_idx}个样本 ===")
        
        # 数据加载模块
        print("--- 数据模块 ---")
        dataset_input = [{"smi": sample["smi"], "atoms": sample["atoms"], "coordinates": sample["coordinates"]}]
        ms_data_module = Add2DConformerDataset(dataset=dataset_input, smi="smi", atoms="atoms", coordinates="coordinates")
        ms_data_output = ms_data_module[0]
        save_output(output_data=ms_data_output, module_name="data_loader_add2d", sample_idx=sample_idx, save_dir=OUTPUT_DIR)
        print("✅ 数据模块完成")

        # 模型前向模块
        print("--- 模型模块 ---")
        try:
            ms_atoms = ms.Tensor(ms_data_output["atoms"], dtype=ms.int32).expand_dims(0)
            ms_coords = ms.Tensor(ms_data_output["coordinates"], dtype=ms.float32).expand_dims(0)
            ms_distance = ms.Tensor(ms_data_output.get("distance", np.zeros((1, ms_atoms.shape[1], ms_atoms.shape[1]))), dtype=ms.float32)
            ms_edge_type = ms.Tensor(ms_data_output.get("edge_type", np.zeros((1, ms_atoms.shape[1], ms_atoms.shape[1]))), dtype=ms.int32)
            
            encoder_rep, encoder_pair_rep = ms_model(
                src_tokens=ms_atoms,
                src_distance=ms_distance,
                src_coord=ms_coords,
                src_edge_type=ms_edge_type,
                features_only=True
            )
            
            ms_model_output_np = {
                "encoder_rep": encoder_rep.asnumpy(),
                "encoder_pair_rep": encoder_pair_rep.asnumpy()
            }
            save_output(output_data=ms_model_output_np, module_name="unimol_model_forward", sample_idx=sample_idx, save_dir=OUTPUT_DIR)
            print("✅ 模型模块完成")
        except Exception as e:
            print(f"❌ 模型前向失败：{str(e)}")
            continue

        # 损失计算模块
        print("--- 损失模块 ---")
        if hasattr(ms_model, "pair2coord_proj") and args.masked_coord_loss > 0:
            delta_pos = ms.ops.unsqueeze(ms_coords, 1) - ms.ops.unsqueeze(ms_coords, 2)
            attn_probs = ms_model.pair2coord_proj(encoder_pair_rep)
            atom_num = ms.ops.sum(1 - ms.ops.equal(ms_atoms, pad_idx).astype(ms.float32), dim=1).reshape(-1, 1, 1, 1)
            coord_update = delta_pos / atom_num * attn_probs
            pred_coords = ms_coords + coord_update.sum(dim=2)
            ms_loss_module = MolConfGLoss()
            ms_loss = ms_loss_module(pred_coords, ms_coords)
            save_output(output_data={"loss": ms_loss.asnumpy()}, module_name="conf_gen_loss", sample_idx=sample_idx, save_dir=OUTPUT_DIR)
            print("✅ 损失模块完成")
        else:
            print("⚠️ 跳过损失模块（未启用坐标预测）")

    print(f"\n🎉 所有样本处理完成！输出目录：{OUTPUT_DIR}")
# import numpy as np
# import os
# import mindspore as ms
# import argparse
# from unicore.data import Dictionary

# # -------------------------- 1. 内置set_seed和save_output（不依赖外部文件） --------------------------
# def set_seed(seed=42):
#     """固定随机种子（确保结果可复现）"""
#     np.random.seed(seed)
#     ms.set_seed(seed)

# def save_uni_output(output_data, module_name, sample_idx, save_dir):
#     """
#     内置UniMol输出保存逻辑：将结果保存为numpy的npz格式
#     - output_data：UniMol的输出（如encoder_rep、pred_coords）
#     - module_name：模块名（如"unimol_forward"、"conf_loss"）
#     - sample_idx：样本序号（区分不同样本）
#     - save_dir：保存根目录
#     """
#     # 1. 创建模块专属目录（如 save_dir/unimol_forward）
#     module_save_dir = os.path.join(save_dir, module_name)
#     os.makedirs(module_save_dir, exist_ok=True)
    
#     # 2. 生成保存路径（如 save_dir/unimol_forward/sample_0.npz）
#     save_path = os.path.join(module_save_dir, f"sample_{sample_idx}.npz")
    
#     # 3. 保存数据（支持字典格式，方便存储多个输出）
#     if isinstance(output_data, dict):
#         np.savez_compressed(save_path, **output_data)  # 压缩保存，减少体积
#     else:
#         np.savez_compressed(save_path, output=output_data)
    
#     # 4. 打印保存信息（方便确认保存位置）
#     print(f"✅ UniMol输出已保存：{os.path.abspath(save_path)}")

# import sys
# import os
# import numpy as np
# import mindspore as ms
# import argparse
# from unicore.data import Dictionary
# from precision_utils import set_seed, save_output  # 假设该工具文件存在

# # -------------------------- 1. 全局Ascend配置（最优先执行，确保模块默认在Ascend） --------------------------
# ms.context.set_context(
#     device_target="Ascend",  # 固定Ascend
#     device_id=0,             # 设备编号（默认0）
#     mode=ms.GRAPH_MODE,      # 图模式（适配UniMol）
#     enable_graph_kernel=False  # 关闭图核优化（避免旧版本bug）
# )
# set_seed(seed=42)  # 固定随机种子
# print(f"✅ 全局配置完成：Ascend:0，图模式")

# # -------------------------- 2. 添加unimol路径（确保导入成功） --------------------------
# UNIMOL_ROOT = "/home/ma-user/work/Uni-Mol/unimol"  # 你的unimol根目录
# if UNIMOL_ROOT not in sys.path:
#     sys.path.insert(0, UNIMOL_ROOT)
#     print(f"✅ 添加unimol路径：{UNIMOL_ROOT}")
# else:
#     print(f"✅ unimol路径已存在：{UNIMOL_ROOT}")

# # 验证导入
# try:
#     from unimol.models.unimol import UniMolModel, base_architecture
#     from unimol.data.add_2d_conformer_dataset import Add2DConformerDataset
#     from unimol.losses.conf_gen import MolConfGLoss
#     print("✅ 成功导入unimol模块")
# except ImportError as e:
#     print(f"❌ 导入失败：{str(e)}")
#     sys.exit()

# # -------------------------- 3. 配置路径（按实际修改） --------------------------
# TEST_DATA_PATH = "/home/ma-user/work/Uni-Mol/unimol/Alignment/uni_mol_test_data.npz"  # 测试数据
# DICTIONARY_PATH = "/home/ma-user/work/Uni-Mol/unimol/example_data/molecule/dict.txt"    # 原子字典
# OUTPUT_DIR = "./mindspore_ascend_outputs"  # 输出目录
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# print(f"✅ 输出目录创建完成：{OUTPUT_DIR}")

# # -------------------------- 4. 加载数据与字典 --------------------------
# # 加载测试集
# if not os.path.exists(TEST_DATA_PATH):
#     raise FileNotFoundError(f"测试数据不存在：{TEST_DATA_PATH}")
# test_data = np.load(TEST_DATA_PATH, allow_pickle=True)["test_data"]
# print(f"✅ 加载测试集：共{len(test_data)}个样本")

# # 加载原子字典
# if not os.path.exists(DICTIONARY_PATH):
#     raise FileNotFoundError(f"字典不存在：{DICTIONARY_PATH}")
# atom_dict = Dictionary.load(DICTIONARY_PATH)
# pad_idx = atom_dict.pad()
# dict_len = len(atom_dict)
# assert 0 <= pad_idx < dict_len, f"无效padding_idx：{pad_idx}（字典长度{dict_len}）"
# print(f"✅ 加载字典：{dict_len}个原子类型，padding_idx={pad_idx}")

# # -------------------------- 5. 构造模型配置（args） --------------------------
# args = argparse.Namespace()
# # 模型超参（与PyTorch对齐）
# args.encoder_layers = 6                # 编码器层数
# args.encoder_embed_dim = 256           # 嵌入维度
# args.encoder_ffn_embed_dim = 1024      # FFN维度
# args.encoder_attention_heads = 8       # 注意力头数
# args.dropout = 0.1                     # dropout
# args.emb_dropout = 0.1
# args.attention_dropout = 0.1
# args.activation_dropout = 0.0
# args.max_seq_len = 256                 # 最大序列长度
# args.activation_fn = "gelu"            # 激活函数
# args.mode = "infer"                    # 推理模式
# args.masked_token_loss = -1.0          # 关闭训练损失
# args.masked_coord_loss = -1.0
# args.masked_dist_loss = -1.0
# args.delta_pair_repr_norm_loss = -1.0
# # 补全默认超参
# base_architecture(args)
# print(f"✅ 模型配置完成：层数{args.encoder_layers}，维度{args.encoder_embed_dim}")

# # -------------------------- 6. 创建模拟task与初始化模型 --------------------------
# class MockTask:
#     def __init__(self, dictionary):
#         self.dictionary = dictionary

# mock_task = MockTask(dictionary=atom_dict)
# # 初始化模型（依赖全局Ascend配置，无设备操作）
# ms_model = UniMolModel.build_model(args=args, task=mock_task)
# ms_model.set_train(False)  # 推理模式
# print(f"✅ UniMolModel 初始化成功！")

# # -------------------------- 7. 批量处理样本 --------------------------
# for sample_idx, sample in enumerate(test_data):
#     print(f"\n=== 处理第{sample_idx}个样本 ===")
    
#     # 7.1 数据加载模块（Add2DConformerDataset）
#     print("--- 数据模块 ---")
#     dataset_input = [{
#         "smi": sample["smi"],
#         "atoms": sample["atoms"],
#         "coordinates": sample["coordinates"]
#     }]
#     ms_data_module = Add2DConformerDataset(
#         dataset=dataset_input,
#         smi="smi",
#         atoms="atoms",
#         coordinates="coordinates"
#     )
#     ms_data_output = ms_data_module[0]
#     # 保存数据输出
#     save_output(
#         output_data=ms_data_output,
#         module_name="data_loader_add2d",
#         sample_idx=sample_idx,
#         save_dir=OUTPUT_DIR
#     )
#     print("✅ 数据模块完成")

#     # 7.2 模型前向模块（UniMolModel）
#     print("--- 模型模块 ---")
#     # 构造输入张量（依赖全局Ascend配置）
#     ms_atoms = ms.Tensor(ms_data_output["atoms"], dtype=ms.float32).expand_dims(0)
#     ms_coords = ms.Tensor(ms_data_output["coordinates"], dtype=ms.float32).expand_dims(0)
#     ms_distance = ms.Tensor(ms_data_output.get("distance", np.zeros((1, ms_atoms.shape[1], ms_atoms.shape[1]))), dtype=ms.float32)
#     ms_edge_type = ms.Tensor(ms_data_output.get("edge_type", np.zeros((1, ms_atoms.shape[1], ms_atoms.shape[1]))), dtype=ms.int32)
#     # 模型前向（无设备操作）
#     encoder_rep, encoder_pair_rep = ms_model(
#         src_tokens=ms_atoms,
#         src_distance=ms_distance,
#         src_coord=ms_coords,
#         src_edge_type=ms_edge_type,
#         features_only=True
#     )
#     # 保存模型输出
#     ms_model_output_np = {
#         "encoder_rep": encoder_rep.asnumpy(),
#         "encoder_pair_rep": encoder_pair_rep.asnumpy()
#     }
#     save_output(
#         output_data=ms_model_output_np,
#         module_name="unimol_model_forward",
#         sample_idx=sample_idx,
#         save_dir=OUTPUT_DIR
#     )
#     print("✅ 模型模块完成")

#     # 7.3 损失计算模块（MolConfGLoss）
#     print("--- 损失模块 ---")
#     if hasattr(ms_model, "pair2coord_proj") and args.masked_coord_loss > 0:
#         delta_pos = ms.ops.unsqueeze(ms_coords, 1) - ms.ops.unsqueeze(ms_coords, 2)
#         attn_probs = ms_model.pair2coord_proj(encoder_pair_rep)
#         atom_num = ms.ops.sum(1 - ms.ops.equal(ms_atoms, pad_idx).astype(ms.float32), dim=1).reshape(-1, 1, 1, 1)
#         coord_update = delta_pos / atom_num * attn_probs
#         pred_coords = ms_coords + coord_update.sum(dim=2)
#         # 计算损失
#         ms_loss_module = MolConfGLoss()
#         ms_loss = ms_loss_module(pred_coords, ms_coords)
#         # 保存损失
#         save_output(
#             output_data={"loss": ms_loss.asnumpy()},
#             module_name="conf_gen_loss",
#             sample_idx=sample_idx,
#             save_dir=OUTPUT_DIR
#         )
#         print("✅ 损失模块完成")
#     else:
#         print("⚠️  跳过损失模块（未启用坐标预测）")

# print(f"\n🎉 所有样本处理完成！输出目录：{OUTPUT_DIR}")



# import sys
# import os
# # -------------------------- mindspore_ascend_output.py 关键配置 --------------------------
# import mindspore as ms
# from unimol.models.unimol import UniMolModel
# import argparse

# # 2. 创建空的 args 配置对象（存储模型超参）
# args = argparse.Namespace()

# # 3. 显式设置模型超参（根据你的需求调整，参考 UniMolModel 的 base_architecture 默认值）
# # 核心超参：与你之前的配置一致（如 encoder_layers=6，encoder_embed_dim=256）
# args.encoder_layers = 6                # 编码器层数（对应 Transformer 层数，之前用的 6）
# args.encoder_embed_dim = 256           # 嵌入维度（对应之前的 hidden_size=256）
# args.encoder_ffn_embed_dim = 1024      # FFN 层维度（通常是 embed_dim 的 4 倍，256*4=1024）
# args.encoder_attention_heads = 8       # 注意力头数（根据 embed_dim 调整，256/8=32，合理值）
# args.dropout = 0.1                     # 整体 dropout 概率（之前用的 0.1）
# args.emb_dropout = 0.1                 # 嵌入层 dropout（默认值）
# args.attention_dropout = 0.1           # 注意力层 dropout（默认值）
# args.activation_dropout = 0.0          # 激活层 dropout（默认值）
# args.max_seq_len = 256                 # 最大序列长度（原子数上限，需覆盖你的样本）
# args.activation_fn = "gelu"            # 激活函数（UniMol 常用 gelu）
# args.mode = "infer"                    # 模式：infer（推理，避免训练相关逻辑）
# args.masked_token_loss = -1.0          # 关闭掩码 token 损失（推理时不用）
# args.masked_coord_loss = -1.0          # 关闭坐标掩码损失（推理时不用）
# args.masked_dist_loss = -1.0           # 关闭距离掩码损失（推理时不用）
# args.delta_pair_repr_norm_loss = -1.0  # 关闭归一化损失（推理时不用）

# # 4. 调用 base_architecture 补全默认超参（确保所有必要参数都有值）
# # 注意：base_architecture 函数在 UniMolModel 所在文件中，需先导入
# from unimol.models.unimol import base_architecture
# base_architecture(args)

# # 5. 验证 args 是否构造成功（可选，用于调试）
# print("✅ args 对象构造完成！关键超参：")
# print("   - 编码器层数：{}".format(args.encoder_layers))
# print("   - 嵌入维度：{}".format(args.encoder_embed_dim))
# print("   - 注意力头数：{}".format(args.encoder_attention_heads))

# # -------------------------- 之后再调用 build_model（此时 args 已定义） --------------------------
# # 创建模拟 task 对象（你之前的代码，确保保留）
# class MockTask:
#     def __init__(self, dictionary):
#         self.dictionary = dictionary

# # 加载原子字典（你之前的代码，确保保留）
# from unicore.data import Dictionary
# DICTIONARY_PATH = "/home/ma-user/work/Uni-Mol/unimol/example_data/molecule/dict.txt"  # 你的字典路径
# atom_dict = Dictionary.load(DICTIONARY_PATH)
# mock_task = MockTask(dictionary=atom_dict)

# # 现在调用 build_model，args 已定义，不会报 NameError
# from unimol.models.unimol import UniMolModel
# ms_model = UniMolModel.build_model(args=args, task=mock_task)
# ms_model.set_train(False)  # 推理模式
# print("✅ UniMolModel 初始化成功！")
# # 1. 配置全局默认设备：强制后续所有张量/模块初始化时落在 Ascend:0
# ms.context.set_context(
#     device_target="Ascend",  # 目标设备类型：必须是 Ascend
#     device_id=0,             # 设备编号：与你的 NPU 编号一致（通常是 0）
#     mode=ms.GRAPH_MODE,      # 图模式（UniMol 必需，避免动态图兼容性问题）
#     enable_graph_kernel=False  # 关闭图核优化，减少内核生成 bug（可选，但对旧版本友好）
# )

# # 2. 验证全局配置是否生效（可选，用于调试）
# current_target = ms.context.get_context("device_target")
# current_id = ms.context.get_context("device_id")
# print("✅ 全局设备配置生效：target={}，device_id={}".format(current_target, current_id))

# # 后续导入和模型创建代码...
# import unimol
# # ...
# ms_model = UniMolModel.build_model(args=args, task=mock_task)  # 此时创建的模型权重默认在 Ascend:0
# # 替换为你的 unimol 源码根目录（就是 pip show unimol 显示的 Location）
# # 示例：UNIMOL_ROOT = "/home/ma-user/work/Uni-Mol/unimol"
# UNIMOL_ROOT = "/home/ma-user/work/Uni-Mol/unimol/unimol"

# # 将 unimol 根目录添加到 Python 搜索路径（优先搜索）
# if UNIMOL_ROOT not in sys.path:
#     sys.path.insert(0, UNIMOL_ROOT)
#     print(f"✅ 已手动添加 unimol 路径到 Python：{UNIMOL_ROOT}")
# else:
#     print(f"✅ unimol 路径已在 Python 搜索路径中：{UNIMOL_ROOT}")

# # 验证是否能找到 unimol 模块（可选，用于调试）
# try:
#     import unimol
#     print(f"✅ 成功导入 unimol！版本：{unimol.__version__ if hasattr(unimol, '__version__') else '未知'}")
# except ImportError:
#     print(f"❌ 仍无法导入 unimol，请检查 UNIMOL_ROOT 是否正确：{UNIMOL_ROOT}")
#     sys.exit()  # 路径错了就停止，避免后续报错
# # ----------------------------------------------------------------------------------------
# # mindspore_ascend_output.py（Ascend端运行的脚本）
# import numpy as np
# import mindspore as ms
# import os
# from unicore.data import Dictionary
# # 导入通用工具函数（必须和脚本在同一文件夹）
# from precision_utils import set_seed, save_output

# # -------------------------- 1. 配置Ascend环境（不用改） --------------------------
# ms.context.set_context(
#     device_target="Ascend",  # 固定为Ascend
#     mode=ms.GRAPH_MODE,      # 推理模式，固定
#     device_id=0              # NPU编号，通常是0，若有多个填1/2等
# )
# set_seed(seed=42)  # 固定随机种子，和PyTorch一致

# # -------------------------- 2. 必须修改的3个路径（按你的实际情况改） --------------------------
# # 路径1：固定测试集的路径（你刚上传的uni_mol_test_data.npz）
# # 示例：因为你上传到了当前文件夹，所以路径是"./uni_mol_test_data.npz"（不用改，除非你放别的地方）
# TEST_DATA_PATH = "/home/ma-user/work/Uni-Mol/unimol/Alignment/uni_mol_test_data.npz"

# # 路径2：原子字典的路径（Uni-Mol自带的atom_dict.txt，你上传到哪里就填哪里）
# # 示例：若你把atom_dict.txt上传到了./unimol/dict/文件夹，就填这个路径
# DICTIONARY_PATH = "/home/ma-user/work/Uni-Mol/unimol/example_data/molecule/dict.txt"

# # 路径3：输出文件保存目录（生成的MindSpore输出文件放这里，不用改，自动创建）
# OUTPUT_DIR = "./mindspore_ascend_outputs"

# # -------------------------- 3. 导入你修改好的MindSpore版模块（必须和你的代码路径一致） --------------------------
# # 示例：从unimol/data/导入数据模块，unimol/models/导入模型模块，unimol/losses/导入损失模块
# from unimol.data.add_2d_conformer_dataset import Add2DConformerDataset  # 数据模块
# from unimol.models.unimol import UniMolModel                          # 模型模块
# from unimol.losses.conf_gen import MolConfGLoss                        # 损失模块

# # -------------------------- 4. 加载测试集（不用改） --------------------------
# if not os.path.exists(TEST_DATA_PATH):
#     raise FileNotFoundError(f"测试集没找到！路径：{TEST_DATA_PATH}，请重新上传")
# test_data = np.load(TEST_DATA_PATH, allow_pickle=True)["test_data"]
# print(f"✅ 加载测试集成功！共{len(test_data)}个样本")

# # -------------------------- 5. 初始化原子字典（不用改） --------------------------
# if not os.path.exists(DICTIONARY_PATH):
#     raise FileNotFoundError(f"原子字典没找到！路径：{DICTIONARY_PATH}，请重新上传")
# atom_dict = Dictionary.load(DICTIONARY_PATH)
# print(f"✅ 加载原子字典成功！共{len(atom_dict)}个原子类型")

# # 新增：打印 padding_idx 和字典长度，验证有效性
# pad_idx = atom_dict.pad()
# dict_len = len(atom_dict)
# print(f"🔍 原子字典验证：")
# print(f"   - 字典长度（原子类型数）：{dict_len}")
# print(f"   - padding_idx（填充索引）：{pad_idx}")
# print(f"   - padding_idx 是否有效（0 ≤ pad_idx < dict_len）：{0 <= pad_idx < dict_len}")

# # 如果 padding_idx 无效，直接报错并提示
# if not (0 <= pad_idx < dict_len):
#     raise ValueError(
#         f"❌ 无效的 padding_idx！当前 pad_idx={pad_idx}，字典长度={dict_len}\n"
#         f"要求：0 ≤ pad_idx < dict_len（填充索引必须是字典内的有效索引）\n"
#         f"请检查原子字典文件 {DICTIONARY_PATH} 的生成逻辑，确保 pad() 返回合法值。"
#     )
# print(f"✅ 加载原子字典成功！共{dict_len}个原子类型，padding_idx={pad_idx}")

# # -------------------------- 新增1：构造 UniMolModel 需要的 args 配置对象 --------------------------
# import argparse  # 用于创建配置对象

# # 1. 创建空的配置对象
# args = argparse.Namespace()

# # 2. 设置模型超参（参考 base_architecture 函数的默认值，可根据你的PyTorch端调整）
# # 核心超参：和你之前的 hidden_size=256、num_layers=6 对应
# args.encoder_layers = 6                # 对应之前的 num_layers（编码器层数）
# args.encoder_embed_dim = 256           # 对应之前的 hidden_size（嵌入维度）
# args.encoder_ffn_embed_dim = 1024      # FFN层维度（默认是 embed_dim 的4倍，可调整）
# args.encoder_attention_heads = 8       # 注意力头数（默认值，可调整）
# args.dropout = 0.1                     #  dropout 概率（和之前一致）
# args.emb_dropout = 0.1                 # 嵌入层 dropout（默认值）
# args.attention_dropout = 0.1           # 注意力层 dropout（默认值）
# args.activation_dropout = 0.0          # 激活层 dropout（默认值）
# args.max_seq_len = 256                 # 最大序列长度（和你的 max_atoms 一致）
# args.activation_fn = "gelu"            # 激活函数（默认值，和PyTorch一致）
# args.mode = "infer"                    # 模式：infer（推理），避免训练相关逻辑
# args.masked_token_loss = -1.0          # 关闭掩码token损失（推理时不用）
# args.masked_coord_loss = -1.0          # 关闭坐标掩码损失（推理时不用）
# args.masked_dist_loss = -1.0           # 关闭距离掩码损失（推理时不用）
# args.delta_pair_repr_norm_loss = -1.0  # 关闭归一化损失（推理时不用）

# # 3. 调用 base_architecture 函数补全默认参数（确保所有必要参数都有值）
# # 注意：base_architecture 函数在 UniMolModel 所在文件中定义，需先导入
# from unimol.models.unimol import base_architecture
# base_architecture(args)
# print(f"✅ 构造 args 配置对象成功！编码器层数：{args.encoder_layers}，嵌入维度：{args.encoder_embed_dim}")

# # -------------------------- 新增2：创建模拟 task 对象（适配 build_model 方法） --------------------------
# # UniMolModel 推荐用 build_model 类方法初始化，需传入 task 对象（含 dictionary 属性）
# class MockTask:
#     def __init__(self, dictionary):
#         self.dictionary = dictionary  # task 对象必须有 dictionary 属性

# mock_task = MockTask(dictionary=atom_dict)
# print(f"✅ 创建模拟 task 对象成功！")

# # -------------------------- 新增3：正确初始化 UniMolModel（用 build_model 方法） --------------------------
# # 优先用 build_model 方法（自动从 task 取 dictionary，避免手动传参错误）
# from unimol.models.unimol import UniMolModel
# ms_model = UniMolModel.build_model(args=args, task=mock_task)
# ms_model.set_train(False)  # 推理模式，固定
# print(f"✅ UniMolModel 初始化成功！")


# # -------------------------- 6. 运行模块并保存输出（不用改） --------------------------
# # 创建输出目录
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # 逐个样本运行
# for sample_idx, sample in enumerate(test_data):
#     print(f"\n=== 处理第{sample_idx}个样本 ===")
    
#     # 模块1：数据加载（Add2DConformerDataset）
#     print("--- 运行数据模块 ---")
#     dataset_input = [{
#         "smi": sample["smi"],
#         "atoms": sample["atoms"],
#         "coordinates": sample["coordinates"]
#     }]
#     ms_data_module = Add2DConformerDataset(
#         dataset=dataset_input,
#         smi="smi",
#         atoms="atoms",
#         coordinates="coordinates"
#     )
#     ms_data_output = ms_data_module[0]
#     # 保存数据模块输出
#     save_output(
#         output_data=ms_data_output,
#         module_name="data_loader_add2d",
#         sample_idx=sample_idx,
#         save_dir=OUTPUT_DIR
#     )

#     # 模块2：模型前向（UniMolModel）
#     print("--- 运行模型模块 ---")
#     # 构造模型输入（和PyTorch一致）
#     ms_atoms = ms.Tensor(ms_data_output["atoms"], dtype=ms.float32).expand_dims(0)
#     ms_coords = ms.Tensor(ms_data_output["coordinates"], dtype=ms.float32).expand_dims(0)
#     # 初始化模型（参数要和PyTorch一致，比如hidden_size=256）
#     ms_model = UniMolModel(
#         atom_dict_size=len(atom_dict),
#         hidden_size=256,  # 若你的模型用了其他值，这里要改
#         num_layers=6,     # 同上，和PyTorch一致
#         dropout=0.1       # 同上
#     )
#     ms_model.set_train(False)  # 推理模式，固定
#     ms_model_output = ms_model(ms_atoms, ms_coords)
#     # 转为numpy数组（方便保存）
#     if isinstance(ms_model_output, dict):
#         ms_model_output_np = {k: v.asnumpy() for k, v in ms_model_output.items()}
#     else:
#         ms_model_output_np = ms_model_output.asnumpy()
#     # 保存模型输出
#     save_output(
#         output_data=ms_model_output_np,
#         module_name="unimol_model_forward",
#         sample_idx=sample_idx,
#         save_dir=OUTPUT_DIR
#     )

#     # 模块3：损失计算（ConfGenLoss）
#     print("--- 运行损失模块 ---")
#     ms_target_coords = ms_coords.clone()
#     ms_loss_module = MolConfGLoss()
#     ms_loss = ms_loss_module(ms_model_output["pred_coords"], ms_target_coords)
#     # 保存损失输出
#     save_output(
#         output_data={"loss": ms_loss.asnumpy()},
#         module_name="conf_gen_loss",
#         sample_idx=sample_idx,
#         save_dir=OUTPUT_DIR
#     )

# print(f"\n🎉 所有样本运行完成！输出文件在：{OUTPUT_DIR}")
# print("下一步：把这个文件夹下载到本地！")