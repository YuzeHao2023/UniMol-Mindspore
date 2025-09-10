# Copyright (c) DP Technology.
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import contextlib
import importlib
import logging
import os
import sys
import warnings
import numpy as np  
from copy import deepcopy
from functools import partial
from typing import List, Callable, Any, Dict
import mindspore as ms  
import mindspore.ops as F
from mindspore import ops, Tensor  

try:
    import unicore_fused_multi_tensor

    HAS_MULTI_TENSOR = True
except:
    print("fused_multi_tensor is not installed correctly")
    HAS_MULTI_TENSOR = False

try:
    import unicore_fused_rounding

    HAS_FUSED_ROUNDING = True
except:
    print("fused_rounding is not installed correctly")
    HAS_FUSED_ROUNDING = False

# 设备能力检查（仅GPU环境执行，避免Ascend环境报错）
device_target = ms.get_context("device_target")
if device_target == "GPU":
    try:
        gpu_capability = ms.get_device_capability()[0]
        if gpu_capability < 7:
            HAS_MULTI_TENSOR = False
            HAS_FUSED_ROUNDING = False
    except:
        HAS_MULTI_TENSOR = False
        HAS_FUSED_ROUNDING = False
else:
    # Ascend/NPU环境不支持GPU融合操作
    HAS_MULTI_TENSOR = False
    HAS_FUSED_ROUNDING = False

logger = logging.getLogger(__name__)


def apply_to_sample(f, sample):
    if hasattr(sample, "__len__") and len(sample) == 0:
        return {}

    def _apply(x):
        if isinstance(x, Tensor):  # 替换torch.is_tensor为MindSpore张量判断
            return f(x)
        elif isinstance(x, dict):
            return {key: _apply(value) for key, value in x.items()}
        elif isinstance(x, list):
            return [_apply(x) for x in x]
        elif isinstance(x, tuple):
            return tuple(_apply(x) for x in x)
        elif isinstance(x, set):
            return {_apply(x) for x in x}
        else:
            return x

    return apply_to_sample(_move_to_device, sample)


def move_to_device(sample, device=None):
    """替换move_to_cuda，MindSpore统一用device管理（适配Ascend设备格式）"""
    device = device or ms.get_context("device_id")  # 获取当前设备ID
    if isinstance(device, int):
        # 设备字符串格式（Ascend为"Ascend:0"，GPU为"GPU:0"）
        device = f"{device_target}:{device}"

    def _move_to_device(tensor):
        return tensor.to(device)  # MindSpore的to方法支持设备迁移

    return apply_to_sample(_move_to_device, sample)


def move_to_cpu(sample):
    """移动到CPU并处理半精度张量"""
    def _move_to_cpu(tensor):
        # MindSpore对CPU上的半精度支持有限，转为float32
        if tensor.dtype in {ms.bfloat16, ms.float16}:
            tensor = tensor.astype(ms.float32)
        return tensor.to("CPU")

    return apply_to_sample(_move_to_cpu, sample)


def multi_tensor_total_norm(grads, chunk_size=2048 * 32) -> Tensor:
    per_device_grads = {}
    norms = []
    for grad in grads:
        # Ascend环境下获取设备方式（避免GPU专属属性报错）
        device = grad.device if hasattr(grad, "device") else f"{device_target}:{ms.get_context('device_id')}"
        dtype = grad.dtype
        if device not in per_device_grads:
            per_device_grads[device] = {}
        if dtype not in per_device_grads[device]:
            per_device_grads[device][dtype] = []
        per_device_grads[device][dtype].append(grad)
    
    for device in per_device_grads.keys():
        for dtype in per_device_grads[device].keys():
            cur_grads = per_device_grads[device][dtype]
            # 仅GPU环境使用融合操作，Ascend环境跳过
            if HAS_MULTI_TENSOR and device.startswith("GPU"):
                norm = unicore_fused_multi_tensor.l2norm(chunk_size, [cur_grads])
                norms.append(norm)
            else:
                # 替换torch.norm为MindSpore的ops.norm
                norms += [ops.norm(g, ord=2, dtype=ms.float32) for g in cur_grads]
    
    total_norm = ops.norm(Tensor(norms), ord=2, dtype=ms.float32)
    return total_norm


# @ms.no_grad  
def clip_grad_norm_(params, max_norm, aggregate_norm_fn=None) -> Tensor:
    if isinstance(params, Tensor):
        params = [params]
    params = list(params)
    # 筛选有梯度的参数
    grads = [p.grad for p in filter(lambda p: p.grad is not None, params)]
    if len(grads) == 0:
        if len(params) > 0:
            return params[0].copy().fill(0.0)
        else:
            return Tensor(0.0)

    if len(grads) == 1:
        total_norm = ops.norm(grads[0], ord=2, dtype=ms.float32)
    else:
        total_norm = multi_tensor_total_norm(grads)

    if aggregate_norm_fn is not None:
        total_norm = aggregate_norm_fn(total_norm)

    if max_norm > 0:
        max_norm = float(max_norm)
        clip_coef = (max_norm / (total_norm + 1e-6)).clip(max=1.0)  # 替换clamp_为clip
        for g in grads:
            g *= clip_coef
    return total_norm


def import_user_module(args):
    """导入用户模块，逻辑与PyTorch版本一致"""
    module_path = getattr(args, "user_dir", None)
    if module_path is not None:
        module_path = os.path.abspath(args.user_dir)
        if not os.path.exists(module_path) and not os.path.isfile(
            os.path.dirname(module_path)
        ):
            unicore_rel_path = os.path.join(os.path.dirname(__file__), args.user_dir)
            if os.path.exists(unicore_rel_path):
                module_path = unicore_rel_path
            else:
                unicore_rel_path = os.path.join(
                    os.path.dirname(__file__), "..", args.user_dir
                )
                if os.path.exists(unicore_rel_path):
                    module_path = unicore_rel_path
                else:
                    raise FileNotFoundError(module_path)

        import_user_module.memo = getattr(import_user_module, "memo", set())
        if module_path not in import_user_module.memo:
            import_user_module.memo.add(module_path)

            module_parent, module_name = os.path.split(module_path)
            if module_name not in sys.modules:
                sys.path.insert(0, module_parent)
                importlib.import_module(module_name)
            else:
                raise ImportError(
                    "Failed to import --user-dir={} because the corresponding module name "
                    "({}) is not globally unique. Please rename the directory to "
                    "something unique and try again.".format(module_path, module_name)
                )


def get_activation_fn(activation: str) -> Callable:
    """获取激活函数，替换为MindSpore实现"""
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    elif activation == "tanh":
        return ops.tanh  # MindSpore的tanh在ops中
    elif activation == "linear":
        return lambda x: x
    else:
        raise RuntimeError(f"--activation-fn {activation} not supported")


def get_available_activation_fns() -> List:
    return [
        "relu",
        "gelu",
        "tanh",
        "linear",
    ]


def has_parameters(module):
    """检查模块是否有可训练参数"""
    try:
        next(module.parameters())
        return True
    except StopIteration:
        return False


def get_rng_state():
    """获取随机数状态，替换为MindSpore的实现（适配多设备）"""
    state = {"mindspore_rng_state": ms.get_rng_state()}  # MindSpore的全局随机状态
    if device_target == "GPU":
        state["gpu_rng_state"] = ms.random.get_rng_state()  # GPU随机状态
    elif device_target == "Ascend":
        # Ascend环境随机状态获取（MindSpore 2.x支持）
        state["ascend_rng_state"] = ms.random.get_rng_state()
    return state


def set_rng_state(state):
    """设置随机数状态（适配多设备）"""
    ms.set_rng_state(state["mindspore_rng_state"])
    if device_target == "GPU" and "gpu_rng_state" in state:
        ms.random.set_rng_state(state["gpu_rng_state"])
    elif device_target == "Ascend" and "ascend_rng_state" in state:
        ms.random.set_rng_state(state["ascend_rng_state"])


@contextlib.contextmanager
def mindspore_seed(seed, *addl_seeds):
    """MindSpore的种子上下文管理器，替换torch_seed（修复numpy未导入问题）"""
    if seed is None:
        yield
        return

    def check_seed(s):
        assert isinstance(s, (int, np.int32, np.int64))  # 依赖numpy，已新增导入

    check_seed(seed)
    if len(addl_seeds) > 0:
        for s in addl_seeds:
            check_seed(s)
        seed = int(hash((seed, *addl_seeds)) % 1e8)
    
    state = get_rng_state()
    ms.set_seed(seed)  # 设置全局种子
    if device_target == "GPU":
        ms.random.set_seed(seed)  # GPU种子
    elif device_target == "Ascend":
        ms.random.set_seed(seed)  # Ascend种子
    try:
        yield
    finally:
        set_rng_state(state)


class DeviceEnvironment(object):
    """设备环境类（移除GPU硬编码，适配Ascend/NPU）"""
    def __init__(self):
        cur_device = ms.get_context("device_id")
        # 多设备兼容：获取设备属性（GPU/Ascend通用）
        try:
            prop = ms.get_device_properties(f"{device_target}:{cur_device}")
        except:
            # 兜底：若无法获取属性，填充默认值
            prop = {
                "name": f"{device_target} Device {cur_device}",
                "compute_capability": (0, 0) if device_target != "GPU" else (7, 0),
                "total_memory": 0
            }
        
        self.name = prop["name"]
        self.major = prop["compute_capability"][0]
        self.minor = prop["compute_capability"][1]
        # 内存转换为GB（MindSpore设备属性内存单位为字节）
        self.total_memory_in_GB = prop["total_memory"] / (1024 ** 3) if prop["total_memory"] > 0 else 0.0

    @staticmethod
    def pretty_print_device_env_list(device_env_list):
        num_workers = len(device_env_list)
        device_type = device_env_list[0].name.split()[0] if device_env_list else "Device"
        center = f"{device_type} environments for all {num_workers} workers"
        banner_len = 40 - len(center) // 2
        first_line = "*" * banner_len + center + "*" * banner_len
        logger.info(first_line)
        for r, env in enumerate(device_env_list):
            logger.info(
                f"rank {r:3d}: "
                f"capabilities = {env.major:2d}.{env.minor:<2d} ; "
                f"total memory = {env.total_memory_in_GB:.3f} GB ; "
                f"name = {env.name:40s}"
            )
        logger.info(first_line)


def csv_str_list(x):
    return x.split(",")


def eval_str_list(x, type=float):
    if x is None:
        return None
    if isinstance(x, str):
        x = eval(x)
    try:
        return list(map(type, x))
    except TypeError:
        return [type(x)]


def eval_str_dict(x, type=dict):
    if x is None:
        return None
    if isinstance(x, str):
        x = eval(x)
    return x


def eval_bool(x, default=False):
    if x is None:
        return default
    try:
        return bool(eval(x))
    except TypeError:
        return default


def checkpoint_sequential(
    functions,
    input,
    enabled=True,
):
    """MindSpore 2.6梯度检查点实现（使用官方推荐的ops.checkpoint）"""
    def wrap_tuple(a):
        return (a,) if not isinstance(a, tuple) else a

    def exec(func, a):
        return wrap_tuple(func(*a))

    def get_wrap_exec(func):
        def wrap_exec(*a):
            return exec(func, a)
        return wrap_exec

    input = wrap_tuple(input)
    is_grad_enabled = ms.is_grad_enabled()  # 替换torch.is_grad_enabled()

    if enabled and is_grad_enabled:
        for func in functions:
            # MindSpore 2.6推荐使用ops.checkpoint实现梯度检查点
            wrap_func = get_wrap_exec(func)
            # 梯度检查点：preserve_graph=True确保反向计算正常
            input = ops.checkpoint(wrap_func, *input, preserve_graph=True)
    else:
        for func in functions:
            input = exec(func, input)
    return input


def permute_final_dims(tensor: Tensor, inds: List[int]):
    """维度重排，替换torch.permute（MindSpore transpose适配）"""
    zero_index = -1 * len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    permutation = first_inds + [zero_index + i for i in inds]
    return tensor.transpose(permutation)


def flatten_final_dims(t: Tensor, num_dims: int):
    """展平最后几个维度，替换torch.reshape（MindSpore reshape兼容）"""
    return t.reshape(t.shape[:-num_dims] + (-1,))


def masked_mean(mask, value, dim, eps=1e-10):
    """带掩码的均值计算（MindSpore broadcast_to适配）"""
    mask = mask.broadcast_to(value.shape)  # 替换torch.expand
    sum_val = ops.sum(mask * value, axis=dim)  # axis对应PyTorch的dim
    sum_mask = ops.sum(mask, axis=dim)
    return sum_val / (eps + sum_mask)


def dict_multimap(fn, dicts):
    first = dicts[0]
    new_dict = {}
    for k, v in first.items():
        all_v = [d[k] for d in dicts]
        if isinstance(v, dict):
            new_dict[k] = dict_multimap(fn, all_v)
        else:
            new_dict[k] = fn(all_v)
    return new_dict


def one_hot(x, num_classes, dtype=ms.float32):
    """替换torch.one_hot实现（MindSpore one_hot适配）"""
    # MindSpore one_hot要求输入为int32，深度为num_classes
    x_one_hot = ops.one_hot(x.astype(ms.int32), num_classes, 1.0, 0.0, dtype=dtype)
    return x_one_hot


def batched_gather(data, inds, dim=0, num_batch_dims=0):
    """批量gather操作，替换torch.gather（MindSpore索引逻辑适配）"""
    assert dim < 0 or dim - num_batch_dims >= 0
    ranges = []
    for i, s in enumerate(data.shape[:num_batch_dims]):
        r = Tensor(range(s), dtype=ms.int32)
        r = r.reshape((*((1,) * i), -1, *((1,) * (len(inds.shape) - i - 1))))
        ranges.append(r)

    remaining_dims = [slice(None) for _ in range(len(data.shape) - num_batch_dims)]
    gather_dim = dim - num_batch_dims if dim >= 0 else dim
    remaining_dims[gather_dim] = inds
    ranges.extend(remaining_dims)
    return data[ranges]


def dict_map(fn, dic, leaf_type):
    new_dict = {}
    for k, v in dic.items():
        if isinstance(v, dict):
            new_dict[k] = dict_map(fn, v, leaf_type)
        else:
            new_dict[k] = tree_map(fn, v, leaf_type)
    return new_dict


def tree_map(fn, tree, leaf_type):
    if isinstance(tree, dict):
        return dict_map(fn, tree, leaf_type)
    elif isinstance(tree, list):
        return [tree_map(fn, x, leaf_type) for x in tree]
    elif isinstance(tree, tuple):
        return tuple([tree_map(fn, x, leaf_type) for x in tree])
    elif isinstance(tree, leaf_type):
        try:
            return fn(tree)
        except:
            raise ValueError(f"cannot apply {fn} on {tree}.")
    else:
        raise ValueError(f"{type(tree)} not supported")


tensor_tree_map = partial(tree_map, leaf_type=Tensor)


def fp32_to_bf16_sr(t, o):
    """FP32转BF16（带随机舍入，适配Ascend环境）"""
    # 仅GPU环境使用融合库，Ascend环境直接转换
    if HAS_FUSED_ROUNDING and device_target == "GPU" and hasattr(t, "device") and t.device.startswith("GPU"):
        unicore_fused_rounding.fp32_to_bf16_sr(t, o)
    else:
        # MindSpore随机舍入逻辑（Ascend兼容）
        r = (ops.rand(t.shape, device=t.device, dtype=ms.float32) - 0.5) / 256
        m, e = ops.frexp(t)  # 替换torch.frexp
        t = t + ops.ldexp(r, e)  # 替换torch.ldexp
        o.copy_(t.astype(ms.bfloat16))  # MindSpore Tensor.copy_适配


def set_jit_fusion_options():
    """MindSpore的JIT融合选项设置（适配Ascend/GPU）"""
    #  Ascend环境推荐启用图核融合，GPU环境启用O2优化
    if device_target == "Ascend":
        ms.set_context(jit_level='O2', enable_graph_kernel=True)
    elif device_target == "GPU":
        ms.set_context(jit_level='O2', enable_graph_kernel=False)


@contextlib.contextmanager
def validate_with_ema(trainer, ema=False):
    if not ema:
        yield
        return
    _wrapped_model = trainer._wrapped_model
    trainer._wrapped_model = deepcopy(trainer.ema.model_ema)
    if trainer.args.fp16:
        trainer._wrapped_model = trainer._wrapped_model.astype(ms.float16)  # 替换PyTorch的half()
    elif trainer.args.bf16:
        trainer._wrapped_model = trainer._wrapped_model.astype(ms.bfloat16)  # 替换PyTorch的bfloat16()

    try:
        yield
    finally:
        del trainer._wrapped_model
        trainer._wrapped_model = _wrapped_model
# import contextlib
# import importlib
# import logging
# import os
# import sys
# import warnings
# from copy import deepcopy
# from functools import partial
# from typing import List, Callable, Any, Dict
# import torch
# import torch.utils.checkpoint
# import torch.nn.functional as F

# try:
#     import unicore_fused_multi_tensor

#     HAS_MULTI_TENSOR = True
# except:
#     print("fused_multi_tensor is not installed corrected")
#     HAS_MULTI_TENSOR = False

# try:
#     import unicore_fused_rounding

#     HAS_FUSED_ROUNDING = True
# except:
#     print("fused_rounding is not installed corrected")
#     HAS_FUSED_ROUNDING = False

# if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 7:
#     HAS_MULTI_TENSOR = False
#     HAS_FUSED_ROUNDING = False

# logger = logging.getLogger(__name__)


# def apply_to_sample(f, sample):
#     if hasattr(sample, "__len__") and len(sample) == 0:
#         return {}

#     def _apply(x):
#         if torch.is_tensor(x):
#             return f(x)
#         elif isinstance(x, dict):
#             return {key: _apply(value) for key, value in x.items()}
#         elif isinstance(x, list):
#             return [_apply(x) for x in x]
#         elif isinstance(x, tuple):
#             return tuple(_apply(x) for x in x)
#         elif isinstance(x, set):
#             return {_apply(x) for x in x}
#         else:
#             return x

#     return _apply(sample)


# def move_to_cuda(sample, device=None):
#     device = device or torch.cuda.current_device()

#     def _move_to_cuda(tensor):
#         # non_blocking is ignored if tensor is not pinned, so we can always set
#         # to True (see github.com/PyTorchLightning/pytorch-lightning/issues/620)
#         return tensor.to(device=device, non_blocking=True)

#     return apply_to_sample(_move_to_cuda, sample)


# def move_to_cpu(sample):

#     def _move_to_cpu(tensor):
#         # PyTorch has poor support for half tensors (float16) on CPU.
#         # Move any such tensors to float32.
#         if tensor.dtype in {torch.bfloat16, torch.float16}:
#             tensor = tensor.to(dtype=torch.float32)
#         return tensor.cpu()

#     return apply_to_sample(_move_to_cpu, sample)


# def multi_tensor_total_norm(grads, chunk_size=2048 * 32) -> torch.Tensor:
#     per_device_grads = {}
#     norms = []
#     for grad in grads:
#         device = grad.device
#         dtype = grad.dtype
#         if device not in per_device_grads:
#             per_device_grads[device] = {}
#         if dtype not in per_device_grads[device]:
#             per_device_grads[device][dtype] = []
#         per_device_grads[device][dtype].append(grad)
#     for device in per_device_grads.keys():
#         for dtype in per_device_grads[device].keys():
#             cur_grads = per_device_grads[device][dtype]
#             if HAS_MULTI_TENSOR and device.type == "cuda":
#                 norm = unicore_fused_multi_tensor.l2norm(chunk_size, [cur_grads])
#                 norms.append(norm)
#             else:
#                 norms += [torch.norm(g, p=2, dtype=torch.float32) for g in cur_grads]
#     total_norm = torch.norm(torch.stack(norms), p=2, dtype=torch.float32)
#     return total_norm


# @torch.no_grad()
# def clip_grad_norm_(params, max_norm, aggregate_norm_fn=None) -> torch.Tensor:
#     if isinstance(params, torch.Tensor):
#         params = [params]
#     params = list(params)
#     grads = [p.grad.detach() for p in filter(lambda p: p.grad is not None, params)]
#     if len(grads) == 0:
#         if len(params) > 0:
#             return params[0].new_tensor(0.0)
#         else:
#             return torch.tensor(0.0)

#     if len(grads) == 1:
#         total_norm = torch.norm(grads[0], p=2, dtype=torch.float32)
#     else:
#         total_norm = multi_tensor_total_norm(grads)

#     if aggregate_norm_fn is not None:
#         total_norm = aggregate_norm_fn(total_norm)

#     if max_norm > 0:
#         max_norm = float(max_norm)
#         clip_coef = (max_norm / (total_norm + 1e-6)).clamp_(max=1)
#         for g in grads:
#             g.mul_(clip_coef)
#     return total_norm


# def import_user_module(args):
#     module_path = getattr(args, "user_dir", None)
#     if module_path is not None:
#         module_path = os.path.abspath(args.user_dir)
#         if not os.path.exists(module_path) and not os.path.isfile(
#             os.path.dirname(module_path)
#         ):
#             unicore_rel_path = os.path.join(os.path.dirname(__file__), args.user_dir)
#             if os.path.exists(unicore_rel_path):
#                 module_path = unicore_rel_path
#             else:
#                 unicore_rel_path = os.path.join(
#                     os.path.dirname(__file__), "..", args.user_dir
#                 )
#                 if os.path.exists(unicore_rel_path):
#                     module_path = unicore_rel_path
#                 else:
#                     raise FileNotFoundError(module_path)

#         # ensure that user modules are only imported once
#         import_user_module.memo = getattr(import_user_module, "memo", set())
#         if module_path not in import_user_module.memo:
#             import_user_module.memo.add(module_path)

#             module_parent, module_name = os.path.split(module_path)
#             if module_name not in sys.modules:
#                 sys.path.insert(0, module_parent)
#                 importlib.import_module(module_name)
#             else:
#                 raise ImportError(
#                     "Failed to import --user-dir={} because the corresponding module name "
#                     "({}) is not globally unique. Please rename the directory to "
#                     "something unique and try again.".format(module_path, module_name)
#                 )


# def get_activation_fn(activation: str) -> Callable:
#     """Returns the activation function corresponding to `activation`"""

#     if activation == "relu":
#         return F.relu
#     elif activation == "gelu":
#         return F.gelu
#     elif activation == "tanh":
#         return torch.tanh
#     elif activation == "linear":
#         return lambda x: x
#     else:
#         raise RuntimeError("--activation-fn {} not supported".format(activation))


# def get_available_activation_fns() -> List:
#     return [
#         "relu",
#         "gelu",
#         "tanh",
#         "linear",
#     ]


# def has_parameters(module):
#     try:
#         next(module.parameters())
#         return True
#     except StopIteration:
#         return False


# def get_rng_state():
#     state = {"torch_rng_state": torch.get_rng_state()}
#     if torch.cuda.is_available():
#         state["cuda_rng_state"] = torch.cuda.get_rng_state()
#     return state


# def set_rng_state(state):
#     torch.set_rng_state(state["torch_rng_state"])
#     if torch.cuda.is_available():
#         torch.cuda.set_rng_state(state["cuda_rng_state"])


# @contextlib.contextmanager
# def torch_seed(seed, *addl_seeds):
#     """Context manager which seeds the NumPy PRNG with the specified seed and
#     restores the state afterward"""
#     if seed is None:
#         yield
#         return

#     def check_seed(s):
#         assert type(s) == int or type(s) == np.int32 or type(s) == np.int64

#     check_seed(seed)
#     if len(addl_seeds) > 0:
#         for s in addl_seeds:
#             check_seed(s)
#         seed = int(hash((seed, *addl_seeds)) % 1e8)
#     state = get_rng_state()
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#     try:
#         yield
#     finally:
#         set_rng_state(state)


# class CudaEnvironment(object):
#     def __init__(self):
#         cur_device = torch.cuda.current_device()
#         prop = torch.cuda.get_device_properties("cuda:{}".format(cur_device))
#         self.name = prop.name
#         self.major = prop.major
#         self.minor = prop.minor
#         self.total_memory_in_GB = prop.total_memory / 1024 / 1024 / 1024

#     @staticmethod
#     def pretty_print_cuda_env_list(cuda_env_list):
#         """
#         Given a list of CudaEnviorments, pretty print them
#         """
#         num_workers = len(cuda_env_list)
#         center = "CUDA enviroments for all {} workers".format(num_workers)
#         banner_len = 40 - len(center) // 2
#         first_line = "*" * banner_len + center + "*" * banner_len
#         logger.info(first_line)
#         for r, env in enumerate(cuda_env_list):
#             logger.info(
#                 "rank {:3d}: ".format(r)
#                 + "capabilities = {:2d}.{:<2d} ; ".format(env.major, env.minor)
#                 + "total memory = {:.3f} GB ; ".format(env.total_memory_in_GB)
#                 + "name = {:40s}".format(env.name)
#             )
#         logger.info(first_line)


# def csv_str_list(x):
#     return x.split(",")


# def eval_str_list(x, type=float):
#     if x is None:
#         return None
#     if isinstance(x, str):
#         x = eval(x)
#     try:
#         return list(map(type, x))
#     except TypeError:
#         return [type(x)]


# def eval_str_dict(x, type=dict):
#     if x is None:
#         return None
#     if isinstance(x, str):
#         x = eval(x)
#     return x


# def eval_bool(x, default=False):
#     if x is None:
#         return default
#     try:
#         return bool(eval(x))
#     except TypeError:
#         return default


# def checkpoint_sequential(
#     functions,
#     input,
#     enabled=True,
# ):
#     def wrap_tuple(a):
#         return (a,) if type(a) is not tuple else a

#     def exec(func, a):
#         return wrap_tuple(func(*a))

#     def get_wrap_exec(func):
#         def wrap_exec(*a):
#             return exec(func, a)

#         return wrap_exec

#     input = wrap_tuple(input)

#     is_grad_enabled = torch.is_grad_enabled()

#     if enabled and is_grad_enabled:
#         for func in functions:
#             input = torch.utils.checkpoint.checkpoint(get_wrap_exec(func), *input)
#     else:
#         for func in functions:
#             input = exec(func, input)
#     return input


# def permute_final_dims(tensor: torch.Tensor, inds: List[int]):
#     zero_index = -1 * len(inds)
#     first_inds = list(range(len(tensor.shape[:zero_index])))
#     return tensor.permute(first_inds + [zero_index + i for i in inds])


# def flatten_final_dims(t: torch.Tensor, num_dims: int):
#     return t.reshape(t.shape[:-num_dims] + (-1,))


# def masked_mean(mask, value, dim, eps=1e-10):
#     mask = mask.expand(*value.shape)
#     return torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))


# def dict_multimap(fn, dicts):
#     first = dicts[0]
#     new_dict = {}
#     for k, v in first.items():
#         all_v = [d[k] for d in dicts]
#         if type(v) is dict:
#             new_dict[k] = dict_multimap(fn, all_v)
#         else:
#             new_dict[k] = fn(all_v)

#     return new_dict


# def one_hot(x, num_classes, dtype=torch.float32):
#     x_one_hot = torch.zeros(*x.shape, num_classes, dtype=dtype, device=x.device)
#     x_one_hot.scatter_(-1, x.long().unsqueeze(-1), 1)
#     return x_one_hot


# def batched_gather(data, inds, dim=0, num_batch_dims=0):
#     assert dim < 0 or dim - num_batch_dims >= 0
#     ranges = []
#     for i, s in enumerate(data.shape[:num_batch_dims]):
#         r = torch.arange(s)
#         r = r.view(*(*((1,) * i), -1, *((1,) * (len(inds.shape) - i - 1))))
#         ranges.append(r)

#     remaining_dims = [slice(None) for _ in range(len(data.shape) - num_batch_dims)]
#     remaining_dims[dim - num_batch_dims if dim >= 0 else dim] = inds
#     ranges.extend(remaining_dims)
#     return data[ranges]


# def dict_map(fn, dic, leaf_type):
#     new_dict = {}
#     for k, v in dic.items():
#         if type(v) is dict:
#             new_dict[k] = dict_map(fn, v, leaf_type)
#         else:
#             new_dict[k] = tree_map(fn, v, leaf_type)

#     return new_dict


# def tree_map(fn, tree, leaf_type):
#     if isinstance(tree, dict):
#         return dict_map(fn, tree, leaf_type)
#     elif isinstance(tree, list):
#         return [tree_map(fn, x, leaf_type) for x in tree]
#     elif isinstance(tree, tuple):
#         return tuple([tree_map(fn, x, leaf_type) for x in tree])
#     elif isinstance(tree, leaf_type):
#         try:
#             return fn(tree)
#         except:
#             raise ValueError(f"cannot apply {fn} on {tree}.")
#     else:
#         raise ValueError(f"{type(tree)} not supported")


# tensor_tree_map = partial(tree_map, leaf_type=torch.Tensor)


# def fp32_to_bf16_sr(t, o):
#     if HAS_FUSED_ROUNDING and t.device.type == "cuda":
#         unicore_fused_rounding.fp32_to_bf16_sr(t, o)
#     else:
#         r = (
#             torch.rand(size=t.size(), device=t.device, dtype=torch.float32) - 0.5
#         ) / 256
#         m, e = torch.frexp(t)
#         t = t + torch.ldexp(r, e)
#         o.data.copy_(t.bfloat16())


# def set_jit_fusion_options():
#     """Set PyTorch JIT layer fusion options."""
#     # flags required to enable jit fusion kernels
#     # legacy pytorch fuser
#     torch._C._jit_set_profiling_mode(False)
#     torch._C._jit_set_profiling_executor(False)
#     torch._C._jit_override_can_fuse_on_cpu(True)
#     torch._C._jit_override_can_fuse_on_gpu(True)


# @contextlib.contextmanager
# def validate_with_ema(trainer, ema=False):
#     if not ema:
#         yield
#         return
#     _wrapped_model = trainer._wrapped_model
#     trainer._wrapped_model = deepcopy(trainer.ema.model_ema)
#     if trainer.args.fp16:
#         trainer._wrapped_model.half()
#     elif trainer.args.bf16:
#         trainer._wrapped_model.bfloat16()

#     try:
#         yield
#     finally:
#         del trainer._wrapped_model
#         trainer._wrapped_model = _wrapped_model
