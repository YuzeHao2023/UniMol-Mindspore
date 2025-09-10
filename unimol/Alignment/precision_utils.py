# precision_utils.py
# 通用精度对齐工具函数，供MindSpore/Ascend、PyTorch/Colab、本地对比脚本共用
import numpy as np
import os
import sys


def set_seed(seed=42):
    """
    固定随机种子，确保MindSpore/PyTorch两端结果可复现
    Args:
        seed: 随机种子值（默认42，需在MindSpore和PyTorch端使用相同值）
    """
    # 1. 固定numpy随机种子（数据生成、数组操作依赖）
    np.random.seed(seed)
    
    # 2. 固定MindSpore随机种子（若在MindSpore环境中调用）
    try:
        import mindspore as ms
        ms.set_seed(seed)
        # 关闭MindSpore图核优化、固定精度模式（避免因优化导致的精度差异）
        ms.context.set_context(
            enable_graph_kernel=False,
            ascend_config={"precision_mode": "force_fp32"}
            # precision_mode="fp32"  # 统一用float32精度，避免fp16/fp32混用导致差异
        )
    except ImportError:
        # 若未导入MindSpore（如在PyTorch端调用），跳过这部分
        pass
    
    # 3. 固定PyTorch随机种子（若在PyTorch环境中调用，预留接口）
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 若用GPU，固定CUDA种子
        torch.backends.cudnn.deterministic = True  # 禁用CuDNN随机优化
        torch.backends.cudnn.benchmark = False
    except ImportError:
        # 若未导入PyTorch（如在MindSpore端调用），跳过这部分
        pass
    
    # 4. 固定RDKit随机种子（若用到分子坐标生成，预留接口）
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        
        # 先尝试新版本方法（SetRandomSeed）
        if hasattr(Chem, "SetRandomSeed"):
            Chem.SetRandomSeed(seed)
            AllChem.SetRandomSeed(seed)
            print(f"✅ RDKit 新版本：已固定种子为 {seed}")
        else:
            # 旧版本适配：用 SetPreferCoordGen 减少随机性（虽不能完全固定，但能降低差异）
            AllChem.SetPreferCoordGen(False)
            print(f"✅ RDKit 旧版本：已启用坐标生成兼容性模式（无 SetRandomSeed，建议升级 RDKit）")
    
    except ImportError:
        print("⚠️ 未导入 RDKit，跳过 RDKit 种子设置")
    
    # except ImportError:
        # pass
    
    print(f"✅ 已固定随机种子为 {seed}（支持MindSpore/PyTorch/RDKit）")


def save_output(output_data, module_name, sample_idx, save_dir="uni_mol_outputs"):
    """
    保存模块输出为numpy文件（.npz格式），统一MindSpore/PyTorch输出格式，便于后续对比
    Args:
        output_data: 待保存的输出数据（支持numpy数组、Python字典、MindSpore Tensor、PyTorch Tensor）
        module_name: 模块名称（如"data_loader_add2d"、"unimol_model_forward"，用于区分不同模块）
        sample_idx: 样本索引（如0、1、2，确保MindSpore和PyTorch的同一样本输出对应）
        save_dir: 输出文件保存目录（默认"uni_mol_outputs"，自动创建）
    Returns:
        save_path: 输出文件的完整路径（供调用者记录或后续对比使用）
    """
    # 1. 创建保存目录（若不存在则自动创建，避免报错）
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 自动识别框架（MindSpore/PyTorch），统一转为numpy数组
    framework = "unknown"
    # 处理MindSpore Tensor：转为numpy数组
    try:
        import mindspore as ms
        if isinstance(output_data, ms.Tensor):
            output_data = output_data.asnumpy()
            framework = "mindspore"
    except ImportError:
        pass
    # 处理PyTorch Tensor：转为numpy数组（并转移到CPU）
    try:
        import torch
        if isinstance(output_data, torch.Tensor):
            output_data = output_data.detach().cpu().numpy()
            framework = "pytorch"
    except ImportError:
        pass
    # 若未识别到框架（如直接传入numpy数组/字典），根据目录名推断（预留）
    if framework == "unknown":
        if "mindspore" in save_dir.lower():
            framework = "mindspore"
        elif "pytorch" in save_dir.lower():
            framework = "pytorch"
    
    # 3. 生成输出文件名（格式：框架_模块名_样本索引.npz，便于后续对应）
    file_name = f"{framework}_{module_name}_idx{sample_idx}.npz"
    save_path = os.path.join(save_dir, file_name)  # 拼接完整路径
    
    # 4. 保存数据（支持字典和单个数组两种格式）
    if isinstance(output_data, dict):
        # 若为字典：保存所有键值对（如{"atoms": ..., "coordinates": ...}）
        np.savez(save_path, **output_data)
    else:
        # 若为单个数组：用"output"作为键保存（统一格式）
        np.savez(save_path, output=output_data)
    
    # 5. 打印保存信息（便于调试，确认保存路径）
    print(f"💾 已保存 {framework} 模块输出：")
    print(f"   模块名：{module_name} | 样本索引：{sample_idx}")
    print(f"   保存路径：{save_path}")
    
    return save_path


# -------------------------- 以下为可选的辅助函数（本地对比时会用到，提前预留） --------------------------
def compare_output(pytorch_save_path, mindspore_save_path, module_name, sample_idx):
    """
    对比PyTorch和MindSpore的输出精度（预留函数，供本地对比脚本使用）
    Args:
        pytorch_save_path: PyTorch输出文件的路径（.npz格式）
        mindspore_save_path: MindSpore输出文件的路径（.npz格式）
        module_name: 模块名称（用于日志输出，区分不同模块）
        sample_idx: 样本索引（用于日志输出，定位同一样本）
    Returns:
        is_aligned: 是否对齐（True=误差≤1e-5，False=误差>1e-5）
        error_info: 误差详情（字典，包含最大绝对误差、最大相对误差等）
    """
    # 1. 加载两端输出文件（若文件不存在，直接报错并返回）
    if not os.path.exists(pytorch_save_path):
        raise FileNotFoundError(f"PyTorch输出文件不存在：{pytorch_save_path}")
    if not os.path.exists(mindspore_save_path):
        raise FileNotFoundError(f"MindSpore输出文件不存在：{mindspore_save_path}")
    
    # 2. 读取.npz文件（支持字典格式）
    pt_data = np.load(pytorch_save_path, allow_pickle=True)
    ms_data = np.load(mindspore_save_path, allow_pickle=True)
    
    # 3. 检查两端的键是否一致（若为字典格式，键必须完全相同，否则无法对比）
    pt_keys = set(pt_data.keys())
    ms_keys = set(ms_data.keys())
    if pt_keys != ms_keys:
        error_info = {
            "module": module_name,
            "sample_idx": sample_idx,
            "status": "error",
            "reason": "键不匹配",
            "pytorch_keys": list(pt_keys),
            "mindspore_keys": list(ms_keys)
        }
        print(f"❌ {module_name}（样本{sample_idx}）：PyTorch和MindSpore键不匹配！")
        print(f"   PyTorch键：{pt_keys}")
        print(f"   MindSpore键：{ms_keys}")
        return False, error_info
    
    # 4. 逐个键对比精度（对齐标准：最大绝对误差≤1e-5 且 最大相对误差≤1e-5）
    error_info = {
        "module": module_name,
        "sample_idx": sample_idx,
        "status": "aligned",
        "details": {}
    }
    is_aligned = True  # 默认对齐，若有一个键未对齐则改为False
    
    for key in pt_keys:
        # 读取并统一转为float32（避免数据类型差异导致的误差）
        pt_arr = pt_data[key].astype(np.float32)
        ms_arr = ms_data[key].astype(np.float32)
        
        # 检查形状是否一致（形状不同直接判定未对齐）
        if pt_arr.shape != ms_arr.shape:
            error_info["status"] = "not_aligned"
            error_info["details"][key] = {
                "status": "not_aligned",
                "reason": "形状不匹配",
                "pytorch_shape": pt_arr.shape,
                "mindspore_shape": ms_arr.shape
            }
            is_aligned = False
            print(f"❌ {module_name}（样本{sample_idx}）键[{key}]：形状不匹配！")
            print(f"   PyTorch形状：{pt_arr.shape} | MindSpore形状：{ms_arr.shape}")
            continue
        
        # 计算误差（绝对误差、相对误差）
        abs_error = np.abs(pt_arr - ms_arr)  # 逐元素绝对误差
        max_abs_error = np.max(abs_error)   # 最大绝对误差（关键指标）
        # 相对误差：避免除以0，分母取max(绝对值, 1e-10)
        rel_error = abs_error / np.maximum(np.abs(pt_arr), 1e-10)
        max_rel_error = np.max(rel_error)   # 最大相对误差（关键指标）
        
        # 判断当前键是否对齐（误差≤1e-5为对齐）
        key_aligned = (max_abs_error <= 1e-5) and (max_rel_error <= 1e-5)
        if not key_aligned:
            is_aligned = False
            error_info["status"] = "not_aligned"
        
        # 记录当前键的误差详情
        error_info["details"][key] = {
            "status": "aligned" if key_aligned else "not_aligned",
            "max_abs_error": float(max_abs_error),  # 转为Python float（便于后续保存）
            "max_rel_error": float(max_rel_error),
            "pytorch_mean": float(np.mean(pt_arr)),  # PyTorch输出均值（参考）
            "mindspore_mean": float(np.mean(ms_arr)) # MindSpore输出均值（参考）
        }
        
        # 打印当前键的对比结果
        log_prefix = "✅" if key_aligned else "❌"
        print(f"{log_prefix} {module_name}（样本{sample_idx}）键[{key}]：")
        print(f"   最大绝对误差：{max_abs_error:.8f}（阈值≤1e-5）")
        print(f"   最大相对误差：{max_rel_error:.8f}（阈值≤1e-5）")
        print(f"   PyTorch均值：{np.mean(pt_arr):.6f} | MindSpore均值：{np.mean(ms_arr):.6f}")
    
    return is_aligned, error_info