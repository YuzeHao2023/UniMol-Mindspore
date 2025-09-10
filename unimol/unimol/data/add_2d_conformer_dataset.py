# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="numpy.core.getlimits")

import numpy as np
from functools import lru_cache
from unicore.data import BaseWrapperDataset
from rdkit import Chem
from rdkit.Chem import AllChem


# -------------------------- 新增1：常见原子符号→原子序数映射表（覆盖99%分子场景） --------------------------
# 键：原子符号（如 'C'、'O'），值：对应的原子序数（数值）
# 若你的数据中有其他原子（如 'N'、'S'），可按格式添加到字典中
ATOM_SYMBOL_TO_NUMBER = {
    'H': 1,   # 氢
    'He': 2,  # 氦
    'Li': 3,  # 锂
    'Be': 4,  # 铍
    'B': 5,   # 硼
    'C': 6,   # 碳（你当前报错的符号）
    'N': 7,   # 氮
    'O': 8,   # 氧
    'F': 9,   # 氟
    'Ne': 10, # 氖
    'Na': 11, # 钠
    'Mg': 12, # 镁
    'Al': 13, # 铝
    'Si': 14, # 硅
    'P': 15,  # 磷
    'S': 16,  # 硫
    'Cl': 17, # 氯
    'K': 19,  # 钾
    'Ca': 20, # 钙
    'Fe': 26, # 铁（若有金属分子可添加）
    'Cu': 29  # 铜（按需添加）
}


# -------------------------- 新增2：原子符号转原子序数的辅助函数 --------------------------
def convert_atom_symbols_to_numbers(raw_atoms):
    """
    将原子符号列表（如 ['C','C','O']）转为原子序数列表（如 [6,6,8]）
    Args:
        raw_atoms: 原始atoms数据（可能是字符列表、字符串、数值列表）
    Returns:
        converted_atoms: 原子序数列表（数值类型）
    """
    converted_atoms = []
    for atom in raw_atoms:
        # 1. 若已是数值（如 6、8.0），直接保留
        if isinstance(atom, (int, float)):
            converted_atoms.append(atom)
        # 2. 若是字符串（如 'C'、'6'），先处理
        elif isinstance(atom, str):
            atom = atom.strip()  # 去除空格（避免 ' C ' 这类脏数据）
            # 2.1 若字符串是数字（如 '6'），转为数值
            if atom.isdigit():
                converted_atoms.append(float(atom))
            # 2.2 若字符串是原子符号（如 'C'），用映射表转换
            elif atom in ATOM_SYMBOL_TO_NUMBER:
                converted_atoms.append(ATOM_SYMBOL_TO_NUMBER[atom])
            # 2.3 遇到不认识的符号，报错并提示（方便你补充映射表）
            else:
                raise ValueError(
                    f"未识别的原子符号：'{atom}'！\n"
                    f"请在 ATOM_SYMBOL_TO_NUMBER 字典中添加该符号对应的原子序数（如 'X': 123）。\n"
                    f"当前支持的原子符号：{list(ATOM_SYMBOL_TO_NUMBER.keys())}"
                )
        # 3. 遇到其他类型（如布尔值），报错
        else:
            raise TypeError(
                f"不支持的原子数据类型：{type(atom)}（值：{atom}）！\n"
                f"请确保原子数据是 数值 或 原子符号字符串（如 6、'C'）。"
            )
    return converted_atoms


class Add2DConformerDataset(BaseWrapperDataset):
    def __init__(self, dataset, smi, atoms, coordinates):
        self.dataset = dataset
        self.smi = smi
        self.atoms = atoms
        self.coordinates = coordinates
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        # -------------------------- 核心修改：先转原子符号为序数，再转float32 --------------------------
        # 1. 获取原始atoms数据（如 ['C','C','O']）
        raw_atoms = self.dataset[index][self.atoms]
        # 2. 调用新增函数，将原子符号转为原子序数（如 ['C','C','O'] → [6,6,8]）
        converted_atoms = convert_atom_symbols_to_numbers(raw_atoms)
        # 3. 转为float32数组（模型需要的数值类型）
        atoms = np.array(converted_atoms, dtype=np.float32)
        # --------------------------------------------------------------------------------------------------
        
        assert len(atoms) > 0, f"第{index}个样本的atoms为空！"
        smi = self.dataset[index][self.smi]
        
        # 生成2D坐标（原逻辑不变）
        coordinates_2d = smi2_2Dcoords(smi)
        
        # 处理coordinates（确保是数值类型，避免后续问题）
        raw_coords = self.dataset[index][self.coordinates]
        # 若coordinates是列表，先转为float32数组再转回列表（保持格式一致）
        if isinstance(raw_coords, list):
            coordinates = np.array(raw_coords, dtype=np.float32).tolist()
        else:
            coordinates = raw_coords.astype(np.float32).tolist()
        coordinates.append(coordinates_2d)
        
        return {"smi": smi, "atoms": atoms, "coordinates": coordinates}

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)


def smi2_2Dcoords(smi):
    # 增强异常处理：避免无效SMILES导致崩溃
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"无效的SMILES字符串：'{smi}'！请检查数据是否正确。")
    
    mol = AllChem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
    
    # 验证原子数与坐标数一致（用显式异常替代原断言，报错更清晰）
    atom_count = len(mol.GetAtoms())
    coord_count = len(coordinates)
    if atom_count != coord_count:
        raise ValueError(
            f"2D坐标与原子数不匹配！SMILES: '{smi}'\n"
            f"原子数：{atom_count}，坐标数：{coord_count}"
        )
    return coordinates



# import warnings
# warnings.filterwarnings("ignore", category=UserWarning, module="numpy.core.getlimits")

# import numpy as np
# from functools import lru_cache
# from unicore.data import BaseWrapperDataset
# from rdkit import Chem
# from rdkit.Chem import AllChem


# class Add2DConformerDataset(BaseWrapperDataset):
#     def __init__(self, dataset, smi, atoms, coordinates):
#         self.dataset = dataset
#         self.smi = smi
#         self.atoms = atoms
#         self.coordinates = coordinates
#         self.set_epoch(None)

#     def set_epoch(self, epoch, **unused):
#         super().set_epoch(epoch)
#         self.epoch = epoch

#     @lru_cache(maxsize=16)
#     def __cached_item__(self, index: int, epoch: int):
#         # -------------------------- 核心修改：添加 dtype=np.float32，强制转为数值类型 --------------------------
#         atoms = np.array(self.dataset[index][self.atoms], dtype=np.float32)
#         # --------------------------------------------------------------------------------------------------
#         assert len(atoms) > 0
#         smi = self.dataset[index][self.smi]
#         coordinates_2d = smi2_2Dcoords(smi)
#         coordinates = self.dataset[index][self.coordinates]
#         # 额外优化：coordinates 也建议转成数值数组（避免类似问题）
#         coordinates = np.array(coordinates, dtype=np.float32).tolist()  # 转数组后再转回列表（保持原格式）
#         coordinates.append(coordinates_2d)
#         return {"smi": smi, "atoms": atoms, "coordinates": coordinates}

#     def __getitem__(self, index: int):
#         return self.__cached_item__(index, self.epoch)


# def smi2_2Dcoords(smi):
#     mol = Chem.MolFromSmiles(smi)
#     if mol is None:  # 额外加个异常处理，避免无效SMILES导致崩溃
#         raise ValueError(f"Invalid SMILES: {smi}")
#     mol = AllChem.AddHs(mol)
#     AllChem.Compute2DCoords(mol)
#     coordinates = mol.GetConformer().GetPositions().astype(np.float32)
#     if len(mol.GetAtoms()) != len(coordinates):  # 原代码的断言改为显式异常，报错更清晰
#         raise ValueError(f"2D coordinates shape not align with SMILES {smi}: atoms={len(mol.GetAtoms())}, coords={len(coordinates)}")
#     return coordinates




# import warnings
# warnings.filterwarnings("ignore", category=UserWarning, module="numpy.core.getlimits")

# import numpy as np
# from functools import lru_cache
# from unicore.data import BaseWrapperDataset
# from rdkit import Chem
# from rdkit.Chem import AllChem


# class Add2DConformerDataset(BaseWrapperDataset):
#     def __init__(self, dataset, smi, atoms, coordinates):
#         self.dataset = dataset
#         self.smi = smi
#         self.atoms = atoms
#         self.coordinates = coordinates
#         self.set_epoch(None)

#     def set_epoch(self, epoch, **unused):
#         super().set_epoch(epoch)
#         self.epoch = epoch

#     @lru_cache(maxsize=16)
#     def __cached_item__(self, index: int, epoch: int):
#         atoms = np.array(self.dataset[index][self.atoms])
#         assert len(atoms) > 0
#         smi = self.dataset[index][self.smi]
#         coordinates_2d = smi2_2Dcoords(smi)
#         coordinates = self.dataset[index][self.coordinates]
#         coordinates.append(coordinates_2d)
#         return {"smi": smi, "atoms": atoms, "coordinates": coordinates}

#     def __getitem__(self, index: int):
#         return self.__cached_item__(index, self.epoch)


# def smi2_2Dcoords(smi):
#     mol = Chem.MolFromSmiles(smi)
#     mol = AllChem.AddHs(mol)
#     AllChem.Compute2DCoords(mol)
#     coordinates = mol.GetConformer().GetPositions().astype(np.float32)
#     len(mol.GetAtoms()) == len(
#         coordinates
#     ), "2D coordinates shape is not align with {}".format(smi)
#     return coordinates
