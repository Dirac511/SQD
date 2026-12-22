"""La3Ni2O7 双层模型（Hamitonian.py，15 轨道 / 30 qubit）精确对角化。

用法:
  py exact_solve.py   读取当前目录的 exact_input.json，输出全部结果：
  全 Sz 扇区能谱 + 自旋态表 + 分层构型表，写入
  results/exact_<N_h>h_<pressure>GPa.txt（full_dft 写入 results_DFT/）。
  不接受命令行选项。
"""
import json
import math
import os
import sys
import unicodedata
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

from model import HAM_FILE, apply_operator_string, load_model

N_HOLES = 5                      # 默认空穴数（与参考程序 5-hole 一致）
RESULTS_DIR = "results"
DFT_RESULTS_DIR = "results_DFT"
DEFAULT_CONFIG = "exact_input.json"
CONFIG_KEYS = ("hamiltonian", "pressure", "one_body", "dft_dir",
               "parameter_file", "holes")


def out_file(n_holes, pressure=None, results_dir=None):
    """报表输出路径：{results_dir}/exact_{N_h}h_{pressure}GPa.txt。"""
    directory = RESULTS_DIR if results_dir is None else results_dir
    tag = "" if pressure is None else f"_{float(pressure):g}GPa"
    return os.path.join(directory, f"exact_{n_holes}h{tag}.txt")


N_PRINT = 4
N_LOW_STATES = 12
DEG_TOL = 1e-8
DENSE_MAX_DIM = 2000      # ≤ 此维度用稠密 eigh，更大一律走 ARPACK（稠密是 O(dim³)）

ORBIT_FAMILIES = [
    ("dx2/下", [0]), ("dz2/下", [1]), ("dx2/上", [2]), ("dz2/上", [3]),
    ("px/下", [4, 5]), ("py/下", [6, 7]),
    ("px/上", [8, 9]), ("py/上", [10, 11]),
    ("pz内", [12]), ("pz外下", [13]), ("pz外上", [14]),
]


def comb_masks(modes, k):
    """枚举 modes 中取 k 个的全部组合，每组合返回一个位串（用于生成 Sz 扇区基矢）。"""
    for picked in combinations(modes, k):
        bits = 0
        for mode in picked:
            bits |= 1 << mode
        yield bits


def build_sector(model, n_up, n_dn):
    """在固定 (N↑, N↓) 扇区里构造稀疏哈密顿量。

    基矢枚举：上自旋取 n_up 个、下自旋取 n_dn 个，用位串 OR 合并，
    维度为 C(n_orb, n_up) × C(n_orb, n_dn)。

    哈密顿量每一项 ``(算符串, 系数)`` 都对全部基矢一次性作用：
    得到目标位串、费米符号和非法分量标识；跨扇区的分量被丢弃，
    因此 H 严格按 (N↑, N↓) 块对角。

    返回 ``(H_csr, masks, index_of)``：
    * ``masks``：基矢位串数组；
    * ``index_of``：位串 -> 行号，供 ⟨S²⟩ 等查询使用。
    """
    if not (0 <= n_up <= model.n_orb and 0 <= n_dn <= model.n_orb):
        raise ValueError(
            f"非法扇区 (N↑,N↓)=({n_up},{n_dn})：每个自旋空穴数必须在 "
            f"[0,{model.n_orb}] 内")

    # 枚举扇区基矢。
    basis_masks = np.array(
        [up_mask | down_mask
         for up_mask in comb_masks(model.up_modes, n_up)
         for down_mask in comb_masks(model.dn_modes, n_dn)],
        dtype=np.int64)
    index_of_mask = {int(mask): row
                     for row, mask in enumerate(basis_masks)}
    dim = len(basis_masks)

    # 排序后用 searchsorted 批量查目标位串的行号，避免 Python 逐元素循环。
    sorted_order = np.argsort(basis_masks, kind="stable")
    sorted_masks = basis_masks[sorted_order]

    nonzero_rows, nonzero_cols, nonzero_values = [], [], []
    for operators, coefficient in model.terms:
        target_masks, signs, illegal = apply_operator_string(
            basis_masks, operators)
        valid_columns = np.nonzero(~illegal)[0]
        if valid_columns.size == 0:
            continue

        valid_targets = target_masks[valid_columns]
        positions = np.searchsorted(sorted_masks, valid_targets)
        np.clip(positions, 0, dim - 1, out=positions)
        hit = sorted_masks[positions] == valid_targets
        if not hit.any():
            continue

        rows = sorted_order[positions[hit]]
        cols = valid_columns[hit]
        values = signs[valid_columns[hit]] * coefficient
        nonzero_rows.append(rows)
        nonzero_cols.append(cols)
        nonzero_values.append(values)

    if nonzero_values:
        H = coo_matrix(
            (np.concatenate(nonzero_values),
             (np.concatenate(nonzero_rows), np.concatenate(nonzero_cols))),
            shape=(dim, dim)).tocsr()
    else:
        H = coo_matrix((dim, dim)).tocsr()
    return H, basis_masks, index_of_mask


def iter_sectors(model, n_holes=N_HOLES):
    """枚举 n_holes 个空穴的全部扇区 (N↑, N↓)，只取 N↑ ≥ N↓（Sz ≥ 0）。

    Sz < 0 的扇区由 SU(2) 对称给出相同能量，不必重复求解。5 空穴给出
    (5,0)、(4,1)、(3,2) 三个扇区。
    """
    if not 0 <= n_holes <= 2 * model.n_orb:
        raise ValueError(
            f"空穴数 {n_holes} 超出范围 [0,{2 * model.n_orb}]")
    max_up = min(model.n_orb, n_holes)
    min_up = max(0, n_holes - model.n_orb)
    for n_up in range(max_up, min_up - 1, -1):
        n_dn = n_holes - n_up
        if n_up >= n_dn:
            yield n_up, n_dn


@dataclass
class Sector:
    """一个自旋扇区的全部结果；⟨S²⟩ 与构型权重复用这里的缓存。"""

    n_up: int                      # 上自旋空穴数
    n_dn: int                      # 下自旋空穴数
    H: object                      # 该扇区的 CSR 稀疏矩阵
    masks: np.ndarray              # 基矢位串
    index_of: dict                 # 位串 -> 行号
    evals: np.ndarray              # 最低的若干本征值
    weight: np.ndarray = None      # 简并子空间平均后的 |v|²（每个基矢一份）
    degeneracy: int = 1            # 基态简并度
    vectors: np.ndarray = None     # 简并子空间的本征矢（dim × g）

    @property
    def dim(self):
        """扇区维数（基矢个数）。"""
        return self.H.shape[0]

    @property
    def sz(self):
        """总自旋 z 分量 Sz = (N↑ − N↓)/2。"""
        return (self.n_up - self.n_dn) / 2


def krylov_size(dim, k):
    """ARPACK 的 Krylov 子空间维数：max(2k+8, 60)，且不超过 dim−1。"""
    return min(dim - 1, max(2 * k + 8, 60))


def solve_subspace(H, k=N_LOW_STATES):
    """求最低 k 个本征态。

    返回 ``(本征值, 简并子空间平均权重, 简并度, 简并子空间本征矢)``。
    ``简并子空间平均权重`` 是每个基矢在 g 个简并基态中的平均 |v|^2，
    对易对称性导致的简并取平均，避免只取其中一个任意组合。
    """
    dim = H.shape[0]
    if dim <= DENSE_MAX_DIM:
        # 小矩阵直接稠密对角化。
        eigenvalues, eigenvectors = np.linalg.eigh(H.toarray())
    else:
        # 大矩阵用 ARPACK 只求最低若干态。
        requested = max(1, min(k, dim - 2))
        eigenvalues, eigenvectors = eigsh(
            H, k=requested, which="SA", ncv=krylov_size(dim, requested))
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

    # 与最低本征值相差小于 DEG_TOL 的态视为同一个简并子空间。
    degeneracy = int(np.sum(np.abs(eigenvalues - eigenvalues[0]) < DEG_TOL))
    degenerate_vectors = eigenvectors[:, :degeneracy]
    average_weight = np.mean(np.abs(degenerate_vectors) ** 2, axis=1)
    return eigenvalues, average_weight, degeneracy, degenerate_vectors


def solve_weights(H, k=N_LOW_STATES):
    """最低若干本征态；返回 (本征值, 简并子空间上的平均权重, 简并度)。"""
    eigenvalues, weight, degeneracy, _ = solve_subspace(H, k)
    return eigenvalues, weight, degeneracy


def solve_spectra(model, out, n_holes=N_HOLES):
    """每个 Sz 扇区只解一次，并缓存简并子空间本征矢供后续统计。"""
    spectra = []
    for n_up, n_dn in iter_sectors(model, n_holes):
        H, masks, index_of = build_sector(model, n_up, n_dn)
        evals, weight, degeneracy, subspace = solve_subspace(H)
        sector = Sector(n_up, n_dn, H, masks, index_of, evals,
                        weight, degeneracy, subspace)
        spectra.append(sector)
        out(f"  (N↑,N↓)=({n_up},{n_dn})  Sz={sector.sz:+.1f}  dim={sector.dim:>7,}  "
            f"E = {', '.join(f'{e:10.6f}' for e in sector.evals[:N_PRINT])}")
    return spectra


def total_spin_square(model, sector):
    """简并子空间平均的 ⟨S²⟩。

    空穴语言下 S⁺ = Σ_i h†_{i↑} h_{i↓}，且
        S² = Sz(Sz + 1) + S⁻ S⁺，
    所以 ⟨S²⟩ = Sz(Sz + 1) + ‖S⁺|v⟩‖² / g。
    """
    spin_z = sector.sz
    spin_z_term = spin_z * (spin_z + 1)
    if sector.vectors is None:
        return spin_z_term

    # S⁺ 把 N↓ 的一个空穴翻成 N↑，目标扇区是 (N↑+1, N↓-1)。
    target_n_up = sector.n_up + 1
    target_n_dn = sector.n_dn - 1
    if target_n_up > model.n_orb or target_n_dn < 0:
        return spin_z_term

    # 只需目标扇区基矢到行号的映射，不必构造其哈密顿量。
    _, _, target_index = build_sector(model, target_n_up, target_n_dn)
    degeneracy = sector.vectors.shape[1]
    raised_state = np.zeros((len(target_index), degeneracy))

    for orbital in range(model.n_orb):
        # 第 i 个轨道上的自旋下降空穴翻转为自旋上升：h†_{i↑} h_{i↓}。
        operators = [("+", 2 * orbital), ("-", 2 * orbital + 1)]
        new_masks, signs, illegal = apply_operator_string(
            sector.masks, operators)
        for column in np.nonzero(~illegal)[0]:
            target_row = target_index.get(int(new_masks[column]))
            if target_row is not None:
                raised_state[target_row] += signs[column] * sector.vectors[column]

    return spin_z_term + float(np.sum(raised_state ** 2)) / degeneracy


def mode_groups(families=ORBIT_FAMILIES):
    """把 11 个轨道族按自旋拆成 22 个统计组：(组名, mode 列表)。

    每个 Ni 的 dx2/dz2、面内 O 的 px/py、内顶角与两个外层 pz 各成一组，再分 ↑/↓。
    """
    groups = []
    for name, orbitals in families:
        for spin, spin_tag in ((0, "↑"), (1, "↓")):
            groups.append((f"{name}{spin_tag}", [2 * o + spin for o in orbitals]))
    return groups


def block_modes(groups):
    """把 22 个组归并成 7 个物理块。

    返回 {块名: [组下标]}。
    """
    blocks = {
        "Ni下": ["dx2/下", "dz2/下"],
        "Ni上": ["dx2/上", "dz2/上"],
        "O面内下": ["px/下", "py/下"],
        "O面内上": ["px/上", "py/上"],
        "O内顶": ["pz内"],
        "O外下": ["pz外下"],
        "O外上": ["pz外上"],
    }
    position = {name: i for i, (name, _) in enumerate(groups)}
    return {block: [position[f"{family}{spin}"] for family in families
                    for spin in ("↑", "↓")]
            for block, families in blocks.items()}


def count_in(key, indexes):
    """把 key 里指定几个位置的值加起来，如 blocks["Ni上"] 上的 e_g 空穴数 h。"""
    return sum(key[i] for i in indexes)


def type_weights(model, masks, basis_weight, groups):
    """按 22 个“轨道族 + 自旋”统计组归类，累加每个类的权重与组态数。

    参数
    ----
    model : 模型
    masks : 基矢位串数组
    basis_weight : 每个基矢的 |v|²（简并子空间已平均）
    groups : ``mode_groups()`` 返回的 [(组名, mode 列表)]

    返回
    ----
    ordered : 按权重从大到小排序的 [(组占据数元组, 权重)]
    counts : {组占据数元组: 该类的基矢个数}
    """
    # 每个基矢在每个组里占据了多少个 mode。
    bits = ((masks[:, None] >> np.arange(model.n_modes)) & 1).astype(bool)
    group_occupations = np.stack(
        [bits[:, modes].sum(axis=1) for _, modes in groups], axis=1)

    weight_by_group = {}
    count_by_group = {}
    for occupation, weight in zip(group_occupations.tolist(),
                                  basis_weight.tolist()):
        group_key = tuple(occupation)
        weight_by_group[group_key] = weight_by_group.get(group_key, 0.0) + weight
        count_by_group[group_key] = count_by_group.get(group_key, 0) + 1

    ordered = sorted(weight_by_group.items(), key=lambda pair: -pair[1])
    return ordered, count_by_group


def mirror_label(label):
    """上下层互换后的等价分层标签。"""
    h_up, h_dn, l_up, l_dn, o_in, o_out_up, o_out_dn = label
    return (h_dn, h_up, l_dn, l_up, o_in, o_out_dn, o_out_up)


def layered_weights(ordered, basis_count, blocks=None):
    """按 7 元分层标签合并权重与组态数。

    标签含义：``(h_up, h_dn, l_up, l_dn, O内顶, O外上, O外下)``，
    其中 h 是 Ni e_g 空穴数，L 是面内 O 空穴数。

    上下层互换的两个标签描述的是同一个构型类（只是上下层对调），
    因此把它们的权重与组态数相加。代表标签优先取权重较大的一侧；
    两侧权重相同时取字典序较大的标签，保证结果稳定可复现。

    返回 ``(合并后权重 {代表标签: 权重}, 合并后组态数 {代表标签: 个数})``。
    """
    if blocks is None:
        blocks = block_modes(mode_groups())

    # 第一步：把 22 组占据数换算成 7 元分层标签。
    single_weights = {}
    single_counts = {}
    for group_key, weight in ordered:
        label = (
            count_in(group_key, blocks["Ni上"]),
            count_in(group_key, blocks["Ni下"]),
            count_in(group_key, blocks["O面内上"]),
            count_in(group_key, blocks["O面内下"]),
            count_in(group_key, blocks["O内顶"]),
            count_in(group_key, blocks["O外上"]),
            count_in(group_key, blocks["O外下"]),
        )
        single_weights[label] = single_weights.get(label, 0.0) + weight
        single_counts[label] = (single_counts.get(label, 0)
                                + basis_count[group_key])

    # 第二步：按“标签 / 上下层互换标签”分组，同一组属于一个构型类。
    layer_exchange_groups = {}
    for label, weight in single_weights.items():
        pair_key = min(label, mirror_label(label))
        layer_exchange_groups.setdefault(pair_key, []).append(
            {"label": label, "weight": weight,
             "count": single_counts[label]})

    # 第三步：合并每组的权重和组态数，并选出代表标签。
    merged_weights = {}
    merged_counts = {}
    for members in layer_exchange_groups.values():
        largest_weight = max(member["weight"] for member in members)
        # 权重在数值误差内相同的成员都算“并列最大”。
        tied = [member for member in members
                if largest_weight - member["weight"]
                <= 1e-9 * max(largest_weight, 1.0)]
        representative = max(member["label"] for member in tied)
        merged_weights[representative] = sum(
            member["weight"] for member in members)
        merged_counts[representative] = sum(
            member["count"] for member in members)
    return merged_weights, merged_counts


class Report:
    """报表输出器：打印并缓存每行文本，save() 再落盘。

    report_* 函数只调用 out("...")，故也能传假对象截获文本。
    """

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        """输出一行：立即打印并缓存。"""
        print(text)
        self.lines.append(text)

    def save(self, path):
        """把缓存写入文件（自动建目录）。"""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
        print(f"\n已保存: {path}")


def pressure_label(pressure):
    """当前模型压力文本。"""
    return "-" if pressure is None else f"{float(pressure):g} GPa"


def report_header(out, model, n_holes=N_HOLES, config_path=None):
    """报表抬头：压力、单体方式与来源、轨道数、qubit 数、空穴数与扇区总维数。"""
    out("=" * 78)
    out(f"La3Ni2O7 双层模型精确对角化   压力 = {pressure_label(model.pressure)}"
        f"   无相互作用 = {getattr(model, 'one_body', '-')}")
    source = (f"DFT 目录 = {getattr(model, 'dft_dir', '-')}"
              if getattr(model, "one_body", "") == "full_dft"
              else f"参数文件 = {getattr(model, 'parameter_file', '-')}")
    out(f"配置文件 = {config_path}   {source}" if config_path else source)
    out(f"{model.n_orb} 轨道 / {model.n_modes} 自旋轨道(qubit)")
    out(f"空穴数 N_h = {n_holes}     扇区维度 "
        f"C({model.n_modes},{n_holes}) = {math.comb(model.n_modes, n_holes):,}")
    out("=" * 78)


def report_ground(out, sector, E0, degeneracy):
    """全局基态一行：所在扇区、Sz、能量、维数与简并度。"""
    out(f"\n全局基态: (N↑,N↓)={(sector.n_up, sector.n_dn)}  Sz={sector.sz:+.1f}   "
        f"E0 = {E0:.9f}   dim = {sector.dim:,}   简并度 g = {degeneracy}")


def spin_from_square(s2):
    """由 ⟨S²⟩ 反解 S = (−1 + √(1+4s2))/2，如 s2 = 0.75 → S = 0.5。"""
    return (-1.0 + math.sqrt(1.0 + 4.0 * s2)) / 2.0


def report_spin_states(out, spectra, model, n_holes=N_HOLES):
    """自旋态表：每个 Sz 扇区的最低能量、⟨S²⟩、相对基态的激发能。

    ⟨S²⟩ 必须是 S(S+1)，这是检查 Kanamori 符号最快的判据。
    """
    ground = min(spectra, key=lambda sector: sector.evals[0])
    E0 = ground.evals[0]

    out("\n自旋态：各 Sz 扇区的最低能量（S 由 ⟨S²⟩ 判定）")
    out(f"  {'S':>6}{'⟨S²⟩':>9}{'Sz':>7}{'E':>15}{'ΔE (eV)':>11}")
    for sector in sorted(spectra, key=lambda s: s.sz):
        s2 = total_spin_square(model, sector)
        spin = spin_from_square(s2)
        gap = sector.evals[0] - E0
        out(f"  {spin:>6.2f}{s2:>9.4f}{sector.sz:>7.1f}"
            f"{sector.evals[0]:>15.6f}{gap:>11.4f}")


def pad(text, width, align="<"):
    """按终端显示宽度对齐（中文字符占 2 列）。"""
    display = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    blank = " " * max(0, width - display)
    return blank + text if align == ">" else text + blank


def config_label(h_up, h_dn, l_up, l_dn, o_in=0, o_out_up=0, o_out_dn=0):
    """把分层标签渲染成 source_code 风格的构型名。

    ``(h_up, h_dn, l_up, l_dn, o_in, o_out_up, o_out_dn)`` 依次是：上层 Ni
    e_g 空穴数、下层 Ni e_g 空穴数、上/下层面内 O 空穴数、内顶角 O 空穴数、
    上层外顶角 O 空穴数、下层外顶角 O 空穴数。

    例如 ``(2,2,0,1,0,0,0)`` -> ``O0-d8-O0-d8L-O0``。
    """

    def layer(h, ligand):
        """单层的 d^{10-h}L^ligand 写法。"""
        tag = f"d{10 - h}"
        if ligand:
            tag += "L" if ligand == 1 else f"L^{ligand}"
        return tag

    return (f"O{o_out_up}-{layer(h_up, l_up)}"
            f"-O{o_in}-{layer(h_dn, l_dn)}-O{o_out_dn}")


def report_configurations(out, ordered, basis_count, blocks, n_holes=N_HOLES):
    """构型占比表：按 7 元分层标签合并权重，列出权重最高的 10 个构型。"""
    merged, counts = layered_weights(ordered, basis_count, blocks)

    out("\n构型占比（分层标签，上下层互换归为一类）")
    out("  标签 = O{外上}-上层 d^{10-h}L - O{内顶}-下层 d^{10-h}L - O{外下}；"
        "h 为该层 e_g 空穴数，L = 面内 O 空穴")
    out("  分层标签 (h↑,h↓,L↑,L↓,O内顶,O外上,O外下)")

    out(f"\n  前 10 个构型（N_h = {n_holes}）")
    out("  " + pad("构型", 30) + pad("权重", 9, ">")
        + pad("组态数", 10, ">") + "   标签")
    for label, weight in sorted(merged.items(), key=lambda item: -item[1])[:10]:
        out("  " + pad(config_label(*label), 30)
            + f"{weight:>9.3f}{counts[label]:>10,}   "
            + f"({','.join(str(v) for v in label)})")


def _load_config(path):
    """读取精确对角化 JSON 配置。"""
    try:
        with open(path, encoding="utf-8") as config_file:
            config = json.load(config_file)
    except FileNotFoundError:
        raise ValueError(f"找不到配置文件: {path}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: JSON 解析错误 ({exc})")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: 顶层必须是 JSON 对象")
    unknown = sorted(set(config) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"{path}: 未知参数 {unknown}")
    return config


def load_options(path=DEFAULT_CONFIG):
    """读取 exact_input.json，返回建模和输出所需的全部参数。"""
    config = _load_config(path)

    def numeric(key, cast):
        value = config.get(key)
        if value is None:
            return None
        try:
            return cast(value)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: 参数 {key} 数值无效 ({value!r})")

    hamiltonian = config.get("hamiltonian") or HAM_FILE
    pressure = numeric("pressure", float)
    if pressure is None:
        pressure = 0.0
    one_body = config.get("one_body") or "reduced_dft"
    if one_body not in ("reduced_dft", "full_dft"):
        raise ValueError(f"{path}: one_body 必须是 reduced_dft 或 full_dft")
    dft_dir = config.get("dft_dir") or "DFT_data"
    parameter_file = config.get("parameter_file") or "parameters.txt"
    n_holes = numeric("holes", int)
    if n_holes is None:
        n_holes = N_HOLES

    overrides = {
        "pressure": pressure,
        "one_body": one_body,
        "dft_dir": dft_dir,
        "parameter_file": parameter_file,
    }
    return {
        "config_path": path,
        "hamiltonian": hamiltonian,
        "holes": n_holes,
        "overrides": overrides,
    }


def main(argv=None):
    """入口：读取 exact_input.json，建模型，输出全部结果并保存。"""
    args = list(sys.argv[1:] if argv is None else argv)
    out = Report()

    if args:
        out("参数错误: exact_solve.py 不接受命令行参数，"
            "请修改 exact_input.json")
        out(__doc__)
        return
    try:
        options = load_options()
    except (ValueError, TypeError) as exc:
        out(f"参数错误: {exc}\n")
        out(__doc__)
        return

    try:
        model = load_model(options["hamiltonian"], **options["overrides"])
    except (ValueError, OSError) as exc:
        out(f"参数错误: {exc}")
        return

    n_holes = options["holes"]
    if not (0 <= n_holes <= 2 * model.n_orb):
        out(f"参数错误: holes 必须在 [0,{2 * model.n_orb}] 内")
        return

    report_header(out, model, n_holes, config_path=options["config_path"])

    spectra = solve_spectra(model, out, n_holes)

    ground = min(spectra, key=lambda sector: sector.evals[0])
    E0 = float(ground.evals[0])

    report_ground(out, ground, E0, ground.degeneracy)
    report_spin_states(out, spectra, model, n_holes)

    groups = mode_groups()
    ordered, basis_count = type_weights(model, ground.masks, ground.weight, groups)
    report_configurations(out, ordered, basis_count, block_modes(groups), n_holes)

    results_dir = (DFT_RESULTS_DIR if getattr(model, "one_body", None) == "full_dft"
                   else RESULTS_DIR)
    out.save(out_file(n_holes, model.pressure, results_dir))


if __name__ == "__main__":
    main()
