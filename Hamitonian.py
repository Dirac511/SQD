"""
La3Ni2O7 双层 15 轨道 p-d 模型（空穴语言，5 个空穴）。

哈密顿量分为两部分：
  * 相互作用项 build_interaction_terms：
      Ni d-d Racah（e_g 子空间 Kanamori）+ O 单带 Hubbard；
  * 无相互作用项 build_noninteracting_terms：
      one_body="reduced_dft"：按 pressure 读取 parameter_file 的紧束缚参数；
      one_body="full_dft"：读取 dft_dir 中 Ni2O11_<pressure>GPa_ED.dat 的
      43x43 单体矩阵并取选中 15 个轨道。
可调的模型设置（pressure / one_body / dft_dir / parameter_file）全部由
输入文件提供，本模块只保留物理内置参数。

轨道索引:
  0/1  Ni0(下层) dx2/dz2，2/3 Ni1(上层) dx2/dz2；
  4-7 下层面内 O，8-11 上层面内 O；
  12 内顶角 O，13/14 下/上外层顶角 O。
自旋 s=0 上、s=1 下；mode = 2*orb + s。
"""
import os
from pathlib import Path

import numpy as np

# 内置物理参数 (eV)
A, B, C = 6.0, 0.15, 0.58
U_PP = U_OO = 4.0
EPS_DX2 = 0.0
DELTA = 0.5                     # charge-transfer energy
ND = 3                          # Delta = E(d^{11-ND} L) - E(d^{10-ND})

NI = [0, 1, 2, 3]
O_DN = [4, 5, 6, 7]
O_UP = [8, 9, 10, 11]
O_AP, O_OUT_DN, O_OUT_UP = 12, 13, 14
O_ALL = O_DN + O_UP + [O_AP, O_OUT_DN, O_OUT_UP]
N_ORB = 15
N_MODES = 2 * N_ORB
NICKEL_PAIRS = ((0, 1), (2, 3))

DPHASE = (1.0, -1.0, -1.0, 1.0)      # dx2-y2 对 [Ox-, Ox+, Oy-, Oy+]
DZPHASE = (-1.0, 1.0, -1.0, 1.0)     # dz2

# 模型轨道 0..14 -> source_code 的 43x43 DFT 矩阵下标
DFT_INDEX = (6, 5, 1, 0,
             34, 31, 41, 38,
             22, 19, 29, 26,
             12, 18, 15)
D_REF_INDEX = 1
P_REF_INDEX = 19


def load_parameters(pressure, path):
    """从 parameters.txt 按压力 (GPa) 读取能量参数。"""
    blocks = {}
    current = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                current = float(line[1:-1])
                blocks[current] = {}
            elif current is not None:
                name, value = line.split("=", 1)
                blocks[current][name.strip()] = float(value)
    for key in blocks:
        if abs(key - float(pressure)) < 1e-9:
            return blocks[key]
    raise ValueError(
        f"pressure={pressure} not found in {path}; available: {sorted(blocks)}")


def dft_file_path(pressure, dft_dir):
    """Path of the DFT one-body file for a pressure."""
    return Path(dft_dir) / f"Ni2O11_{float(pressure):g}GPa_ED.dat"


def mode(orb: int, spin: int) -> int:
    return 2 * orb + spin


def udd():
    """e_g 子空间平均 d-d 直接库仑 Udd。"""
    return A - 8.0 / 3.0 * B + 4.0 / 3.0 * C


TERM_EPS = 1e-12


def add_term(terms, operator_string, coefficient):
    """向哈密顿量字典累加一项；``operator_string`` 形如 ``"+_0 -_1"``。"""
    if abs(coefficient) > TERM_EPS:
        terms[operator_string] = terms.get(operator_string, 0.0) + coefficient


def density_term(orbital, spin):
    """轨道占据数 n_{orbital,spin} 的算符串。"""
    mode_index = mode(orbital, spin)
    return f"+_{mode_index} -_{mode_index}"


def double_occupancy_term(orbital):
    """同一轨道上、下自旋同时占据的算符串 n_{o↑} n_{o↓}。"""
    return f"{density_term(orbital, 0)} {density_term(orbital, 1)}"


def add_hopping(terms, orbital_a, orbital_b, amplitude):
    """添加同一自旋在 orbital_a 与 orbital_b 之间的对称跃迁项。"""
    for spin in (0, 1):
        add_term(terms, f"+_{mode(orbital_b, spin)} -_{mode(orbital_a, spin)}",
                 amplitude)
        add_term(terms, f"+_{mode(orbital_a, spin)} -_{mode(orbital_b, spin)}",
                 amplitude)


def add_onsite(terms, orbital, energy):
    """添加上、下自旋的轨道能。"""
    for spin in (0, 1):
        add_term(terms, density_term(orbital, spin), energy)


def build_interaction_terms():
    """相互作用项：Ni 的 d-d Kanamori 相互作用 + 各轨道 on-site Hubbard。"""
    terms = {}
    U_ni = A + 4.0 * B + 3.0 * C
    U_prime = A - 4.0 * B + C
    J_H = 4.0 * B + C

    # 1) on-site 库仑排斥 U：Ni 用 Racah U，面内 O 用 U_PP，顶角 O 用 U_OO。
    for orbital in NI + O_ALL:
        if orbital in NI:
            u_value = U_ni
        elif orbital in O_DN + O_UP:
            u_value = U_PP
        else:
            u_value = U_OO
        add_term(terms, double_occupancy_term(orbital), u_value)

    # 2) 同一 Ni 的两个 e_g 轨道（dx2、dz2）之间的 Kanamori 项。
    for first, second in NICKEL_PAIRS:
        for spin_first in (0, 1):
            for spin_second in (0, 1):
                # 同自旋取 U' - J，异自旋取 U'。
                u_value = (U_prime - J_H if spin_first == spin_second
                           else U_prime)
                operator_string = (
                    f"{density_term(first, spin_first)} "
                    f"{density_term(second, spin_second)}")
                add_term(terms, operator_string, u_value)

        first_up, first_dn = mode(first, 0), mode(first, 1)
        second_up, second_dn = mode(second, 0), mode(second, 1)
        # 自旋翻转与对跃迁项，hole 语言下系数分别为 -J_H 与 +J_H。
        add_term(terms, f"+_{first_up} -_{first_dn} "
                        f"+_{second_dn} -_{second_up}", -J_H)
        add_term(terms, f"+_{first_dn} -_{first_up} "
                        f"+_{second_up} -_{second_dn}", -J_H)
        add_term(terms, f"+_{first_up} +_{first_dn} "
                        f"-_{second_dn} -_{second_up}", J_H)
        add_term(terms, f"+_{second_up} +_{second_dn} "
                        f"-_{first_dn} -_{first_up}", J_H)
    return terms


def _reduced_dft_one_body(*, pressure, parameter_file):
    """由 parameters.txt 中的紧束缚参数构造无相互作用单体项。"""
    params = load_parameters(pressure, path=parameter_file)
    tpdx = params["TPDX"]
    tpdz = params["TPDZ"]
    tpd_z = params["TPD_Z"]
    tpd_z_out = params["TPD_Z_OUT"]
    tpp = params["TPP"]
    tpp_z = params["TPP_Z"]
    tpp_z_out = params["TPP_Z_OUT"]
    eps_d = params["EPS_D"]
    pz_offset = params["EPS_PZ_OFFSET"]
    pz_out_offset = params["EPS_PZ_OUT_OFFSET"]

    # 面内 O 的轨道能；内/外顶角 O 在此基础加上各自的偏移。
    eps_p = DELTA + (ND - 1) * udd()
    eps_pz = eps_p + pz_offset
    eps_pz_out = eps_p + pz_out_offset

    terms = {}

    # 1) Ni 的 e_g 轨道与同层面内 O 的跃迁。
    for ni_dx2, ni_dz2, plane in ((0, 1, O_DN), (2, 3, O_UP)):
        for oxygen, dx2_sign, dz2_sign in zip(plane, DPHASE, DZPHASE):
            add_hopping(terms, ni_dx2, oxygen, tpdx * dx2_sign)
            add_hopping(terms, ni_dz2, oxygen, tpdz * dz2_sign)

    # 2) Ni 的 dz2 与内顶角 O、外层顶角 O 的跃迁。
    add_hopping(terms, 1, O_AP, tpd_z)
    add_hopping(terms, 3, O_AP, -tpd_z)
    add_hopping(terms, 1, O_OUT_DN, tpd_z_out)
    add_hopping(terms, 3, O_OUT_UP, -tpd_z_out)

    # 3) 同一层内面内 O 之间的跃迁（p-p hopping）。
    for plane in (O_DN, O_UP):
        for first in (0, 1):
            for second in (2, 3):
                amplitude = -tpp * DPHASE[first] * DPHASE[second]
                add_hopping(terms, plane[first], plane[second], amplitude)

    # 4) 内顶角 O 与面内 O 的 pz-px/y 跃迁；下半层与上半层符号相反。
    for index, oxygen in enumerate(O_DN + O_UP):
        alternating_sign = 1.0 if index % 2 == 0 else -1.0
        layer_sign = 1.0 if index < 4 else -1.0
        add_hopping(terms, O_AP, oxygen,
                    alternating_sign * layer_sign * tpp_z)

    # 5) 外层顶角 O 与同层面内 O 的跃迁（上下层符号相反）。
    for index, oxygen in enumerate(O_DN):
        sign = 1.0 if index % 2 == 0 else -1.0
        add_hopping(terms, O_OUT_DN, oxygen, sign * tpp_z_out)
    for index, oxygen in enumerate(O_UP):
        sign = -1.0 if index % 2 == 0 else 1.0
        add_hopping(terms, O_OUT_UP, oxygen, sign * tpp_z_out)

    # 6) 各轨道的 onsite 能。
    for orbital, energy in ((0, EPS_DX2), (2, EPS_DX2),
                            (1, eps_d), (3, eps_d)):
        add_onsite(terms, orbital, energy)
    for oxygen in O_DN + O_UP:
        add_onsite(terms, oxygen, eps_p)
    add_onsite(terms, O_AP, eps_pz)
    for oxygen in (O_OUT_DN, O_OUT_UP):
        add_onsite(terms, oxygen, eps_pz_out)
    return terms


def _full_dft_one_body(*, pressure, dft_dir):
    """由完整 DFT 单体矩阵（43x43）提取 15 轨道哈密顿量。"""
    dft_file = dft_file_path(pressure, dft_dir)
    electron_matrix = np.loadtxt(dft_file)

    # DFT 文件是电子语言；空穴语言取 H_h = -H_e^T。
    hole_matrix = -electron_matrix.T.copy()

    # d 轨道对角元整体平移到参考轨道（D_REF_INDEX）为零。
    d_indices = np.arange(10)
    hole_matrix[d_indices, d_indices] -= hole_matrix[D_REF_INDEX,
                                                    D_REF_INDEX]

    # p 轨道对角元整体平移，使 p 参考轨道相对 d 参考轨道位于 shift_L。
    shift_l = DELTA + (ND - 1) * udd()
    p_indices = np.arange(10, hole_matrix.shape[0])
    hole_matrix[p_indices, p_indices] += (shift_l
                                          - hole_matrix[P_REF_INDEX,
                                                        P_REF_INDEX])

    # 只保留模型使用的 15 个轨道。
    one_body = hole_matrix[np.ix_(DFT_INDEX, DFT_INDEX)]

    terms = {}
    for row in range(N_ORB):
        for column in range(N_ORB):
            value = float(one_body[row, column])
            if abs(value) <= TERM_EPS:
                continue
            for spin in (0, 1):
                add_term(terms,
                         f"+_{mode(row, spin)} -_{mode(column, spin)}",
                         value)
    return terms


def build_noninteracting_terms(*, one_body, pressure, dft_dir,
                               parameter_file):
    """按 ``one_body`` 选择无相互作用项：``reduced_dft`` 或 ``full_dft``。"""
    if one_body == "reduced_dft":
        return _reduced_dft_one_body(pressure=pressure,
                                     parameter_file=parameter_file)
    if one_body == "full_dft":
        return _full_dft_one_body(pressure=pressure, dft_dir=dft_dir)
    raise ValueError(
        f'one_body must be "reduced_dft" or "full_dft", got {one_body!r}')


def build_hamiltonian(*, one_body, pressure, dft_dir, parameter_file,
                      reference_zero=None, return_terms=False):
    """合并无相互作用项与相互作用项，构造完整哈密顿量。"""
    terms = build_noninteracting_terms(
        one_body=one_body, pressure=pressure,
        dft_dir=dft_dir, parameter_file=parameter_file)
    for operator_string, coefficient in build_interaction_terms().items():
        terms[operator_string] = (terms.get(operator_string, 0.0)
                                  + coefficient)
    if reference_zero is not None:
        terms[""] = terms.get("", 0.0) - reference_zero
    if return_terms:
        return terms

    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.operators import FermionicOp

    ferm_op = FermionicOp(terms, num_spin_orbitals=N_MODES).normal_order()
    return ferm_op, JordanWignerMapper().map(ferm_op)


_ORB_LABEL = {
    0: "Ni0.dx2", 1: "Ni0.dz2", 2: "Ni1.dx2", 3: "Ni1.dz2",
    4: "Odn.px-", 5: "Odn.px+", 6: "Odn.py-", 7: "Odn.py+",
    8: "Oup.px-", 9: "Oup.px+", 10: "Oup.py-", 11: "Oup.py+",
    12: "Oap.pz", 13: "Oout_dn.pz", 14: "Oout_up.pz",
}


def mode_label(m: int) -> str:
    orb, spin = divmod(m, 2)
    return f"{_ORB_LABEL.get(orb, f'orb{orb}')}{'↑' if spin == 0 else '↓'}"


def format_jw_hamiltonian(qubit_op, sort_by_magnitude: bool = True) -> str:
    """把 SparsePauliOp 渲染成表格（qubit 0 在最左）。"""
    coeffs = np.asarray(qubit_op.coeffs)
    labels_all = [str(p) for p in qubit_op.paulis]
    order = (np.argsort(-np.abs(coeffs)) if sort_by_magnitude
             else np.arange(len(coeffs)))
    n = qubit_op.num_qubits
    head = (f"JW 变换后的哈密顿量（{len(coeffs)} 项，{n} qubit，"
            f"串按 qubit 0 → {n - 1} 从左到右排列）")
    lines = [head, "=" * len(head), "",
             f"{'#':>4}  {'coeff':>13}  {'Pauli string (q0..q%d)' % (n - 1)}"
             f"  {'作用位置':<}", "-" * 108]
    for rank, k in enumerate(order, start=1):
        c = coeffs[k]
        s = labels_all[k][::-1]
        cs = f"{c.real:+.6f}" if abs(c.imag) < 1e-12 else f"{c:.6f}"
        xy = [m for m, ch in enumerate(s) if ch in "XY"]
        zs = [m for m, ch in enumerate(s) if ch == "Z"]
        parts = []
        if xy:
            parts.append("X/Y: " + ", ".join(f"{m}({mode_label(m)})" for m in xy))
        if zs:
            if len(zs) == 1:
                parts.append(f"Z: {zs[0]}({mode_label(zs[0])})")
            else:
                parts.append(f"Z链: {zs[0]}({mode_label(zs[0])})"
                             f"→{zs[-1]}({mode_label(zs[-1])}) 共{len(zs)}个")
        lines.append(f"{rank:>4}  {cs:>13}  {s}  "
                     f"{'    '.join(parts) if parts else '常数项'}")
    return "\n".join(lines)


if __name__ == "__main__":
    from sqd_config import parse_args

    options = parse_args()
    ferm_op, qubit_op = build_hamiltonian(
        one_body=options.one_body, pressure=options.pressure,
        dft_dir=options.dft_dir, parameter_file=options.parameter_file)
    print(f"压力: {options.pressure} GPa   无相互作用: {options.one_body}")
    print(f"空间轨道: {N_ORB}  自旋轨道(qubit): {N_MODES}")
    print(f"Udd(eg) = {udd():.6f} eV   "
          f"shift_L = {DELTA + (ND - 1) * udd():.6f} eV")
    print(f"FermionicOp 项数: {len(ferm_op)}")
    print(f"SparsePauliOp 项数: {len(qubit_op)}")
    print(f"qubit 数: {qubit_op.num_qubits}")
    text = format_jw_hamiltonian(qubit_op)
    print("\n" + text)
    os.makedirs("results", exist_ok=True)
    path = (f"results/jw_hamiltonian_{options.one_body}_"
            f"{float(options.pressure):g}GPa.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n已保存: {path}")
