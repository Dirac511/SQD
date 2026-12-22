"""
La3Ni2O7 双层 15 轨道 p-d 模型（空穴语言，5 个空穴）。

哈密顿量分为两部分：
  * 相互作用项 build_interaction_terms：
      Ni d-d Racah（e_g 子空间 Kanamori）+ O 单带 Hubbard；
  * 无相互作用项 build_noninteracting_terms：
      one_body="tight_binding"：读取 parameters.txt 的紧束缚参数；
      one_body="dft"：使用完整 DFT_data 中选中 15 个轨道的 15x15 单体矩阵。

轨道索引:
  0/1  Ni0(下层) dx2/dz2，2/3 Ni1(上层) dx2/dz2；
  4-7 下层面内 O，8-11 上层面内 O；
  12 内顶角 O，13/14 下/上外层顶角 O。
自旋 s=0 上、s=1 下；mode = 2*orb + s。
"""
import os
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
PARAMETER_FILE = _HERE / "parameters.txt"
DFT_DIR = _HERE.parent.parent / "DFT_data"

PRESSURE = 0                    # 默认压力 (GPa)，可选 0/16/30
ONE_BODY = "tight_binding"      # 可选 "tight_binding" / "dft"
ONE_BODY_MODES = ("tight_binding", "dft")


def load_parameters(pressure=PRESSURE, path=PARAMETER_FILE):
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


# 当前默认压力下的紧束缚参数
_DEFAULT = load_parameters(PRESSURE)
TPDX = _DEFAULT["TPDX"]
TPDZ = _DEFAULT["TPDZ"]
TPD_Z = _DEFAULT["TPD_Z"]
TPD_Z_OUT = _DEFAULT["TPD_Z_OUT"]
TPP = _DEFAULT["TPP"]
TPP_Z = _DEFAULT["TPP_Z"]
TPP_Z_OUT = _DEFAULT["TPP_Z_OUT"]
EPS_D = _DEFAULT["EPS_D"]
EPS_PZ_OFFSET = _DEFAULT["EPS_PZ_OFFSET"]
EPS_PZ_OUT_OFFSET = _DEFAULT["EPS_PZ_OUT_OFFSET"]

# 压力无关参数 (eV)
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


def mode(orb: int, spin: int) -> int:
    return 2 * orb + spin


def udd(A=A, B=B, C=C):
    """e_g 子空间平均 d-d 直接库仑 Udd。"""
    return A - 8.0 / 3.0 * B + 4.0 / 3.0 * C


def _add(terms, key, val):
    if abs(val) > 1e-12:
        terms[key] = terms.get(key, 0.0) + val


def build_interaction_terms(*, u_pp=U_PP, u_oo=U_OO, A=A, B=B, C=C):
    """相互作用项：Ni d-d Kanamori + O on-site Hubbard。"""
    terms = {}
    U_ni = A + 4.0 * B + 3.0 * C
    U_prime = A - 4.0 * B + C
    J_H = 4.0 * B + C

    for o in NI + O_ALL:
        u = U_ni if o in NI else (u_pp if o in O_DN + O_UP else u_oo)
        _add(terms, f"+_{mode(o, 0)} -_{mode(o, 0)} "
                    f"+_{mode(o, 1)} -_{mode(o, 1)}", u)

    for a, b in NICKEL_PAIRS:
        for s1 in (0, 1):
            for s2 in (0, 1):
                u = (U_prime - J_H) if s1 == s2 else U_prime
                _add(terms, f"+_{mode(a, s1)} -_{mode(a, s1)} "
                            f"+_{mode(b, s2)} -_{mode(b, s2)}", u)
        _add(terms, f"+_{mode(a, 0)} -_{mode(a, 1)} "
                    f"+_{mode(b, 1)} -_{mode(b, 0)}", -J_H)
        _add(terms, f"+_{mode(a, 1)} -_{mode(a, 0)} "
                    f"+_{mode(b, 0)} -_{mode(b, 1)}", -J_H)
        _add(terms, f"+_{mode(a, 0)} +_{mode(a, 1)} "
                    f"-_{mode(b, 1)} -_{mode(b, 0)}", J_H)
        _add(terms, f"+_{mode(b, 0)} +_{mode(b, 1)} "
                    f"-_{mode(a, 1)} -_{mode(a, 0)}", J_H)
    return terms


def _tight_binding_one_body(*, pressure=PRESSURE,
                            tpdx=None, tpdz=None, tpd_z=None, tpd_z_out=None,
                            tpp=None, tpp_z=None, tpp_z_out=None,
                            eps_dx2=EPS_DX2, eps_d=None,
                            A=A, B=B, C=C, delta=DELTA, nd=ND,
                            pz_offset=None, pz_out_offset=None):
    params = load_parameters(pressure)
    tpdx = params["TPDX"] if tpdx is None else tpdx
    tpdz = params["TPDZ"] if tpdz is None else tpdz
    tpd_z = params["TPD_Z"] if tpd_z is None else tpd_z
    tpd_z_out = params["TPD_Z_OUT"] if tpd_z_out is None else tpd_z_out
    tpp = params["TPP"] if tpp is None else tpp
    tpp_z = params["TPP_Z"] if tpp_z is None else tpp_z
    tpp_z_out = params["TPP_Z_OUT"] if tpp_z_out is None else tpp_z_out
    eps_d = params["EPS_D"] if eps_d is None else eps_d
    pz_offset = params["EPS_PZ_OFFSET"] if pz_offset is None else pz_offset
    pz_out_offset = (params["EPS_PZ_OUT_OFFSET"] if pz_out_offset is None
                     else pz_out_offset)

    eps_p = delta + (nd - 1) * udd(A, B, C)
    eps_pz = eps_p + pz_offset
    eps_pz_out = eps_p + pz_out_offset

    terms = {}

    def hop(o1, o2, t):
        for s in (0, 1):
            _add(terms, f"+_{mode(o2, s)} -_{mode(o1, s)}", t)
            _add(terms, f"+_{mode(o1, s)} -_{mode(o2, s)}", t)

    def onsite(o, eps):
        for s in (0, 1):
            _add(terms, f"+_{mode(o, s)} -_{mode(o, s)}", eps)

    for ni_dx2, ni_dz2, plane in ((0, 1, O_DN), (2, 3, O_UP)):
        for p, dp, dzp in zip(plane, DPHASE, DZPHASE):
            hop(ni_dx2, p, tpdx * dp)
            hop(ni_dz2, p, tpdz * dzp)

    hop(1, O_AP, tpd_z)
    hop(3, O_AP, -tpd_z)
    hop(1, O_OUT_DN, tpd_z_out)
    hop(3, O_OUT_UP, -tpd_z_out)

    for plane in (O_DN, O_UP):
        for i in (0, 1):
            for j in (2, 3):
                hop(plane[i], plane[j], -tpp * DPHASE[i] * DPHASE[j])

    for i, p in enumerate(O_DN + O_UP):
        s = 1.0 if i % 2 == 0 else -1.0
        hop(O_AP, p, (s if i < 4 else -s) * tpp_z)
    for i, p in enumerate(O_DN):
        hop(O_OUT_DN, p, (1.0 if i % 2 == 0 else -1.0) * tpp_z_out)
    for i, p in enumerate(O_UP):
        hop(O_OUT_UP, p, (-1.0 if i % 2 == 0 else 1.0) * tpp_z_out)

    for o, eps in ((0, eps_dx2), (2, eps_dx2), (1, eps_d), (3, eps_d)):
        onsite(o, eps)
    for p in O_DN + O_UP:
        onsite(p, eps_p)
    onsite(O_AP, eps_pz)
    for p in (O_OUT_DN, O_OUT_UP):
        onsite(p, eps_pz_out)
    return terms


def _dft_one_body(*, pressure=PRESSURE, delta=DELTA, nd=ND,
                  A=A, B=B, C=C, dft_file=None):
    if dft_file is None:
        dft_file = DFT_DIR / f"Ni2O11_{float(pressure):g}GPa_ED.dat"
    he = np.loadtxt(dft_file)
    hh = -he.T.copy()
    d_diag = np.arange(10)
    hh[d_diag, d_diag] -= hh[D_REF_INDEX, D_REF_INDEX]
    shift_l = delta + (nd - 1) * udd(A, B, C)
    p_diag = np.arange(10, hh.shape[0])
    hh[p_diag, p_diag] += shift_l - hh[P_REF_INDEX, P_REF_INDEX]
    one_body = hh[np.ix_(DFT_INDEX, DFT_INDEX)]

    terms = {}
    for i in range(N_ORB):
        for j in range(N_ORB):
            val = float(one_body[i, j])
            if abs(val) <= 1e-12:
                continue
            for s in (0, 1):
                _add(terms, f"+_{mode(i, s)} -_{mode(j, s)}", val)
    return terms


def build_noninteracting_terms(*, one_body=ONE_BODY, pressure=PRESSURE,
                               tpdx=None, tpdz=None, tpd_z=None, tpd_z_out=None,
                               tpp=None, tpp_z=None, tpp_z_out=None,
                               eps_dx2=EPS_DX2, eps_d=None,
                               A=A, B=B, C=C, delta=DELTA, nd=ND,
                               pz_offset=None, pz_out_offset=None,
                               dft_file=None):
    """无相互作用项，one_body 可为 "tight_binding" 或 "dft"。"""
    if one_body == "tight_binding":
        return _tight_binding_one_body(
            pressure=pressure, tpdx=tpdx, tpdz=tpdz,
            tpd_z=tpd_z, tpd_z_out=tpd_z_out,
            tpp=tpp, tpp_z=tpp_z, tpp_z_out=tpp_z_out,
            eps_dx2=eps_dx2, eps_d=eps_d,
            A=A, B=B, C=C, delta=delta, nd=nd,
            pz_offset=pz_offset, pz_out_offset=pz_out_offset)
    if one_body == "dft":
        return _dft_one_body(
            pressure=pressure, delta=delta, nd=nd,
            A=A, B=B, C=C, dft_file=dft_file)
    raise ValueError(f"one_body must be one of {ONE_BODY_MODES}, got {one_body!r}")


def build_hamiltonian(*, one_body=ONE_BODY, pressure=PRESSURE,
                      u_pp=U_PP, u_oo=U_OO,
                      tpdx=None, tpdz=None, tpd_z=None, tpd_z_out=None,
                      tpp=None, tpp_z=None, tpp_z_out=None,
                      eps_dx2=EPS_DX2, eps_d=None,
                      A=A, B=B, C=C, delta=DELTA, nd=ND,
                      pz_offset=None, pz_out_offset=None, dft_file=None,
                      reference_zero=None, return_terms=False):
    """合并无相互作用项与相互作用项，构造完整哈密顿量。"""
    terms = build_noninteracting_terms(
        one_body=one_body, pressure=pressure,
        tpdx=tpdx, tpdz=tpdz, tpd_z=tpd_z, tpd_z_out=tpd_z_out,
        tpp=tpp, tpp_z=tpp_z, tpp_z_out=tpp_z_out,
        eps_dx2=eps_dx2, eps_d=eps_d,
        A=A, B=B, C=C, delta=delta, nd=nd,
        pz_offset=pz_offset, pz_out_offset=pz_out_offset,
        dft_file=dft_file)
    for key, val in build_interaction_terms(
            u_pp=u_pp, u_oo=u_oo, A=A, B=B, C=C).items():
        terms[key] = terms.get(key, 0.0) + val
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
    ferm_op, qubit_op = build_hamiltonian()
    print(f"压力: {PRESSURE} GPa   无相互作用: {ONE_BODY}")
    print(f"空间轨道: {N_ORB}  自旋轨道(qubit): {N_MODES}")
    print(f"Udd(eg) = {udd():.6f} eV   shift_L = {DELTA + (ND-1)*udd():.6f} eV")
    print(f"FermionicOp 项数: {len(ferm_op)}")
    print(f"SparsePauliOp 项数: {len(qubit_op)}")
    print(f"qubit 数: {qubit_op.num_qubits}")
    text = format_jw_hamiltonian(qubit_op)
    print("\n" + text)
    os.makedirs("results", exist_ok=True)
    path = f"results/jw_hamiltonian_{ONE_BODY}_{PRESSURE:g}GPa.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n已保存: {path}")
