"""模型加载与费米子算符作用。

本模块负责两件事：
1. 从哈密顿量模块（默认 ``Hamitonian.py``）读取项列表，封装成 ``Model``；
2. 在行列式位掩码上作用哈密顿量的算符串。

约定
----
* 一个行列式是一个整数位掩码：第 ``2p`` 位表示轨道 ``p`` 的自旋向上空穴，
  第 ``2p+1`` 位表示自旋向下空穴（见 ``spin_orbital_bit``）；
* 哈密顿量项写成 ``(符号, mode)`` 列表，例如 ``"+_3 -_7"`` 是
  ``c†_3 c_7``（先湮灭 7，再产生 3）；
* 精确对角化模块在 ``exact_solve.py``。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HAM_FILE = "Hamitonian.py"
COEF_EPS = 1e-12


def popcount(x):
    """统计整数位掩码中 1 的个数（对 int 与 numpy 数组均可）。

    用一个 64 位 SWAR 位运算技巧同时计算多个元素，速度远快于 Python 循环。
    必须保持 64 位：1x2 团簇会使用到 31 位以上的二进制位，32 位掩码会
    同时破坏计数和费米子符号。
    """
    values = np.asarray(x, dtype=np.uint64)
    # 每 2 位一组，统计组内 1 的个数。
    values = values - ((values >> np.uint64(1))
                       & np.uint64(0x5555555555555555))
    # 每 4 位一组累加。
    values = ((values & np.uint64(0x3333333333333333))
              + ((values >> np.uint64(2)) & np.uint64(0x3333333333333333)))
    # 每 8 位一组累加。
    values = ((values + (values >> np.uint64(4)))
              & np.uint64(0x0F0F0F0F0F0F0F0F))
    # 把所有 8 位块求和到最高字节。
    with np.errstate(over="ignore"):       # 溢出回绕不影响最高字节的结果
        return ((values * np.uint64(0x0101010101010101))
                >> np.uint64(56))


def spin_orbital_bit(orbital, spin):
    """自旋轨道在行列式位掩码中的那一位（1 << mode）。

    spin=0 为上自旋（alpha），spin=1 为下自旋（beta）；
    空间轨道 i 对应第 2i、2i+1 位。
    """
    return 1 << (2 * orbital + spin)


def sector_mask(n_orb, spin):
    """某一自旋全部轨道对应的位掩码。"""
    return sum(spin_orbital_bit(orbital, spin) for orbital in range(n_orb))


def parity_sign(states, mode):
    """费米子符号 (-1)^(mode 以下已占据的 mode 数)。"""
    lower_bits = states & ((1 << mode) - 1)
    return np.where(popcount(lower_bits) & 1, -1, 1).astype(np.int8)


def parse_operator_string(text):
    """把 ``"+_3 -_7"`` 解析为 ``[("+", 3), ("-", 7)]``。"""
    return [(token.split("_")[0], int(token.split("_")[1]))
            for token in text.split()]


class Model:
    """构造好的哈密顿量模型：轨道信息、模型设置与算符项列表。"""

    def __init__(self, module, terms, pressure, one_body, dft_dir,
                 parameter_file):
        self.n_orb = module.N_ORB              # 空间轨道数
        self.n_modes = 2 * self.n_orb          # 自旋轨道数（= qubit 数）
        self.pressure = float(pressure)
        self.one_body = one_body
        self.dft_dir = Path(dft_dir)
        self.parameter_file = Path(parameter_file)
        # 算符串在加载时就解析成 (符号, mode) 列表，后续反复使用。
        self.terms = [(parse_operator_string(text), value)
                      for text, value in terms.items()]
        self.up_modes = list(range(0, self.n_modes, 2))
        self.dn_modes = list(range(1, self.n_modes, 2))
        # 带 Kanamori d-d 相互作用的空间轨道对。
        self.nickel_pairs = tuple(getattr(
            module, "NICKEL_PAIRS", ((0, 1), (2, 3))))


def load_module(path=HAM_FILE):
    """按路径加载哈密顿量模块（模块必须定义 ``N_ORB``）。"""
    spec = importlib.util.spec_from_file_location("ham", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ham"] = module
    spec.loader.exec_module(module)
    return module


def load_model(path=HAM_FILE, reference_zero=None, *, pressure, one_body,
               dft_dir, parameter_file):
    """按输入文件给出的设置构造模型。

    ``pressure``、``one_body``、``dft_dir``、``parameter_file`` 四个设置
    必须全部由输入文件提供：``Hamitonian.py`` 不含任何可调默认值。
    ``reference_zero`` 只能是数值（``"auto"`` 需要精确对角化，本函数不支持）。
    """
    if reference_zero == "auto":
        raise ValueError(
            "reference_zero='auto' needs exact diagonalization; "
            "the cluster pipeline does not support it")

    settings = {
        "pressure": pressure,
        "one_body": one_body,
        "dft_dir": dft_dir,
        "parameter_file": parameter_file,
    }
    missing = [name for name, value in settings.items()
               if value is None or value == ""]
    if missing:
        raise ValueError(
            f"missing model setting(s) for {path}: {', '.join(missing)}")

    module = load_module(path)
    terms = dict(module.build_hamiltonian(return_terms=True, **settings))
    if reference_zero is not None:
        terms[""] = terms.get("", 0.0) - reference_zero
    # 丢掉数值上为零的项。
    terms = {operator_string: value
             for operator_string, value in terms.items()
             if abs(value) > COEF_EPS}
    return Model(module, terms, **settings)


def apply_operator_string(states, operators):
    """把一条算符串作用到一批行列式位掩码上。

    算符串按哈密顿量书写顺序给出（如 ``"+_3 -_7"``）：
    * 它从右向左作用在右矢上，所以最右边的算符最先作用；
    * 每一步的费米子符号 = 该 mode 以下已占据 mode 数的奇偶性，
      在本次操作之前计算（Jordan-Wigner 约定）。

    返回 ``(new_states, signs, illegal)``：
    * ``new_states``：作用后的位掩码；
    * ``signs``：每一步费米子符号的乘积；
    * ``illegal``：非法分量标记（产生算符碰到已占据 mode，
      或湮灭算符碰到空 mode）。这些分量仍会继续推进位掩码以保持形状，
      由调用方在最后丢弃。
    """
    new_states = states.copy()
    signs = np.ones(len(states), dtype=np.int8)
    illegal = np.zeros(len(states), dtype=bool)

    # 最右边的算符直接作用在右矢上，故逆序遍历。
    for symbol, mode_index in reversed(operators):
        bit = 1 << mode_index
        is_occupied = (new_states & bit) != 0
        parity = parity_sign(new_states, mode_index)

        if symbol == "+":
            # 产生算符：不能作用到已经占据的 mode。
            illegal |= is_occupied
            new_states = new_states | bit
        else:
            # 湮灭算符：不能作用到空的 mode。
            illegal |= ~is_occupied
            new_states = new_states & ~bit

        signs *= parity

    return new_states, signs, illegal
