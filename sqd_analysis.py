"""SQD / ext-SQD 本征态的构型分析（输出分层构型表）。

SQD 与 ext-SQD 的最后一步都是在固定行列式空间上对哈密顿量做投影并
对角化，得到一个归一化本征矢。这里按与精确对角化完全相同的分层标签
``(h_up, h_dn, L_up, L_dn, O内顶, O外上, O外下)`` 统计权重，
输出权重最高的构型类、每类的权重、组态数和标签，便于与 ED 结果逐行比较。
上下层互换的两个标签视为同一构型类，权重与组态数合并。
"""
import numpy as np

from exact_solve import (block_modes, config_label, layered_weights,
                         mode_groups, pad, type_weights)
from sqd_logging import log_line, log_section, log_value

LEADING_CONFIGURATIONS = 15


def log_configuration_analysis(heading, determinants, amplitudes, model,
                               leading=LEADING_CONFIGURATIONS):
    """Print the layered configuration table of a normalized eigenvector.

    Returns the summary with a ``leading`` list (one entry per tabulated
    configuration class), or ``None`` when there is no eigenvector to
    analyse.
    """
    log_section(heading)
    determinants = np.asarray(determinants, dtype=np.int64)
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    if determinants.size == 0 or amplitudes.size != determinants.size:
        log_value("space", f"dim={determinants.size:,}, "
                           "no eigenvector to analyse")
        return None

    total = float(np.dot(amplitudes, amplitudes))
    if total <= 0.0:
        raise ValueError("eigenvector carries no weight")
    summary = {"dim": int(determinants.size)}
    weight = amplitudes ** 2 / total
    groups = mode_groups()
    ordered, basis_count = type_weights(model, determinants, weight, groups)
    blocks = block_modes(groups)
    merged, counts = layered_weights(ordered, basis_count, blocks)

    n_holes = int(determinants[0]).bit_count()
    log_line("")
    log_line("构型占比（分层标签，上下层互换归为一类）")
    log_line("  标签 = O{外上}-上层 d^{10-h}L - O{内顶}-下层 d^{10-h}L "
             "- O{外下}；h 为该层 e_g 空穴数，L = 面内 O 空穴")
    log_line("  分层标签 (h↑,h↓,L↑,L↓,O内顶,O外上,O外下)")
    log_line("")
    log_line(f"  前 {leading} 个构型（N_h = {n_holes}）")
    log_line("  " + pad("构型", 30) + pad("权重", 9, ">")
             + pad("组态数", 10, ">") + "   标签")
    entries = []
    ranked = sorted(merged.items(), key=lambda item: -item[1])
    for label, share in ranked[:leading]:
        name = config_label(*label)
        log_line("  " + pad(name, 30) + f"{share:>9.3f}{counts[label]:>10,}   "
                 + f"({','.join(str(v) for v in label)})")
        entries.append({"label": label, "configuration": name,
                        "weight": float(share),
                        "determinants": int(counts[label])})

    summary["leading"] = entries
    return summary
