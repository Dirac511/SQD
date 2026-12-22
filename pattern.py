"""在 input.json 指定的模型中做精确对角化，并打印占据构型（参考态种子）。

做法：
1. 在 ``input.json`` 的孔数/扇区下求基态；
2. 取权重最大的构型类（例如 d8L-d8），并在该类内取振幅最大的行列式，
   把它作为 ``seed_alpha`` / ``seed_beta``；
3. 同时给出按占据数取整的备选种子。

对简并基态，用固定的确定性小扰动打破简并，避免结果依赖 ARPACK 的随机
初值。模型、空穴数和扇区全部来自 input.json，不接受命令行参数。

输出的两个列表可以直接填入 input.json 的 ``seed_alpha``/``seed_beta``，
并配合 ``"seeded_reference": true`` 使用。
"""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exact_solve import (block_modes, build_sector, config_label,  # noqa: E402
                         mode_groups)
from model import load_model                        # noqa: E402
from sqd_config import (model_overrides, parse_args,  # noqa: E402
                        resolve_particle_sector)
from sqd_recovery import occupation_from_state      # noqa: E402

DEGENERATE_BIAS = 1e-4
DEGENERATE_SEED = 0


def class_pattern(model, masks, vector):
    """Dominant configuration class and its most probable determinant.

    Returns ``(label, weight, mask)`` or ``None`` when the orbital families
    of ``exact_solve`` do not cover this model.
    """
    groups = mode_groups()
    if max(mode for _, modes in groups for mode in modes) >= model.n_modes:
        return None

    bits = (masks[:, None] >> np.arange(model.n_modes)) & 1
    counts = np.stack([bits[:, modes].sum(axis=1) for _, modes in groups],
                      axis=1)
    blocks = block_modes(groups)

    def block_count(block):
        return counts[:, blocks[block]].sum(axis=1)

    labels = np.stack([block_count(block) for block in
                       ("Ni上", "Ni下", "O面内上", "O面内下",
                        "O内顶", "O外上", "O外下")], axis=1)
    weights = np.abs(vector) ** 2
    merged = {}
    for label, weight in zip(map(tuple, labels.tolist()), weights.tolist()):
        merged[label] = merged.get(label, 0.0) + weight
    top = max(merged, key=merged.get)
    members = np.where((labels == np.array(top)).all(axis=1))[0]
    best = members[int(np.argmax(np.abs(vector[members])))]
    return top, float(merged[top]), int(masks[best])


def sites_of(mask, n_orb):
    up = [p for p in range(n_orb) if (mask >> (2 * p)) & 1]
    down = [p for p in range(n_orb) if (mask >> (2 * p + 1)) & 1]
    return up, down


def main():
    options = parse_args()
    model = load_model(options.hamiltonian, **model_overrides(options))
    n_up, n_dn = resolve_particle_sector(
        options.holes, model.n_orb, options.n_up, options.n_dn)

    hamiltonian, masks, _ = build_sector(model, n_up, n_dn)
    rng = np.random.default_rng(DEGENERATE_SEED)
    values, vectors = eigsh(
        hamiltonian + sparse.diags(
            rng.normal(scale=DEGENERATE_BIAS, size=len(masks))),
        k=4, which="SA")
    vector = vectors[:, int(np.argmin(values))]
    energy = float(np.real(vector.conj() @ (hamiltonian @ vector)))
    print(f"E0 = {energy:.9f} eV, sector dim {len(masks)}")
    print(f"next eigenvalues: {np.round(np.sort(values)[1:], 6)}")

    physical = class_pattern(model, masks, vector)
    if physical is not None:
        label, weight, mask = physical
        up, down = sites_of(mask, model.n_orb)
        print(f"\ndominant class: {config_label(*label)}  "
              f"(weight {weight:.3f}, label {label})")
        print(f'  "seed_alpha": {up}')
        print(f'  "seed_beta":  {down}')

    occupation = occupation_from_state(masks, vector, model.n_orb)
    alpha, beta = occupation[0::2], occupation[1::2]
    up = sorted(np.argsort(-alpha)[:n_up].tolist())
    down = sorted(np.argsort(-beta)[:n_dn].tolist())
    print("\nrounded occupations (charge only):")
    print(f'  "seed_alpha": {up}')
    print(f'  "seed_beta":  {down}')

    gap = float(np.sort(values)[1] - np.sort(values)[0])
    if gap < 1e-6:
        print("note: the ground state is degenerate; the class is unique but "
              "the representative depends on the symmetry-broken member "
              "(ligand site and layer orientation), and all members converge "
              "to the same reference.")


if __name__ == "__main__":
    main()
