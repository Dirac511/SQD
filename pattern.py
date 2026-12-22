"""Exact-diagonalize a small model and print the physical ground-state pattern.

The pattern is taken from the dominant *configuration class* of the exact
ground state (``d8L - d8`` etc. for the 15-orbital p-d model), and within that
class from the determinant with the largest amplitude. A rounded top-n
occupation pattern is printed as a fallback and for comparison.

Degenerate ground states are handled with a tiny random diagonal, so the
pattern does not depend on the ARPACK start vector.

The printed lists are JSON values for ``seed_alpha``/``seed_beta``; set
``seeded_reference`` to true in the run config to use them.
"""
import argparse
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
from sqd_recovery import occupation_from_state      # noqa: E402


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--hamiltonian", default="Hamitonian.py")
    parser.add_argument("--n-up", type=int, required=True)
    parser.add_argument("--n-dn", type=int, required=True)
    parser.add_argument("--bias", type=float, default=1e-4,
                        help="random diagonal that picks one degenerate "
                             "ground state")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = load_model(args.hamiltonian)
    hamiltonian, masks, _ = build_sector(model, args.n_up, args.n_dn)
    rng = np.random.default_rng(args.seed)
    values, vectors = eigsh(
        hamiltonian + sparse.diags(rng.normal(scale=args.bias, size=len(masks))),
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
    up = sorted(np.argsort(-alpha)[:args.n_up].tolist())
    down = sorted(np.argsort(-beta)[:args.n_dn].tolist())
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
