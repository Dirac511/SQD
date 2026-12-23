"""自旋投影：补全自旋封闭空间，并按总自旋 S 求自旋纯基态。

物理依据：模型哈密顿量与总自旋对易，即 [H, S^2] = 0。在固定
(N_up, N_dn) 扇区里

    S^2 = Sz(Sz + 1) + S^- S^+,    S^+ = sum_i c†_{i,up} c_{i,down},

而 S^+ 只翻转同一空间轨道内的自旋，不改变每个轨道上有几个空穴
（称为“空间占据模式”）。因此：

1. ``spin_closed_space`` 把每个采样到的空间占据模式，补全为该扇区下
   所有自旋分配，得到对 S^+、S^-、S^2 封闭的最小空间；
2. 空间按模式分块，``_spin_blocks`` 逐块对角化 S^2（每块很小）；
3. ``_spin_subspace`` 把本征值等于 S(S+1) 的本征矢按总自旋 S 拼成
   基矩阵，并统计其中有多少态只用输入行列式就能构成；
4. ``project_spin_states`` 在每个 S 子空间里对投影哈密顿量求最低态；
   输入行列式里没有自旋纯态的 S 扇区不补全。

位掩码约定同 ``sqd_sampling``：第 2p 位是轨道 p 的 alpha 空穴，
第 2p+1 位是 beta 空穴。
"""
from itertools import combinations

import numpy as np
from scipy import linalg
from scipy.sparse import coo_matrix, csr_matrix, identity

from model import apply_operator_string
from sqd_sampling import lowest_eigenpair, project_hamiltonian

SPIN_EIGENVALUE_TOL = 1e-6       # tolerance when matching S(S+1)
SPIN_SUMMARY_KEYS = ("spin", "spin_square", "spin_square_expectation",
                     "state_count", "input_states", "added_states",
                     "energy")


def _spin_raising_matrix(basis, n_orb, n_up, n_dn):
    """S^+ = sum_i c†_{i,up} c_{i,down} in the given determinant basis.

    Every column is S^+|basis[j]> written on the distinct target
    determinants it reaches (rows indexed in first-seen order). The matrix
    is exact even when those targets lie outside the basis: with
    S^2 = Sz(Sz + 1) + (S^+)^† S^+, only S^+ applied to the basis is needed.
    """
    if n_dn == 0 or n_up >= n_orb:
        return csr_matrix((0, len(basis)))

    target_rows = {}
    rows, columns, values = [], [], []
    for orbital in range(n_orb):
        target_masks, signs, illegal = apply_operator_string(
            basis, [("+", 2 * orbital), ("-", 2 * orbital + 1)])
        valid_columns = np.nonzero(~illegal)[0]
        for column in valid_columns:
            target = int(target_masks[column])
            row = target_rows.get(target)
            if row is None:
                row = len(target_rows)
                target_rows[target] = row
            rows.append(row)
            columns.append(int(column))
            values.append(float(signs[column]))
    if not rows:
        return csr_matrix((0, len(basis)))
    return csr_matrix((values, (rows, columns)),
                      shape=(len(target_rows), len(basis)))


def spin_square_matrix(determinants, n_orb, n_up, n_dn):
    """Matrix of S^2 on the given determinants.

    In a fixed (N_up, N_dn) sector S^2 = Sz(Sz+1) + S^- S^+ and
    S^- S^+ = (S^+)^T S^+, so the matrix is sparse and positive
    semidefinite.
    """
    basis = np.asarray(determinants, dtype=np.int64)
    sz = 0.5 * (n_up - n_dn)
    result = identity(len(basis), format="csr", dtype=float) * sz * (sz + 1.0)

    raising = _spin_raising_matrix(basis, n_orb, n_up, n_dn)
    if raising.shape[0] > 0:
        result = result + raising.T @ raising
    return result.tocsr()


def spin_square_expectation(determinants, amplitudes, n_orb, n_up, n_dn):
    """Return <psi|S^2|psi> for amplitudes on the given determinants."""
    matrix = spin_square_matrix(determinants, n_orb, n_up, n_dn)
    vector = np.asarray(amplitudes, dtype=float)
    return float(vector @ (matrix @ vector))


def _spatial_occupation(masks, n_orb, spin):
    """Spatial occupation of one spin: bit p set if orbital p is occupied."""
    spatial = np.zeros(len(masks), dtype=np.int64)
    for orbital in range(n_orb):
        spatial |= ((masks >> (2 * orbital + spin)) & 1) << orbital
    return spatial


def _interleave_spins(alpha_spatial, beta_spatial, n_orb):
    """Determinant mask from the alpha and beta spatial occupation masks."""
    mask = 0
    for orbital in range(n_orb):
        mask |= ((alpha_spatial >> orbital) & 1) << (2 * orbital)
        mask |= ((beta_spatial >> orbital) & 1) << (2 * orbital + 1)
    return mask


def spin_closed_space(determinants, n_orb, n_up, n_dn):
    """Complete sampled determinants to the smallest spin-closed space.

    A spatial pattern fixes how many holes each orbital holds. Spin
    operators only flip spins inside one orbital, so they never change the
    pattern. Every sampled pattern is completed with all of its spin
    assignments in the (n_up, n_dn) sector; the result is invariant under
    S^+, S^- and S^2, and S^2 acts block by block on each pattern.

    Returns ``(basis, pattern_ids)``: sorted determinant basis and the
    spatial-pattern index of every determinant.
    """
    masks = np.unique(np.asarray(determinants, dtype=np.int64))
    spatial_full = (1 << n_orb) - 1
    alpha = _spatial_occupation(masks, n_orb, 0)
    beta = _spatial_occupation(masks, n_orb, 1)
    # Pattern key: low bits mark doubly occupied orbitals, high bits
    # mark singly occupied orbitals.
    patterns = np.unique((alpha & beta) | ((alpha ^ beta) << n_orb))

    closed, closed_patterns = [], []
    for pattern_index, pattern in enumerate(patterns):
        double = int(pattern) & spatial_full
        single = int(pattern) >> n_orb
        single_orbitals = [orbital for orbital in range(n_orb)
                           if (single >> orbital) & 1]
        # Doubly occupied orbitals already hold one alpha hole each.
        up_single = n_up - double.bit_count()
        # Cannot happen for patterns derived from valid determinants, but
        # skip defensively instead of building an inconsistent determinant.
        if not 0 <= up_single <= len(single_orbitals):
            continue
        for chosen in combinations(single_orbitals, up_single):
            alpha_choice = 0
            for orbital in chosen:
                alpha_choice |= 1 << orbital
            alpha_mask = double | alpha_choice
            beta_mask = double | (single ^ alpha_choice)
            closed.append(_interleave_spins(alpha_mask, beta_mask, n_orb))
            closed_patterns.append(pattern_index)
    order = np.argsort(closed, kind="stable")
    basis = np.asarray(closed, dtype=np.int64)[order]
    pattern_ids = np.asarray(closed_patterns, dtype=np.int64)[order]
    return basis, pattern_ids


def _spin_blocks(basis, pattern_ids, n_orb, n_up, n_dn):
    """Diagonalize S^2 separately on every spatial-pattern block.

    Returns ``[(members, eigenvalues, eigenvectors), ...]`` where
    ``members`` are the block's rows in ``basis``.
    """
    s2_matrix = spin_square_matrix(basis, n_orb, n_up, n_dn)
    blocks = []
    for pattern in np.unique(pattern_ids):
        members = np.nonzero(pattern_ids == pattern)[0]
        block = s2_matrix[members][:, members].toarray()
        eigenvalues, eigenvectors = linalg.eigh(block)
        blocks.append((members, eigenvalues, eigenvectors))
    return blocks


def _spin_subspace(blocks, spin_value, input_mask):
    """Sparse basis matrix of the S = spin_value subspace.

    Columns are the S^2 eigenvectors with eigenvalue S(S+1) across all
    spatial-pattern blocks; rows index the spin-closed determinant basis.
    Also counts how many spin-pure states use only input determinants
    (``input_mask``); the rest need determinants added by the closure.

    Returns ``(matrix, dimension, input_dimension)``, or
    ``(None, 0, 0)`` when the space has no state with that total spin.
    """
    target = spin_value * (spin_value + 1.0)
    rows, columns, values = [], [], []
    column_count = 0
    input_dimension = 0
    for members, eigenvalues, eigenvectors in blocks:
        selected = np.nonzero(
            np.abs(eigenvalues - target) <= SPIN_EIGENVALUE_TOL)[0]
        if selected.size == 0:
            continue
        # A spin-pure vector uses only input determinants when it has zero
        # coefficient on every added determinant of this block.
        block_vectors = eigenvectors[:, selected]
        added_rows = ~input_mask[members]
        if added_rows.any():
            restricted = block_vectors[added_rows, :]
            input_dimension += int(selected.size
                                   - np.linalg.matrix_rank(restricted))
        else:
            input_dimension += int(selected.size)
        for local in selected:
            rows.extend(members.tolist())
            columns.extend([column_count] * len(members))
            values.extend(eigenvectors[:, local].tolist())
            column_count += 1
    if column_count == 0:
        return None, 0, 0
    n_rows = sum(len(members) for members, _, _ in blocks)
    matrix = coo_matrix((values, (rows, columns)),
                        shape=(n_rows, column_count)).tocsr()
    return matrix, column_count, input_dimension


def _allowed_spins(n_up, n_dn, n_orb):
    """Total spins S = |Sz|, |Sz|+1, ... allowed in a fixed (N_up,N_dn) sector."""
    holes = n_up + n_dn
    spin = abs(n_up - n_dn) / 2.0
    max_spin = min(holes, 2 * n_orb - holes) / 2.0
    while spin <= max_spin + 1e-9:
        yield spin
        spin += 1.0


def _state_summary(state):
    """The JSON-friendly subset of one spin-sector result."""
    return {key: state[key] for key in SPIN_SUMMARY_KEYS}


def project_spin_states(model, determinants, n_up, n_dn):
    """Spin-pure diagonalization in the spin-closed extension of a space.

    The input determinants are completed to their spin-closed space (see
    ``spin_closed_space``), where the projected Hamiltonian commutes with
    S^2. H is diagonalized separately inside every allowed total-spin sector
    S; a sector with no spin-pure state built from the input determinants
    alone is skipped (it would live entirely on added determinants).

    Returns ``(energy, spin_space, amplitudes, diagnostics)`` for the
    ground spin state, with ``amplitudes`` on ``spin_space``.
    """
    input_determinants = np.unique(np.asarray(determinants, dtype=np.int64))
    basis, pattern_ids = spin_closed_space(
        input_determinants, model.n_orb, n_up, n_dn)
    input_mask = np.isin(basis, input_determinants)
    blocks = _spin_blocks(basis, pattern_ids, model.n_orb, n_up, n_dn)
    hamiltonian = project_hamiltonian(model, basis)

    states = []
    skipped_spins = []
    for spin in _allowed_spins(n_up, n_dn, model.n_orb):
        spin_basis, state_count, input_count = _spin_subspace(
            blocks, spin, input_mask)
        if state_count == 0:
            continue
        if input_count == 0:
            skipped_spins.append(spin)
            continue
        reduced = (spin_basis.T @ (hamiltonian @ spin_basis)).tocsr()
        energy, vector = lowest_eigenpair(reduced)
        amplitudes = spin_basis @ vector
        states.append({
            "spin": spin,
            "spin_square": spin * (spin + 1.0),
            "spin_square_expectation": spin_square_expectation(
                basis, amplitudes, model.n_orb, n_up, n_dn),
            "state_count": int(state_count),
            "input_states": int(input_count),
            "added_states": int(state_count - input_count),
            "energy": float(energy),
            "amplitudes": amplitudes,
        })
    if not states:
        raise ValueError(
            "spin-closed space contains no spin-pure state that is already "
            "expressible from the input determinants")

    ground = min(states, key=lambda state: state["energy"])
    diagnostics = {
        "input_dim": int(input_determinants.size),
        "spin_closed_dim": int(len(basis)),
        "states": [_state_summary(state) for state in states],
        "skipped_spins": skipped_spins,
        "ground_spin": ground["spin"],
        "spin_square_after": ground["spin_square_expectation"],
        "energy": ground["energy"],
    }
    return ground["energy"], basis, ground["amplitudes"], diagnostics
