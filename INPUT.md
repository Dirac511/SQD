# input.json parameters

`python sqd_main.py` requires `input.json` in the working directory (pass another file as the first argument to use it instead) and exits if it is missing. The file is strict JSON; CLI options override it, and parentheses give the default used when a key is omitted. Energies are in eV.

## Model and particle sector

- `hamiltonian` (`Hamitonian.py`): module defining `N_ORB` and `build_hamiltonian`. `Hamitonian_1x2.py` is the 24-orbital 1x2 cluster.
- `holes` (5): total holes, 0..2*N_ORB (0..26 for 13 orbitals).
- `n_up`, `n_dn` (null): spin-up / spin-down holes. Both null: `n_dn = holes // 2`, `n_up = holes - n_dn`. One given: the other is `holes` minus it. Both given: they must sum to `holes` and lie in 0..N_ORB.

The HF/CCSD reference follows the sector: closed shell (N_up == N_dn) uses UHF + UCCSD, open shell uses ROHF + CCSD, since UHF orbitals are spin-polarized and cannot share the LUCJ's single orbital rotation. `solve_reference` raises when nothing converges; no HF or MP2 value is ever used.

## Sampling

- `shots` (200000): samples per batch; the total is `shots * n_batches`.
- `n_batches` (1): independent runs; batch `i` uses seed `seed + i` and the full `shots`. All batches are pooled before recovery. Each batch is one process on one thread, so set `n_batches` to the core count: fewer leaves cores idle, more run in waves and rebuild the circuit per wave. A dead process is resampled in the parent with a warning.
- `seed` (42): batch `i` uses `seed + i`. Samples are reproducible for a fixed circuit, but the circuit is not bit-stable across runs (LAPACK-level differences reach the CC amplitudes and change the LUCJ parameters), so runs are statistically equivalent rather than bit-identical. Bit-for-bit needs `OMP_NUM_THREADS=1` from process start; note that `sqd_main` takes OpenMP from `PBS_NUM_PPN`.
- `bond_dim` (64): MPS bond dimension. Truncation leaks particle number; the leaked shots are repaired into the sector and counted in the log, but the truncation error remains, so converge the energy in `bond_dim`.

## Configuration recovery

- `score_iters` (10): recovery rounds. Sampling happens once; the pooled in-sector space is diagonalized first and its occupations bias the repairs.
- `score_tol` (1e-3): stop early when the energy changes less than this; the paper runs a fixed ten rounds.

Robledo-Moreno et al. (arXiv:2405.05068). In-sector determinants are deduplicated, while every bad shot is repaired once. A repaired shot loses `|delta|` electrons from, or gains them into, orbitals drawn without replacement with weight `|x_p - n_p|`; alpha and beta are independent, so every repair lands in (N_up, N_dn). Each round diagonalizes the recovered space, recomputes `n_p` from the eigenvector, and repeats; the lowest energy over the rounds is reported with its space.

## LUCJ circuit

- `n_reps` (1): LUCJ layers.

The circuit chain is `CCSD amplitudes -> LUCJ in the MO basis -> orbital rotation to the site basis -> Jordan-Wigner -> measurement`. Parameters come from the amplitudes with no optimization, so extra layers only cost runtime.

## ext-SQD expansion

Barison, Robledo Moreno and Motta (arXiv:2411.00468), one pass: diagonalize the SQD space, drop `|c_k| < ext_sqd_coeff_tol`, add the same-sector excitations of the survivors, diagonalize once more. No iteration; the pruned tail is not re-added (it is numerous but carries little weight). The basis is orthonormal, so there is no overlap matrix. Excitations come from each configuration's own occupied and empty orbitals; the paper's HF definition is less accurate on these recovered spaces.

- `ext_sqd` (false): enable the expansion after the plain SQD projection.
- `ext_sqd_coeff_tol` (1e-3): the paper's value; raising it shrinks the space at the cost of accuracy.
- `ext_sqd_order` (2): 1 = singles, 2 = singles + doubles, 3/4 add triples/quadruples at steep cost.

## Reusing saved samples

- `sample_file` (empty): when empty, the pooled raw shots are saved next to the log as `<log stem>_samples.npz` (for `results/sqd_lucj.log` that is `results/sqd_lucj_samples.npz`); a path loads samples instead, skips HF/CCSD and sampling, and reruns recovery, the SQD projection and ext-SQD with the current settings. The samples must belong to the same model, holes and sector.

```bash
python sqd_main.py input.json --ext-sqd-coeff-tol 0.005
python sqd_main.py input.json --sample-file results/sqd_lucj_samples.npz --ext-sqd-coeff-tol 0.005 --log-file results/scan_tol5e3.log
```

The second command reruns stages 4-5 only, so `score_iters`, `score_tol`, `seed` and the ext-SQD threshold can be scanned without resampling. Repeated shots are kept in the file: recovery needs the multiplicities of the bad shots.

## Run output and CLI

- `log_file` (`results/sqd_lucj.log`): log path, relative to the working directory; missing parent directories are created. Every line is `timestamp | elapsed | message`, with the elapsed time counted from process start.

```bash
python sqd_main.py input.json --shots 20000
python sqd_main.py input.json --ext-sqd
python sqd_main.py input.json --log-file results/run5.log
```
