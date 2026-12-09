# input.json parameters

`python sqd_main.py` requires `input.json` in the working directory (pass another file as the first argument to use it instead) and exits if it is missing. The file is strict JSON; CLI options override it, and parentheses give the default used when a key is omitted. Energies are in eV.

## Model and particle sector

- `hamiltonian` (`Hamitonian.py`): module defining `N_ORB` and `build_hamiltonian`. `Hamitonian_1x2.py` is the 24-orbital 1x2 cluster.
- `holes` (5): total holes, 0..2*N_ORB (0..26 for 13 orbitals).
- `n_up`, `n_dn` (null): spin-up / spin-down holes. Both null: `n_dn = holes // 2`, `n_up = holes - n_dn`. One given: the other is `holes` minus it. Both given: they must sum to `holes` and lie in 0..N_ORB.

The HF/CCSD reference follows the sector: closed shell (N_up == N_dn) uses UHF + UCCSD, open shell uses ROHF + CCSD. With `seeded_reference` the reference is instead UHF started from the `seed_alpha`/`seed_beta` determinant pattern (broken symmetry) plus UCCSD, and the LUCJ circuit rotates the two spins independently, which ffsim supports. `solve_reference` raises when nothing converges; no HF or MP2 value is ever used.

## Seeded broken-symmetry reference

- `seeded_reference` (false): turn the seeded reference on. Off, the sector rule above applies and `seed_alpha`/`seed_beta` are ignored; on, both seed lists are required and must match the sector.
- `seed_alpha`, `seed_beta` (empty): hole sites occupied by alpha and beta in the initial determinant, as orbital indices of the model. With `seeded_reference` on they switch the reference to seeded UHF + UCCSD and make the circuit apply one orbital rotation per spin. Both must match the sector (`len(seed_alpha) == n_up`, `len(seed_beta) == n_dn`); each list must hold distinct indices in `0..N_ORB-1`, while an index may repeat between the two lists (a doubly occupied site).

```text
13 orbitals, (3,2):  "seed_alpha": [0, 1, 10]         "seed_beta": [2, 3]
24 orbitals, (5,5):  "seed_alpha": [0, 1, 2, 3, 13]   "seed_beta": [4, 5, 6, 7, 20]
```

The 13-orbital default is a representative of the `d8L - d8` class (label (2,2,1,0,0)), which carries 40.1% of the exact weight: two d holes per Ni plus one upper-layer ligand hole. `pattern.py` picks the dominant class and the determinant with the largest amplitude inside it; the specific ligand site and the layer orientation are symmetry choices, and every member of the class converges to the same reference.

The pattern only picks the SCF basin: it is a determinant guess, not the ansatz. On the 13-orbital model it lowers the reference from 5.478 to 4.307 eV and the SQD result from 5.36 to 4.12 eV at 1M shots.

## Sampling

- `shots` (200000): samples per batch; the total is `shots * n_batches`.
- `n_batches` (1): independent runs; batch `i` uses seed `seed + i` and the full `shots`. All batches are pooled before the projection. Each batch is one process on one thread, so set `n_batches` to the core count: fewer leaves cores idle, more run in waves and rebuild the circuit per wave. A dead process is resampled in the parent with a warning.
- `seed` (42): batch `i` uses `seed + i`. Samples are reproducible for a fixed circuit, but the circuit is not bit-stable across runs (LAPACK-level differences reach the CC amplitudes and change the LUCJ parameters), so runs are statistically equivalent rather than bit-identical. Bit-for-bit needs `OMP_NUM_THREADS=1` from process start; note that `sqd_main` takes OpenMP from `PBS_NUM_PPN`.
- `bond_dim` (64): MPS bond dimension. It caps every bond during the build, so the shots come from whatever that cap leaves; nothing checks it in advance. A truncated state is not a faithful sampler, and its shots can leave the sector, which is a truncation error rather than noise — those shots are reported as a warning and then post-selected away (or repaired, with `recovery`). Use `sampler: sector` when the shots have to come from the circuit itself.
- `sampler` (`mps`): how the circuit is sampled. `mps` runs Aer one process per batch with every bond capped at `bond_dim`. `sector` builds the exact statevector of the `(N_up, N_dn)` sector instead: nothing is truncated, every shot is drawn from the circuit distribution, and `bond_dim` is ignored. Its cost is linear in the sector dimension — `C(n_orb, N_up) * C(n_orb, N_dn)` complex128 amplitudes, i.e. 349 KiB at 13 orbitals / 5 holes and 26.9 GiB at 24 orbitals / 10 holes. ffsim's kernels are typed for complex128, so there is no single-precision path yet: 12 holes would need 270 GiB.

## Configuration recovery

- `recovery` (false): repair the out-of-sector shots and iterate. Off, those shots are post-selected away and only the in-sector determinants are diagonalized, which is what the simulator path wants: the LUCJ circuit conserves `(N_up, N_dn)`, so a faithful sample is already in the sector. Turn it on for noisy sampling (hardware or a loaded sample file).
- `score_iters` (10): recovery rounds; only used with `recovery` on.
- `score_tol` (1e-3): stop early when the energy changes less than this; the paper runs a fixed ten rounds.

Robledo-Moreno et al. (arXiv:2405.05068). In-sector determinants are deduplicated, while every bad shot is repaired once. A repaired shot loses `|delta|` electrons from, or gains them into, orbitals drawn without replacement with weight `|x_p - n_p|`; alpha and beta are independent, so every repair lands in (N_up, N_dn). Each round diagonalizes the recovered space, recomputes `n_p` from the eigenvector, and repeats; the lowest energy over the rounds is reported with its space. With `recovery` off the same in-sector deduplication and diagonalization happen once, and the log reports the kept fraction.

```bash
python sqd_main.py input.json --recovery --score-iters 10   # repair out-of-sector shots
python sqd_main.py input.json --no-recovery                 # post-select them away
```

## LUCJ circuit

- `n_reps` (1): LUCJ layers.

The circuit chain is `CCSD amplitudes -> LUCJ in the MO basis -> orbital rotation to the site basis -> Jordan-Wigner -> measurement`. Parameters come from the amplitudes with no optimization, so extra layers only cost runtime.

## ext-SQD expansion

Barison, Robledo Moreno and Motta (arXiv:2411.00468), one pass: diagonalize the SQD space, drop `|c_k| < ext_sqd_coeff_tol`, add the same-sector excitations of the survivors, diagonalize once more. No iteration; the pruned tail is not re-added (it is numerous but carries little weight). The basis is orthonormal, so there is no overlap matrix. Excitations come from each configuration's own occupied and empty orbitals; the paper's HF definition is less accurate on these recovered spaces.

- `ext_sqd` (false): enable the expansion after the plain SQD projection.
- `ext_sqd_coeff_tol` (1e-3): the paper's value; raising it shrinks the space at the cost of accuracy.
- `ext_sqd_order` (2): 1 = singles, 2 = singles + doubles, 3/4 add triples/quadruples at steep cost.

## Configuration analysis

Every run logs a `SQD configurations` block for the projected space, and with `ext_sqd` a second `ext-SQD configurations` block for the expanded space, so the two can be compared line by line:

- `space`: dimension of the determinant space.
- `amplitude`: largest `|c|` and how many configurations reach `|c| >= 0.1`, `0.01`, `0.001`.
- `weight`: configurations needed for 50/90/95/99/99.9% of `sum |c|^2`.
- `effective`: `1 / sum |c|^4`, the number of configurations the weight is effectively spread over.
- `leading 1/5`: the five largest configurations as the occupied `a:`/`b:` orbitals (holes), with `|c|` and share of the weight.

The same numbers come back in the run result as `sqd_configurations` and `ext_sqd_configurations`, including the leading occupations.

## Reusing saved samples

- `sample_file` (empty): when empty, the pooled raw shots are saved next to the log as `<log stem>_samples.npz` (for `results/sqd_lucj.log` that is `results/sqd_lucj_samples.npz`); a path loads samples instead, skips HF/CCSD and sampling, and reruns the projection (post-selection or `recovery`) and ext-SQD with the current settings. The samples must belong to the same model, holes and sector.

```bash
python sqd_main.py input.json --ext-sqd-coeff-tol 0.005
python sqd_main.py input.json --sample-file results/sqd_lucj_samples.npz --ext-sqd-coeff-tol 0.005 --log-file results/scan_tol5e3.log
```

The second command reruns stages 4-5 only, so `recovery`, `score_iters`, `score_tol`, `seed` and the ext-SQD threshold can be scanned without resampling. Repeated shots are kept in the file: recovery needs the multiplicities of the bad shots.

## Run output and CLI

- `log_file` (`results/sqd_lucj.log`): log path, relative to the working directory; missing parent directories are created. Every line is `timestamp | elapsed | message`, with the elapsed time counted from process start.

```bash
python sqd_main.py input.json --shots 20000
python sqd_main.py input.json --no-seeded-reference
python sqd_main.py input.json --ext-sqd
python sqd_main.py input.json --log-file results/run5.log
```
