# input.json parameters

`python sqd_main.py` reads `input.json` in the working directory and exits if it is missing. The file is strict JSON; no command-line options are accepted, and parentheses give the default used when a key is omitted. `pattern.py` reads `input.json` as well; `exact_solve.py` reads `exact_input.json` (separate input file, see below). Energies are in eV.

## Model and particle sector

- `hamiltonian` (`Hamitonian.py`): module defining `N_ORB` and `build_hamiltonian`. The current default is the 15-orbital (30-qubit) model with two outer apical O p_z orbitals.
- `pressure` (`0`): pressure in GPa; selects the parameter block in `parameter_file` and the DFT data file `Ni2O11_<pressure>GPa_ED.dat`.
- `one_body` (`reduced_dft`): non-interacting one-body terms; `reduced_dft` reads the parameters from `parameter_file`, `full_dft` reads the full DFT one-body matrix from `dft_dir`.
- `dft_dir` (`DFT_data`): directory holding the `Ni2O11_<pressure>GPa_ED.dat` files used when `one_body` is `full_dft`.
- `parameter_file` (`parameters.txt`): pressure-block parameter file used when `one_body` is `reduced_dft`.

`Hamitonian.py` itself holds only the built-in physical constants (Coulomb/Kanamori parameters, `DELTA`, orbital geometry); all model settings come from the input file above.
- `holes` (5): total holes, 0..2*N_ORB (0..30 for 15 orbitals).
- `n_up`, `n_dn` (null): spin-up / spin-down holes. Both null: `n_dn = holes // 2`, `n_up = holes - n_dn`. One given: the other is `holes` minus it. Both given: they must sum to `holes` and lie in 0..N_ORB.

The HF/CCSD reference follows the sector: closed shell (N_up == N_dn) uses UHF + UCCSD, open shell uses ROHF + CCSD. With `seeded_reference` the reference is instead UHF started from the `seed_alpha`/`seed_beta` determinant pattern (broken symmetry) plus UCCSD, and the LUCJ circuit rotates the two spins independently, which ffsim supports. `solve_reference` raises when nothing converges; no HF or MP2 value is ever used.

## Seeded broken-symmetry reference

- `seeded_reference` (false): turn the seeded reference on. Off, the sector rule above applies and `seed_alpha`/`seed_beta` are ignored; on, both seed lists are required and must match the sector.
- `seed_alpha`, `seed_beta` (empty): hole sites occupied by alpha and beta in the initial determinant, as orbital indices of the model. With `seeded_reference` on they switch the reference to seeded UHF + UCCSD and make the circuit apply one orbital rotation per spin. Both must match the sector (`len(seed_alpha) == n_up`, `len(seed_beta) == n_dn`); each list must hold distinct indices in `0..N_ORB-1`, while an index may repeat between the two lists (a doubly occupied site).

```text
15 orbitals, (3,2):  "seed_alpha": [0, 1, 11]        "seed_beta": [2, 3]
```

The 15-orbital default is a representative of the `O0-d8L-O0-d8-O0` class (label (2,2,1,0,0,0,0)), which together with its layer mirror carries about 43% of the exact weight: two d holes per Ni plus one planar ligand hole. `pattern.py` picks the dominant class and the determinant with the largest amplitude inside it; the specific ligand site and the layer orientation are symmetry choices, and every member of the class converges to the same reference.

The pattern only picks the SCF basin: it is a determinant guess, not the ansatz.

## Sampling

- `shots` (200000): samples per batch; the total is `shots * n_batches`.
- `n_batches` (1): independent runs; batch `i` uses seed `seed + i` and the full `shots`. All batches are pooled before the projection. Each batch is one process on one thread, so set `n_batches` to the core count: fewer leaves cores idle, more run in waves and rebuild the circuit per wave. A dead process is resampled in the parent with a warning.
- `seed` (42): batch `i` uses `seed + i`. Samples are reproducible for a fixed circuit, but the circuit is not bit-stable across runs (LAPACK-level differences reach the CC amplitudes and change the LUCJ parameters), so runs are statistically equivalent rather than bit-identical. Bit-for-bit needs `OMP_NUM_THREADS=1` from process start; note that `sqd_main` takes OpenMP from `PBS_NUM_PPN`.
- `bond_dim` (64): MPS bond dimension. It caps every bond during the build, so the shots come from whatever that cap leaves; nothing checks it in advance. A truncated state is not a faithful sampler, and its shots can leave the sector, which is a truncation error rather than noise — those shots are reported as a warning and then post-selected away (or repaired, with `recovery`). Use `sampler: sector` when the shots have to come from the circuit itself.
- `sampler` (`mps`): how the circuit is sampled. `mps` runs Aer one process per batch with every bond capped at `bond_dim`. `sector` builds the exact statevector of the `(N_up, N_dn)` sector instead: nothing is truncated, every shot is drawn from the circuit distribution, and `bond_dim` is ignored. Its cost is linear in the sector dimension — `C(n_orb, N_up) * C(n_orb, N_dn)` complex128 amplitudes, i.e. 0.73 MiB at 15 orbitals / 5 holes and 26.9 GiB at 24 orbitals / 10 holes. ffsim's kernels are typed for complex128, so there is no single-precision path yet: 12 holes would need 270 GiB.

## Configuration recovery

- `recovery` (false): repair the out-of-sector shots and iterate. Off, those shots are post-selected away and only the in-sector determinants are diagonalized, which is what the simulator path wants: the LUCJ circuit conserves `(N_up, N_dn)`, so a faithful sample is already in the sector. Turn it on for noisy sampling (hardware or a loaded sample file).
- `score_iters` (10): recovery rounds; only used with `recovery` on.
- `score_tol` (1e-3): stop early when the energy changes less than this; the paper runs a fixed ten rounds.

Robledo-Moreno et al. (arXiv:2405.05068). In-sector determinants are deduplicated, while every bad shot is repaired once. A repaired shot loses `|delta|` electrons from, or gains them into, orbitals drawn without replacement with weight `|x_p - n_p|`; alpha and beta are independent, so every repair lands in (N_up, N_dn). Each round diagonalizes the recovered space, recomputes `n_p` from the eigenvector, and repeats; the lowest energy over the rounds is reported with its space. With `recovery` off the same in-sector deduplication and diagonalization happen once, and the log reports the kept fraction.

Set `recovery` to `true` in `input.json` to repair out-of-sector shots and iterate; `false` post-selects them away. The other parameters are changed the same way, by editing `input.json`.

## LUCJ circuit

- `n_reps` (1): LUCJ layers.

The circuit chain is `CCSD amplitudes -> LUCJ in the MO basis -> orbital rotation to the site basis -> Jordan-Wigner -> measurement`. Parameters come from the amplitudes with no optimization, so extra layers only cost runtime.

## ext-SQD expansion

Barison, Robledo Moreno and Motta (arXiv:2411.00468), one pass: diagonalize the SQD space, drop `|c_k| < ext_sqd_coeff_tol`, add the same-sector excitations of the survivors, diagonalize once more. No iteration; the pruned tail is not re-added (it is numerous but carries little weight). The basis is orthonormal, so there is no overlap matrix. Excitations come from each configuration's own occupied and empty orbitals; the paper's HF definition is less accurate on these recovered spaces.

- `ext_sqd` (false): enable the expansion after the plain SQD projection.
- `ext_sqd_coeff_tol` (1e-3): the paper's value; raising it shrinks the space at the cost of accuracy.
- `ext_sqd_order` (2): 1 = singles, 2 = singles + doubles, 3/4 add triples/quadruples at steep cost.

## Spin projection

Always on; there is no spin target to choose. The sampled determinants are completed to the smallest space closed under spin operations: every sampled spatial occupation pattern (how many holes each orbital holds) is filled in with all its spin assignments in the `(N_up, N_dn)` sector. Spin operators `S^+`, `S^-` never change that pattern, so `S^2` acts block by block on the patterns (each block is tiny) and the projected `H` commutes with `S^2` on the completed space. `H` is diagonalized inside every total-spin sector `S >= |Sz|` present there, giving one spin-pure state per `S`; a spin sector is only completed and reported when it already contains at least one spin-pure state expressible from the input determinants alone; a sector living only on added determinants is dropped and the log marks it `skipped (0 spin-pure states from input, not completed)`. The log prints the sampled determinant count and, per kept total-spin sector, the number of spin-pure states, how many of them already use only the input determinants and how many need added determinants, plus this spin-state table (`S`, `<S^2>`, state counts, energy) like the exact-diagonalization report, and the lowest state is the SQD ground state. The configuration table and reported energy use that spin-pure ground state. ext-SQD applies the same construction to its expanded space.

## Configuration analysis

Every run logs a `SQD configurations` block for the projected space, and with `ext_sqd` a second `ext-SQD configurations` block for the expanded space, so the two can be compared line by line:

- configuration table: same layered labels as the exact-diagonalization report (`O{外上}-上层 d^{10-h}L - O{内顶}-下层 d^{10-h}L - O{外下}`, label `(h↑,h↓,L↑,L↓,O内顶,O外上,O外下)`), with the top 15 configurations by weight, their weight, number of determinants in the space and their label.

The same numbers come back in the run result as `sqd_configurations` and `ext_sqd_configurations`, including the tabulated configuration classes.

## Reusing saved samples

- `sample_file` (empty): when empty, the pooled raw shots are saved next to the log as `<log stem>_samples.npz` (for `results/sqd_lucj.log` that is `results/sqd_lucj_samples.npz`); a path loads samples instead, skips HF/CCSD and sampling, and reruns the projection (post-selection or `recovery`) and ext-SQD with the current settings. The samples must belong to the same model, holes and sector.

Set `sample_file` in `input.json` to load saved shots instead of resampling: HF/CCSD and sampling are skipped and stages 4-6 are rerun with the current settings, so `recovery`, `score_iters`, `score_tol`, `seed` and the ext-SQD threshold can be scanned without resampling. Repeated shots are kept in the file: recovery needs the multiplicities of the bad shots.

## Run output

- `log_file` (`results/sqd_lucj.log`): log path, relative to the working directory; missing parent directories are created. Every line is `timestamp | elapsed | message`, with the elapsed time counted from process start.
- Run with `python sqd_main.py`; command-line options are rejected.

## Exact diagonalization input (`exact_input.json`)

`exact_solve.py` takes no command-line arguments and reads `exact_input.json` in the working directory; `pattern.py` reads `input.json` (it shares the SQD model/sector settings). The model keys (`hamiltonian`, `pressure`, `one_body`, `dft_dir`, `parameter_file`) control the Hamiltonian; `holes` selects the hole count.

- `hamiltonian` (`Hamitonian.py`): module defining `N_ORB` and `build_hamiltonian`.
- `pressure` (`0`): pressure in GPa; selects the block in `parameter_file` and the DFT file `Ni2O11_<pressure>GPa_ED.dat`.
- `one_body` (`reduced_dft`): `reduced_dft` or `full_dft`.
- `dft_dir` (`DFT_data`): directory holding the DFT one-body files.
- `parameter_file` (`parameters.txt`): pressure-block parameter file.
- `holes` (`5`): number of holes to diagonalize.

`exact_solve.py` always runs the full calculation: all Sz sectors, the spin-state table and the layered configuration table, then saves `results/exact_<holes>h_<pressure>GPa.txt` (`results_DFT/...` for `full_dft`).

```bash
python exact_solve.py
```
