# input.json parameters

Run with `python sqd_main.py`. **input.json is required**: the program reads it from the working directory by default and exits if it is missing. Pass another file as the first argument to use it instead. The file is strict JSON with no comments. CLI options override the file, and values in parentheses are the built-in defaults used when a key is omitted. Energies are in eV. The run log is written to `log_file`.

## Model and particle sector

- `hamiltonian` (default `Hamitonian.py`): path of the Hamiltonian module; it must define `N_ORB` and `build_hamiltonian`. Use `Hamitonian_1x2.py` for the 24-orbital 1x2 cluster.
- `reference` (default `uhf`): `uhf` solves UHF and then UCCSD; `rhf` solves RHF/ROHF + CCSD and retries with UHF + UCCSD if the restricted attempts fail. Both references try a ladder of initial guesses/level shifts/damping inside one `solve_reference` call, and raise if nothing converges: no HF or MP2 value is ever used as the reference.
- `holes` (default 5): total number of holes, 0..2*N_ORB of the selected Hamiltonian (0..26 for the default 13-orbital model).
- `n_up` (default null): number of spin-up holes; derived when null.
- `n_dn` (default null): number of spin-down holes; derived when null.

If both are null, `n_dn = holes // 2` and `n_up = holes - n_dn`. If only one is given, the other is `holes - that value`. If both are given, they must sum to `holes`, and each must be between 0 and `N_ORB` of the selected Hamiltonian.

## Aer MPS sampling and batches

- `shots` (default 200000): samples drawn per batch, at least 1. The total number of samples is `shots * n_batches`.
- `n_batches` (default 1): number of independent sampling runs, at least 1. Batch `i` uses seed `seed + i` and the full `shots` budget. The determinants of all batches are merged, and the reported SQD energy is the projection onto this union subspace. `n_batches` is also the number of sampling processes, and each process is pinned to one thread: one batch takes exactly one core, so set `n_batches` to the core count (for example `--n-batches 32` on a 32-core allocation). Fewer batches leave the remaining cores idle; more batches run in waves, and every wave rebuilds the circuit. Sharing one built MPS between processes is not used, because Aer does not reproduce the sampled distribution after `set_matrix_product_state`. If a process dies, that batch is sampled in the main process instead and a warning is logged.
- `seed` (default 42): base seed for sampling; batch `i` uses `seed + i`. A fixed circuit, seed and thread count reproduce the same samples, but the circuit is not bit-stable between runs: UHF/UCCSD reaches amplitudes that differ in the last bits under multithreaded LAPACK, and ffsim turns that into an equally valid but differently parameterized LUCJ, so the gate count and the sampled set change. Runs are statistically equivalent, not bit-identical; compare them through `n_batches` and their spread instead of expecting a rerun to reproduce an energy exactly. Bit-for-bit reproducibility requires the whole process to start with `OMP_NUM_THREADS=1` (note that `sqd_main` sizes OpenMP from `PBS_NUM_PPN`, so this has to be arranged in the job script).
- `bond_dim` (default 64): maximum MPS bond dimension. Too small a value truncates the state and leaks particle number; the leaked samples are repaired into the target sector by configuration recovery (particles move from the least probable occupied spin-orbitals to the most probable empty ones), and the log reports how many were repaired. Recovery raises the usable subspace but does not remove the truncation error, so the bond dimension still has to be converged with respect to the energy.

## LUCJ circuit

- `n_reps` (default 1): number of LUCJ layers.

The circuit is HF + CCSD -> LUCJ, with parameters taken directly from the CCSD amplitudes. No parameter optimization is performed; more layers add runtime only.

## ext-SQD expansion

- `ext_sqd` (default false): enable CI-guided excitation subspace expansion after the plain SQD projection.
- `ext_sqd_iters` (default 5): maximum number of rounds, at least 1.
- `ext_sqd_seeds` (default 128): number of CI-heavy determinants used as seeds per round, at least 1.
- `ext_sqd_order` (default 2): maximum excitation order; 1 = singles, 2 = singles + doubles, 3/4 add triples/quadruples at rapidly growing cost.
- `ext_sqd_tol` (default 1e-5): stop when the energy change between rounds falls below this value.

## Run output

- `log_file` (default `results/sqd_lucj.log`): path of the run log. Relative paths are resolved from the working directory, and missing parent directories are created.

## Command-line overrides

```bash
python sqd_main.py input.json --shots 20000
python sqd_main.py input.json --ext-sqd
python sqd_main.py input.json --log-file results/run5.log
```
