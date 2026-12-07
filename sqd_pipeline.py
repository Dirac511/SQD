"""Driver: run the LUCJ + SQD stages in order and report results.

Stage 1  sqd_config    parameters, sector, model
Stage 2a sqd_ccsd      HF/CCSD reference for the two-body part
Stage 2b sqd_lucj      CCSD amplitudes -> LUCJ parameters -> circuit
Stage 4  sqd_sampling  Aer sampling, sector filter, SQD projection
Stage 5  sqd_optimize  ext-SQD expansion
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np

from sqd_ccsd import solve_reference
from sqd_config import (DEFAULT_HOLES, load_model, resolve_particle_sector,
                        validate_run_parameters)
from sqd_integrals import constant_term
from sqd_logging import log_section, log_value
from sqd_lucj import (build_lucj_circuit, lucj_parameter_count,
                      lucj_parameters_from_ccsd)
from sqd_optimize import expand_determinant_pool
from sqd_recovery import (configurations_in_sector, mean_occupation,
                          recover_configurations)
from sqd_sampling import (diagonalize_batches, flip_spin_bits,
                          lowest_eigenpair, prepare_circuit,
                          project_hamiltonian, sample_batch)

# pyscf and ffsim warn about their own internals; the run log reports only what
# the pipeline measures.
warnings.filterwarnings("ignore")


@dataclass
class SqdProjection:
    """SQD energies from independent sampling batches.

    ``all_samples_*`` is the projection onto the union of every batch, which
    is the reported subspace; ``best``/``mean``/``std`` describe the spread
    between the individual batches.
    """
    best_energy: float
    mean_energy: float
    std_energy: float
    batch_energies: np.ndarray
    batch_dimensions: np.ndarray
    all_samples_energy: float
    all_samples_dimension: int


def _log_model_and_sampling(model, holes, n_up, n_dn):
    """Describe the model, the sector, and the sampling strategy."""
    n_orb = model.n_orb
    log_section("Model and sampling")
    log_value("spatial orbitals", f"{n_orb} spatial / {2 * n_orb} spin")
    log_value("holes / sector", f"{holes} holes, (N_up,N_dn)=({n_up},{n_dn})")
    log_value("ansatz", "LUCJ from CCSD amplitudes, no optimization")
    if any(len(operators) >= 6 for operators, _ in model.terms):
        log_value("note", "3/4-body terms are included only in the SQD "
                          "projection")
    log_value("sampling path", "HF + CCSD -> LUCJ(JW) -> Aer")


def _prepare_state(model, n_up, n_dn, n_reps, reference):
    """Stage 2: fix the LUCJ parameters from the converged CCSD amplitudes."""
    n_orb = model.n_orb

    log_section("HF / CCSD")
    start = time.time()
    hf, ccsd = solve_reference(model, n_up, n_dn, reference=reference)
    state = lucj_parameters_from_ccsd(hf, ccsd, n_orb, n_reps)
    n_parameters = lucj_parameter_count(state, n_orb, n_reps)
    constant = constant_term(model.terms)
    log_value("energy constant", f"{constant:.6f} eV (included in SQD "
                                  "energies, excluded from HF/CCSD energies)")
    log_value("reference total", f"{constant + ccsd.e_tot:.6f} eV "
                                 "(constant included, comparable to SQD)")
    log_value("ansatz parameters", n_parameters)
    log_value("elapsed", f"{time.time() - start:.1f} s")
    return hf, state


def _sample_in_processes(prepared, n_orb, shots, seed, bond_dim, n_batches):
    """Sample the batches in parallel OS processes, one process per batch.

    Every process builds the circuit itself and samples one batch, because
    Aer's MPS build is single-threaded: this is the only way to use more than
    one core.  Each process runs one thread (``sqd_worker`` pins BLAS and
    OpenMP to it), so one batch occupies exactly one core; batches beyond the
    allocation run in waves.  Sharing one built MPS between processes is not
    used, since ``set_matrix_product_state`` does not reproduce the sampling
    distribution of a freshly built state on Aer 0.17.

    Returns one array of raw determinant masks per batch, in batch order, and
    the wall time of every batch; configuration recovery happens in the
    parent.
    """
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    from qiskit import qpy

    # One batch runs on exactly one core: one process, one thread.  The pool
    # is capped at the allocation, so more batches than cores run in waves;
    # fewer batches than cores leave the remaining cores idle on purpose.
    allocated = (os.environ.get("PBS_NUM_PPN")
                 or os.environ.get("NCPUS") or "")
    allocated = int(allocated) if allocated.isdigit() else 0
    allocated = allocated or os.cpu_count() or 1
    threads = 1
    if n_batches > allocated:
        log_value("warning", f"{n_batches} batches on {allocated} allocated "
                             "cores; one core per batch means they run in "
                             "waves, and every wave rebuilds the circuit")
    elif 1 < n_batches < allocated:
        log_value("note", f"{n_batches} batches use one core each, so "
                          f"{allocated - n_batches} of the {allocated} "
                          "allocated cores stay idle")
    log_value("parallel sampling" if n_batches > 1 else "sampling",
              f"{n_batches} process{'es' if n_batches > 1 else ''}, "
              "1 thread each")
    workdir = tempfile.mkdtemp(prefix="sqd_batches_")
    circuit_path = os.path.join(workdir, "circuit.qpy")
    with open(circuit_path, "wb") as handle:
        qpy.dump(prepared, handle)
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "sqd_worker.py")

    def launch(index):
        output = os.path.join(workdir, f"batch_{index}.npz")
        error = os.path.join(workdir, f"batch_{index}.log")
        command = [sys.executable, worker, circuit_path, output,
                   "--n-orb", str(n_orb), "--shots", str(shots),
                   "--seed", str(seed + index), "--bond-dim", str(bond_dim),
                   "--threads", str(threads)]
        handle = open(error, "wb")
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                   stderr=handle)
        return {"index": index, "output": output, "error": error,
                "process": process, "handle": handle,
                "started": time.time()}

    pending = list(range(n_batches))
    active = []
    finished = {}
    try:
        while pending or active:
            while pending and len(active) < allocated:
                active.append(launch(pending.pop(0)))
            for item in list(active):
                if item["process"].poll() is None:
                    continue
                item["handle"].close()
                active.remove(item)
                if item["process"].returncode != 0:
                    log_value(
                        "warning",
                        f"batch {item['index'] + 1} process failed (exit "
                        f"{item['process'].returncode}); sampling it in the "
                        "main process instead")
                else:
                    finished[item["index"]] = (item["output"],
                                               time.time() - item["started"])
            if pending or active:
                time.sleep(0.5)
    finally:
        for item in active:
            item["process"].kill()
            item["handle"].close()

    samples, durations = [], []
    for index in range(n_batches):
        if index in finished:
            output, duration = finished[index]
            with np.load(output) as data:
                samples.append(data["determinants"])
            durations.append(duration)
            continue
        batch_start = time.time()
        samples.append(sample_batch(prepared, n_orb, shots, seed + index,
                                    bond_dim=bond_dim, verbose=False,
                                    threads=threads))
        durations.append(time.time() - batch_start)
    shutil.rmtree(workdir, ignore_errors=True)
    return samples, durations


def _sample_batches(model, state, hf, n_up, n_dn, shots, seed, bond_dim,
                    n_batches):
    """Stage 4: sample the circuit once per batch, one process per batch.

    Every batch gets its own seed (``seed``, ``seed + 1``, ...) and the full
    ``shots`` budget, so batches are independent repetitions rather than
    random splits of a single sample set.  Each batch is sampled by its own
    single-threaded process, so a batch never uses more than one core; set
    ``n_batches`` to the number of allocated cores.
    """
    n_orb = model.n_orb
    start = time.time()
    circuit = build_lucj_circuit(state, hf.mo_coeff, n_orb, n_up, n_dn)
    prepared = prepare_circuit(circuit)
    samples, durations = _sample_in_processes(
        prepared, n_orb, shots, seed, bond_dim, n_batches)

    batches = []
    in_sector_total = 0
    total_samples = 0
    for index, sampled in enumerate(samples):
        count = len(sampled)
        in_sector = int(configurations_in_sector(
            sampled, n_orb, n_up, n_dn).sum())
        batches.append(recover_configurations(
            sampled, n_orb, n_up, n_dn, mean_occupation(sampled, n_orb)))
        in_sector_total += in_sector
        total_samples += count
        log_value(f"batch {index + 1}/{n_batches} samples",
                  f"{count} configurations / {len(np.unique(sampled))} "
                  f"unique, {100 * in_sector / count:.1f}% already in sector, "
                  f"{durations[index]:.0f} s")

    print(flush=True)
    log_value("in-sector",
              f"{100 * in_sector_total / total_samples:.1f}% "
              f"({in_sector_total} of {total_samples} samples already in "
              f"(N_up,N_dn)=({n_up},{n_dn}))")
    print(flush=True)
    log_value("configuration recovery",
              f"{total_samples - in_sector_total} of {total_samples} samples "
              f"repaired into (N_up,N_dn)=({n_up},{n_dn})")
    print(flush=True)
    if in_sector_total < 0.1 * total_samples:
        fraction = 100 * in_sector_total / total_samples
        log_value("note", f"only {fraction:.1f}% of samples were already in "
                          "the sector; the MPS is heavily truncated, so the "
                          "energy is not converged with respect to --bond-dim")
    log_value("samples", f"{total_samples} samples in {n_batches} "
                         f"{'batch' if n_batches == 1 else 'batches'}, "
                         f"{time.time() - start:.1f} s")
    return batches, total_samples - in_sector_total, total_samples


def _project_samples(model, batch_determinants):
    """Stage 4: project H onto each batch and onto the union of all samples."""
    log_section("SQD projection")
    start = time.time()
    batch_energies, batch_dimensions = diagonalize_batches(
        model, batch_determinants)

    # The union of all batches is the actual SQD subspace; the per-batch
    # energies only show the spread between independent sampling runs.
    if len(batch_determinants) == 1:
        union_energy = float(batch_energies[0])
        union_dimension = int(batch_dimensions[0])
    else:
        determinants = np.concatenate(batch_determinants)
        hamiltonian = project_hamiltonian(model, determinants)
        union_energy, _ = lowest_eigenpair(hamiltonian)
        union_dimension = int(hamiltonian.shape[0])
    log_value("union subspace", f"dim={union_dimension:,}, "
                                f"E={union_energy:.8f} eV")

    best_energy = float(batch_energies.min())
    mean_energy = float(batch_energies.mean())
    std_energy = float(batch_energies.std())
    log_value("elapsed", f"{time.time() - start:.1f} s")

    return SqdProjection(
        best_energy=best_energy,
        mean_energy=mean_energy,
        std_energy=std_energy,
        batch_energies=batch_energies,
        batch_dimensions=batch_dimensions,
        all_samples_energy=union_energy,
        all_samples_dimension=union_dimension,
    )


def _run_ext_sqd(model, determinants, max_rounds, n_seed_determinants,
                 max_excitation_order, energy_tolerance):
    """Stage 5: ext-SQD expansion; returns (energy, dimension, history)."""
    log_section("ext-SQD expansion")
    log_value("config", f"max {max_rounds} rounds, "
                        f"{n_seed_determinants} CI seeds, "
                        f"order {max_excitation_order}")
    start = time.time()
    determinant_pool, energy, round_history = expand_determinant_pool(
        model, determinants, max_rounds=max_rounds,
        n_seed_determinants=n_seed_determinants,
        max_excitation_order=max_excitation_order,
        energy_tolerance=energy_tolerance)
    energy = float(energy)
    log_value("ext-SQD result",
              f"dim={len(determinant_pool):,}, E={energy:.8f} eV")
    log_value("elapsed", f"{time.time() - start:.1f} s")
    return energy, int(len(determinant_pool)), round_history


def run_sqd(holes=DEFAULT_HOLES, *, shots=200000, n_batches=1,
            seed=42,
            n_reps=1, bond_dim=64, n_up=None, n_dn=None,
            ext_sqd=False, ext_sqd_iters=5, ext_sqd_seeds=128,
            ext_sqd_order=2, ext_sqd_tol=1e-5,
            hamiltonian="Hamitonian.py", reference="uhf"):
    """Run the full LUCJ + SQD workflow and return a flat result dict.

    Energies include the model constant.  ``sqd_energy`` is the best energy
    found (the union-subspace projection, or ext-SQD when that is lower);
    ``all_samples_energy`` is always the plain union projection;
    ``sqd_best``/``sqd_mean``/``sqd_std`` describe the spread between the
    independent sampling batches, and ``ext_sqd_*`` describe the expansion.
    """
    start_time = time.time()

    validate_run_parameters(
        shots=shots, n_batches=n_batches,
        reference=reference,
        ext_sqd=ext_sqd, ext_sqd_iters=ext_sqd_iters,
        ext_sqd_seeds=ext_sqd_seeds, ext_sqd_order=ext_sqd_order)

    model = load_model(hamiltonian)
    n_up, n_dn = resolve_particle_sector(holes, model.n_orb, n_up, n_dn)
    spin_flipped = n_up < n_dn
    sampling_up, sampling_dn = ((n_dn, n_up) if spin_flipped
                                else (n_up, n_dn))
    _log_model_and_sampling(model, holes, n_up, n_dn)
    if spin_flipped:
        log_value("sector note", f"sampling in ({sampling_up},{sampling_dn}) "
                                 f"and flipping samples to ({n_up},{n_dn})")

    hf, state = _prepare_state(model, sampling_up, sampling_dn, n_reps,
                               reference)
    batch_determinants, repaired, total_samples = _sample_batches(
        model, state, hf, sampling_up, sampling_dn, shots, seed, bond_dim,
        n_batches)
    if spin_flipped:
        batch_determinants = [flip_spin_bits(batch, model.n_orb)
                              for batch in batch_determinants]
    determinants = np.concatenate(batch_determinants)

    projection = _project_samples(model, batch_determinants)

    # ``all_samples_energy`` is always the plain projection onto the union of
    # the batches; ext-SQD, when enabled, only competes for ``sqd_energy``.
    ext_sqd_energy = None
    ext_sqd_dimension = None
    ext_sqd_history = []
    sqd_energy = projection.all_samples_energy
    if ext_sqd:
        ext_sqd_energy, ext_sqd_dimension, ext_sqd_history = _run_ext_sqd(
            model, determinants, ext_sqd_iters, ext_sqd_seeds,
            ext_sqd_order, ext_sqd_tol)
        sqd_energy = min(sqd_energy, ext_sqd_energy)

    return {
        "sampler": "aer_mps",
        "bond_dim": int(bond_dim),
        "n_holes": holes,
        "sector": [n_up, n_dn],
        "shots": int(total_samples),
        "repaired_shots": int(repaired),
        "n_batches": int(len(projection.batch_energies)),
        "unique_determinants": int(len(np.unique(determinants))),
        "sqd_energy": sqd_energy,
        "sqd_best": projection.best_energy,
        "sqd_mean": projection.mean_energy,
        "sqd_std": projection.std_energy,
        "all_samples_energy": projection.all_samples_energy,
        "all_samples_dim": projection.all_samples_dimension,
        "batch_energies": projection.batch_energies.tolist(),
        "batch_dims": projection.batch_dimensions.tolist(),
        "ext_sqd": bool(ext_sqd),
        "ext_sqd_iters": int(ext_sqd_iters),
        "ext_sqd_seeds": int(ext_sqd_seeds),
        "ext_sqd_order": int(ext_sqd_order),
        "ext_sqd_tol": float(ext_sqd_tol),
        "ext_sqd_energy": ext_sqd_energy,
        "ext_sqd_dim": ext_sqd_dimension,
        "ext_sqd_history": ext_sqd_history,
        "elapsed_s": time.time() - start_time,
    }
