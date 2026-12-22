"""Driver: run the LUCJ + SQD stages in order and report results.

Stage 1  sqd_config    parameters, sector, model
Stage 2a sqd_ccsd      HF/CCSD reference for the two-body part
Stage 2b sqd_lucj      CCSD amplitudes -> LUCJ parameters -> circuit
Stage 3  sqd_sampling  Aer MPS (one process per batch) or the exact sector
                       statevector (``sqd_sector``)
Stage 4  sqd_recovery  optional repair of the out-of-sector shots
Stage 5  sqd_optimize  ext-SQD expansion

Data shapes used below:

* a *shot* is one ``int64`` bitmask (bit ``2p`` alpha, ``2p+1`` beta);
* a *space* is a sorted array of unique bitmasks, one row per determinant;
* a *projected energy* is ``<psi|H|psi>`` over that space, with the model
  constant already included, so it is directly comparable to the run log.
"""
import os
import subprocess
import time
import warnings
from typing import BinaryIO, NamedTuple

import numpy as np

from model import load_model
from sqd_analysis import log_configuration_analysis
from sqd_ccsd import reference_method, solve_reference
from sqd_config import (DEFAULT_HOLES, default_sample_file,
                        resolve_particle_sector, validate_run_parameters)
from sqd_integrals import constant_term
from sqd_logging import log_section, log_value
from sqd_lucj import (build_lucj_circuit, lucj_parameter_count,
                      lucj_parameters_from_ccsd)
from sqd_optimize import expand_determinant_pool
from sqd_recovery import (configurations_in_sector, defect_counts,
                          occupation_from_state, repaired_configurations)
from sqd_sampling import (flip_spin_bits, lowest_eigenpair,
                          prepare_circuit, project_hamiltonian, sample_batch)

# pyscf and ffsim warn about their own internals; the run log reports only what
# the pipeline measures.
warnings.filterwarnings("ignore")


def _log_model_and_sampling(model, holes, n_up, n_dn, n_reps, bond_dim,
                            loaded_from=None, seed_pattern=None,
                            sampler="mps"):
    """Describe the model, the sector, and how the samples are produced."""
    n_orb = model.n_orb
    log_section("Model and sampling")
    log_value("spatial orbitals", f"{n_orb} spatial / {2 * n_orb} spin")
    log_value("holes / sector", f"{holes} holes, (N_up,N_dn)=({n_up},{n_dn})")
    if loaded_from:
        log_value("samples source", f"{loaded_from} (sampling skipped)")
    else:
        method = reference_method(n_up, n_dn, seed_pattern)
        log_value("ansatz", f"LUCJ, {n_reps} layer{'s' if n_reps > 1 else ''}, "
                            f"parameters from the {method} amplitudes, "
                            "not optimized")
        if seed_pattern is not None:
            up_sites, down_sites = seed_pattern
            log_value("seed pattern", "alpha "
                      f"{','.join(str(site) for site in up_sites)} / beta "
                      f"{','.join(str(site) for site in down_sites)}")
        destination = ("exact sector statevector (nothing truncated)"
                       if sampler == "sector"
                       else f"Aer MPS (bond dim {bond_dim}, truncated when "
                            "the cap binds)")
        log_value("sampling path", f"{method} -> LUCJ circuit in the MO basis "
                                   "-> orbital rotation to the site basis -> "
                                   f"{destination}")
    if any(len(operators) >= 6 for operators, _ in model.terms):
        log_value("note", "3/4-body terms are included only in the SQD "
                          "projection")


def _prepare_state(model, n_up, n_dn, n_reps, seed_pattern=None):
    """Stage 2: fix the LUCJ parameters from the converged CCSD amplitudes."""
    n_orb = model.n_orb

    log_section("HF / CCSD")
    start = time.time()
    hf, ccsd = solve_reference(model, n_up, n_dn, seed_pattern=seed_pattern)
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


def _allocated_cores():
    """Cores this process may use: the PBS/NCPUS allocation, else the node."""
    allocated = (os.environ.get("PBS_NUM_PPN")
                 or os.environ.get("NCPUS") or "")
    allocated = int(allocated) if allocated.isdigit() else 0
    return allocated or os.cpu_count() or 1


def _log_parallelism(n_batches, allocated):
    """Describe the process layout and flag batches that waste cores."""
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


class _BatchJob(NamedTuple):
    """One running sampling process and the file it will write."""

    index: int
    output: str
    process: subprocess.Popen
    handle: BinaryIO
    started_at: float


def _start_batch(workdir, circuit_path, index, shots, seed, bond_dim):
    """Start one batch in its own process."""
    import sys

    output = os.path.join(workdir, f"batch_{index}.npz")
    error = os.path.join(workdir, f"batch_{index}.log")
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "sqd_worker.py")
    command = [sys.executable, worker, circuit_path, output,
               "--shots", str(shots), "--seed", str(seed + index),
               "--bond-dim", str(bond_dim), "--threads", "1"]
    handle = open(error, "wb")
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                               stderr=handle)
    return _BatchJob(index, output, process, handle, time.time())


def _run_batches(workdir, circuit_path, shots, seed, bond_dim, n_batches,
                 allocated):
    """Run every batch, keeping at most ``allocated`` processes alive.

    Returns ``{index: (output path, wall time)}`` for the batches whose
    process exited cleanly; a failed batch is simply absent and the caller
    resamples it in-process.
    """
    pending = list(range(n_batches))
    active = []
    finished = {}
    try:
        while pending or active:
            while pending and len(active) < allocated:
                active.append(_start_batch(workdir, circuit_path,
                                           pending.pop(0), shots, seed,
                                           bond_dim))
            for job in list(active):
                if job.process.poll() is None:
                    continue
                job.handle.close()
                active.remove(job)
                if job.process.returncode != 0:
                    log_value(
                        "warning",
                        f"batch {job.index + 1} process failed (exit "
                        f"{job.process.returncode}); sampling it in the "
                        "main process instead")
                else:
                    finished[job.index] = (job.output,
                                           time.time() - job.started_at)
            if pending or active:
                time.sleep(0.5)
    finally:
        # Whatever happens above, never leave a worker running.
        for job in active:
            job.process.kill()
            job.handle.close()
    return finished


def _sample_in_processes(prepared, shots, seed, bond_dim, n_batches):
    """Sample the batches in parallel OS processes, one per batch.

    Aer's MPS build is single-threaded, so each process rebuilds the circuit
    and samples its batch: one batch per core, extra batches in waves. A built
    MPS cannot be shared, because Aer 0.17 does not reproduce the distribution
    after ``set_matrix_product_state``. Returns the raw determinants of every
    batch in order and their wall times; the projection happens in the parent.
    """
    import shutil
    import tempfile

    from qiskit import qpy

    allocated = _allocated_cores()
    _log_parallelism(n_batches, allocated)
    workdir = tempfile.mkdtemp(prefix="sqd_batches_")
    try:
        circuit_path = os.path.join(workdir, "circuit.qpy")
        with open(circuit_path, "wb") as handle:
            qpy.dump(prepared, handle)
        finished = _run_batches(workdir, circuit_path, shots, seed, bond_dim,
                                n_batches, allocated)

        samples, durations = [], []
        for index in range(n_batches):
            if index in finished:
                output, duration = finished[index]
                with np.load(output) as data:
                    samples.append(data["determinants"])
                durations.append(duration)
                continue
            # The batch process failed: sample it here, at the same seed.
            batch_start = time.time()
            samples.append(sample_batch(prepared, shots, seed + index,
                                        bond_dim=bond_dim, verbose=False,
                                        threads=1))
            durations.append(time.time() - batch_start)
        return samples, durations
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _ground_occupation(model, space, n_orb):
    """Ground-state energy, 1-RDM diagonal and eigenvector of one space."""
    energy, vector = lowest_eigenpair(project_hamiltonian(model, space))
    return energy, occupation_from_state(space, vector, n_orb), vector


def _recover_space(model, samples, n_orb, n_up, n_dn, iterations, tolerance,
                   seed):
    """Self-consistent recovery: repair, diagonalize, update the occupations.

    ``samples`` are the pooled shots, repetitions included. In-sector
    determinants are deduplicated; each bad shot is repaired once, so a
    frequently sampled error yields proportionally more candidate repairs,
    even though the repaired space is deduplicated in the end. The in-sector
    space gives the first occupation estimate; each round repairs the bad
    shots with it, diagonalizes, and recomputes the estimate from the new
    eigenvector. Returns the lowest-energy space over the rounds, its
    energy, and its eigenvector.
    """
    in_sector = configurations_in_sector(samples, n_orb, n_up, n_dn)
    in_sector_space = np.unique(samples[in_sector])
    bad_shots = samples[~in_sector]
    if bad_shots.size == 0:
        energy, vector = lowest_eigenpair(
            project_hamiltonian(model, in_sector_space))
        log_value("recovery", f"on: all {samples.size} samples already in "
                              f"sector ({in_sector_space.size:,} unique), "
                              "nothing to repair")
        return in_sector_space, energy, vector

    counts = defect_counts(bad_shots, n_orb, n_up, n_dn)
    largest = max(counts, key=counts.get)
    log_value("recovery",
              f"{samples.size} samples: {int(in_sector.sum())} in sector "
              f"({in_sector_space.size} unique), {bad_shots.size} bad shots "
              "repaired once")
    log_value("defect classes",
              f"{len(counts)} classes (largest {largest} with "
              f"{counts[largest]} samples)")

    # Start from the in-sector projection: its 1-RDM biases the first repairs.
    if in_sector_space.size:
        energy, occupation, vector = _ground_occupation(model, in_sector_space,
                                                        n_orb)
        log_value("in-sector seed", f"dim={in_sector_space.size:,}, "
                                    f"E={energy:.8f} eV")
        best_space, best_energy, best_vector = in_sector_space, energy, vector
    else:
        # Every shot was outside the sector: no data to seed the occupation.
        occupation = np.full(2 * n_orb, 0.5)
        best_space, best_energy = in_sector_space, np.inf
        best_vector = np.zeros(0)

    rng = np.random.default_rng(seed)
    previous_energy = None
    previous_occupation = occupation
    for iteration in range(iterations):
        repaired = repaired_configurations(bad_shots, n_orb, n_up, n_dn,
                                           occupation, rng)
        space = np.union1d(in_sector_space, repaired)
        energy, occupation, vector = _ground_occupation(model, space, n_orb)
        if energy < best_energy:
            best_space, best_energy, best_vector = space, energy, vector
        change = np.max(np.abs(occupation - previous_occupation))
        log_value(f"recovery iteration {iteration + 1}/{iterations}",
                  f"dim={len(space):>7}, E={energy:.8f} eV, "
                  f"|dn|={change:.4f}")
        previous_occupation = occupation
        if (previous_energy is not None
                and abs(energy - previous_energy) < tolerance):
            break
        previous_energy = energy
    return best_space, best_energy, best_vector


def _space_from_samples(model, samples, n_up, n_dn, iterations,
                        tolerance, recovery, seed):
    """Projection space: repair the bad shots, or post-select them away.

    Off, the out-of-sector shots are simply dropped: the LUCJ circuit
    conserves (N_up, N_dn), so a faithful sample is already in the sector.
    """
    n_orb = model.n_orb
    if recovery:
        return _recover_space(model, samples, n_orb, n_up, n_dn, iterations,
                              tolerance, seed)
    in_sector = configurations_in_sector(samples, n_orb, n_up, n_dn)
    space = np.unique(samples[in_sector])
    energy, vector = lowest_eigenpair(project_hamiltonian(model, space))
    log_value("recovery", "off: post-selection keeps "
                          f"{100 * in_sector.mean():.1f}% of the samples "
                          f"({space.size:,} unique)")
    return space, energy, vector


class _Projection(NamedTuple):
    """Stage-4 result: the space, its eigenvector, and the shot accounting."""

    space: np.ndarray
    energy: float
    amplitudes: np.ndarray
    repaired_shots: int
    total_shots: int


def _warn_out_of_sector(total_samples, in_sector_total, n_up, n_dn, bond_dim,
                        recovery=False):
    """Report shots that left the sector; they are post-selected or repaired.

    The circuit conserves both spin counts exactly, so a nonzero count means
    the MPS is truncating at ``bond_dim``, and those shots are artefacts
    rather than samples of the circuit.  The run keeps going: post-selection
    drops them, or ``recovery`` repairs them.  Nothing here stops the run.
    """
    if in_sector_total == total_samples:
        return
    fate = "repaired" if recovery else "dropped"
    log_value("warning",
              f"{total_samples - in_sector_total} of {total_samples} shots "
              f"left the ({n_up},{n_dn}) sector at bond_dim={bond_dim}: the "
              "MPS is truncating there, so those shots are not samples of the "
              f"circuit and are {fate}")


def _log_batch_samples(samples, durations, n_orb, n_up, n_dn):
    """Log every batch and the pooled in-sector fraction.

    Returns ``(total shots, shots already in the sector)``.
    """
    in_sector_total = 0
    total_samples = 0
    for index, sampled in enumerate(samples):
        count = len(sampled)
        in_sector = int(configurations_in_sector(
            sampled, n_orb, n_up, n_dn).sum())
        in_sector_total += in_sector
        total_samples += count
        log_value(f"batch {index + 1}/{len(samples)} samples",
                  f"{count} configurations / {len(np.unique(sampled))} "
                  f"unique, {100 * in_sector / count:.1f}% already in sector, "
                  f"{durations[index]:.0f} s")

    fraction = 100 * in_sector_total / total_samples
    print(flush=True)
    log_value("in-sector",
              f"{fraction:.1f}% ({in_sector_total} of {total_samples} "
              f"samples already in (N_up,N_dn)=({n_up},{n_dn}))")
    print(flush=True)
    if in_sector_total < 0.1 * total_samples:
        log_value("note", f"only {fraction:.1f}% of samples were already in "
                          "the sector; the MPS is heavily truncated, so the "
                          "energy is not converged with respect to --bond-dim")
    return total_samples, in_sector_total


def _sample_sector(lucj_op, hf, n_orb, n_up, n_dn, shots, seed, n_batches):
    """Exact sampling: build the sector statevector once, draw every batch.

    Nothing is truncated, so the determinants are drawn from the circuit
    distribution itself.  The cost is linear in the sector dimension rather
    than cubic in a bond dimension, and one build serves all batches because
    they are independent draws from the same state.
    """
    from sqd_sector import (draw_determinants, sector_bytes,
                            sector_dimension, sector_statevector)

    dimension = sector_dimension(n_orb, n_up, n_dn)
    log_value("sector sampler", f"{dimension:,} determinants in "
                                f"({n_up},{n_dn}), "
                                f"{sector_bytes(n_orb, n_up, n_dn) / 2 ** 30:.2f} "
                                "GiB for the statevector")
    start = time.time()
    vector = sector_statevector(lucj_op, hf.mo_coeff, n_orb, n_up, n_dn)
    log_value("statevector", f"exact state built in {time.time() - start:.1f} s")

    samples, durations = [], []
    for index in range(n_batches):
        batch_start = time.time()
        samples.append(draw_determinants(vector, shots, seed + index,
                                         n_orb, n_up, n_dn))
        durations.append(time.time() - batch_start)
    del vector
    return samples, durations


def _sample_batches(model, state, hf, n_up, n_dn, shots, seed, bond_dim,
                    n_batches, score_iters=10, score_tol=1e-3,
                    recovery=True, sample_file=None, sampler="mps"):
    """Stages 3-4: sample once per batch, then project the pooled samples.

    Every batch gets its own seed (``seed``, ``seed + 1``, ...) and the full
    ``shots`` budget, so batches are independent repetitions rather than
    random splits. All batches are pooled into one array before the
    projection, and ``sample_file`` saves that array.

    ``sampler`` picks the representation: ``mps`` runs one Aer process per
    batch at ``bond_dim`` and samples whatever that cap leaves, ``sector``
    builds the exact sector statevector once and draws every batch from it.
    """
    n_orb = model.n_orb
    start = time.time()
    if sampler == "sector":
        samples, durations = _sample_sector(state, hf, n_orb, n_up, n_dn,
                                            shots, seed, n_batches)
    else:
        circuit = build_lucj_circuit(state, hf.mo_coeff, n_orb, n_up, n_dn)
        prepared = prepare_circuit(circuit)
        samples, durations = _sample_in_processes(prepared, shots, seed,
                                                  bond_dim, n_batches)
    total_samples, in_sector_total = _log_batch_samples(
        samples, durations, n_orb, n_up, n_dn)
    _warn_out_of_sector(total_samples, in_sector_total, n_up, n_dn, bond_dim,
                        recovery)

    pooled = np.concatenate(samples)
    if sample_file:
        _save_samples(sample_file, pooled, model, n_up, n_dn, bond_dim, seed,
                      shots, n_batches)
    space, energy, amplitudes = _space_from_samples(
        model, pooled, n_up, n_dn, score_iters, score_tol, recovery, seed)
    log_value("samples", f"{total_samples} samples in {n_batches} "
                         f"{'batch' if n_batches == 1 else 'batches'}, "
                         f"{time.time() - start:.1f} s")
    repaired = (total_samples - in_sector_total) if recovery else 0
    return _Projection(space, energy, amplitudes, repaired, total_samples)


def _run_ext_sqd(model, determinants, coefficient_tolerance,
                 max_excitation_order):
    """Stage 5: ext-SQD expansion.

    Returns (energy, dimension, history, configuration analysis).
    """
    log_section("ext-SQD expansion")
    log_value("config", f"amplitude threshold {coefficient_tolerance:g}, "
                        f"order {max_excitation_order}")
    start = time.time()
    determinant_pool, energy, history, amplitudes = expand_determinant_pool(
        model, determinants,
        coefficient_tolerance=coefficient_tolerance,
        max_excitation_order=max_excitation_order)
    energy = float(energy)
    log_value("ext-SQD result",
              f"dim={len(determinant_pool):,}, E={energy:.8f} eV")
    log_value("elapsed", f"{time.time() - start:.1f} s")
    analysis = log_configuration_analysis("ext-SQD configurations",
                                          determinant_pool, amplitudes,
                                          model.n_orb)
    # How much of the expanded state still sits on sampled configurations:
    # the expansion only adds determinants the circuit never produced.
    sampled = np.isin(determinant_pool, determinants)
    share = float(np.sum(amplitudes[sampled] ** 2))
    log_value("sampled share", f"{int(sampled.sum()):,} of "
                               f"{len(determinant_pool):,} determinants "
                               f"({100 * share:.1f}% of the weight) were "
                               "already in the sampled space")
    if analysis is not None:
        analysis["sampled_determinants"] = int(sampled.sum())
        analysis["sampled_weight"] = share
    return energy, int(len(determinant_pool)), history, analysis


def _save_samples(path, samples, model, n_up, n_dn, bond_dim, seed, shots,
                  n_batches):
    """Write the raw samples so recovery, SQD and ext-SQD can be rerun."""
    if not path.endswith(".npz"):
        path += ".npz"
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.savez(path, samples=samples, n_orb=model.n_orb, n_up=n_up, n_dn=n_dn,
             bond_dim=bond_dim, seed=seed, shots_per_batch=shots,
             n_batches=n_batches)
    log_value("samples file", f"{path} ({samples.size:,} shots)")


def _load_samples(path, model, n_up, n_dn):
    """Read saved samples, checking they belong to this model and sector."""
    if not os.path.exists(path):
        raise SystemExit(f"sample file not found: {path}")
    with np.load(path) as data:
        samples = data["samples"].astype(np.int64)
        saved_orb = int(data["n_orb"])
        saved_sector = (int(data["n_up"]), int(data["n_dn"]))
    if saved_orb != model.n_orb or saved_sector != (n_up, n_dn):
        raise SystemExit(
            f"{path}: samples for {saved_orb} orbitals and sector "
            f"{saved_sector} do not match this run ({model.n_orb} orbitals, "
            f"({n_up},{n_dn}))")
    return samples


def _check_seed_pattern(seed_pattern, n_up, n_dn, n_orb):
    """Check the seed pattern matches the sector and the orbital range."""
    up_sites, down_sites = seed_pattern
    if len(up_sites) != n_up or len(down_sites) != n_dn:
        raise SystemExit(
            f"seed pattern has {len(up_sites)} alpha / {len(down_sites)} beta "
            f"holes but the sector is ({n_up},{n_dn})")
    for label, sites in (("alpha", up_sites), ("beta", down_sites)):
        if len(set(sites)) != len(sites):
            raise SystemExit(
                f"seed pattern has repeated {label} sites: "
                f"{','.join(str(site) for site in sites)}; a spin holds at "
                "most one hole per site")
        if sites and min(sites) < 0:
            raise SystemExit(
                f"seed pattern {label} index {min(sites)} is negative")
    if up_sites or down_sites:
        highest = max(up_sites + down_sites)
        if highest >= n_orb:
            raise SystemExit(
                f"seed pattern index {highest} is outside 0..{n_orb - 1}")


def _projection_from_file(model, path, sampling_up, sampling_dn, recovery,
                          score_iters, score_tol, seed):
    """Projection from saved shots: no HF/CCSD and no sampling.

    The space is in the sampling sector; ``run_sqd`` flips it when the
    requested sector has the spins the other way round.
    """
    samples = _load_samples(path, model, sampling_up, sampling_dn)
    outside = int((~configurations_in_sector(
        samples, model.n_orb, sampling_up, sampling_dn)).sum())
    log_value("loaded samples", f"{samples.size:,} shots, {outside:,} "
                                "outside the sector")
    space, energy, amplitudes = _space_from_samples(
        model, samples, sampling_up, sampling_dn, score_iters, score_tol,
        recovery, seed)
    repaired = outside if recovery else 0
    return _Projection(space, energy, amplitudes, repaired, int(samples.size))


def run_sqd(holes=DEFAULT_HOLES, *, shots=200000, n_batches=1,
            seed=42,
            n_reps=1, bond_dim=64, n_up=None, n_dn=None,
            sampler="mps",
            ext_sqd=False, ext_sqd_coeff_tol=1e-3, ext_sqd_order=2,
            score_iters=10, score_tol=1e-3, recovery=False,
            seed_pattern=None,
            hamiltonian="Hamitonian.py", log_file="results/sqd_lucj.log",
            sample_file=""):
    """Run the full LUCJ + SQD workflow and return a flat result dict.

    Energies include the model constant. All batches are pooled into one
    space, built either by repairing the out-of-sector shots (``recovery``)
    or by dropping them (post-selection), so ``sqd_energy`` is its projection
    (or the lower ext-SQD energy) and ``sqd_dim`` its dimension. An empty
    ``sample_file`` computes the samples and saves them next to the log as
    ``<log stem>_samples.npz``; a path loads them, skips HF/CCSD and sampling,
    and reruns the projection and ext-SQD.
    """
    start_time = time.time()

    validate_run_parameters(
        shots=shots, n_batches=n_batches,
        ext_sqd=ext_sqd, ext_sqd_coeff_tol=ext_sqd_coeff_tol,
        ext_sqd_order=ext_sqd_order,
        score_iters=score_iters, score_tol=score_tol, recovery=recovery)

    model = load_model(hamiltonian)
    n_up, n_dn = resolve_particle_sector(holes, model.n_orb, n_up, n_dn)
    if seed_pattern is not None:
        _check_seed_pattern(seed_pattern, n_up, n_dn, model.n_orb)
    # Keep the sampled sector with n_up >= n_dn, because pyscf expects a
    # non-negative spin. The global spin flip is a symmetry of H, so sampling
    # the mirror image and flipping the determinants is exact.
    spin_flipped = n_up < n_dn
    sampling_up, sampling_dn = ((n_dn, n_up) if spin_flipped
                                else (n_up, n_dn))
    loading = bool(sample_file)
    sample_path = sample_file or default_sample_file(log_file)
    _log_model_and_sampling(model, holes, n_up, n_dn, n_reps, bond_dim,
                            loaded_from=sample_file or None,
                            seed_pattern=seed_pattern, sampler=sampler)
    sampling_pattern = seed_pattern
    if spin_flipped and seed_pattern is not None:
        sampling_pattern = (seed_pattern[1], seed_pattern[0])

    # Either reuse the cached shots, or build the reference and sample anew.
    if loading:
        projection = _projection_from_file(
            model, sample_file, sampling_up, sampling_dn, recovery,
            score_iters, score_tol, seed)
    else:
        if spin_flipped:
            log_value("sector note",
                      f"sampling in ({sampling_up},{sampling_dn}) and flipping "
                      f"samples to ({n_up},{n_dn})")
        hf, state = _prepare_state(model, sampling_up, sampling_dn, n_reps,
                                   sampling_pattern)
        projection = _sample_batches(
            model, state, hf, sampling_up, sampling_dn, shots, seed, bond_dim,
            n_batches, score_iters, score_tol, recovery=recovery,
            sample_file=sample_path, sampler=sampler)

    determinants = projection.space
    if spin_flipped:
        # The global spin flip is a symmetry of H, so the energy carries over
        # from the mirrored space unchanged.
        determinants = flip_spin_bits(determinants, model.n_orb)
    log_section("SQD projection")
    log_value("subspace", f"dim={len(determinants):,}, "
                          f"E={projection.energy:.8f} eV")
    sqd_configurations = log_configuration_analysis(
        "SQD configurations", determinants, projection.amplitudes,
        model.n_orb)

    # The projected energy is the plain SQD result; ext-SQD, when enabled,
    # only competes for the reported energy.
    ext_sqd_energy = None
    ext_sqd_dimension = None
    ext_sqd_history = []
    ext_sqd_configurations = None
    sqd_energy = projection.energy
    if ext_sqd:
        (ext_sqd_energy, ext_sqd_dimension, ext_sqd_history,
         ext_sqd_configurations) = _run_ext_sqd(
            model, determinants, ext_sqd_coeff_tol, ext_sqd_order)
        sqd_energy = min(sqd_energy, ext_sqd_energy)

    return {
        # Run setup.
        "sampler": ("sector_statevector" if sampler == "sector"
                    else "aer_mps"),
        "bond_dim": int(bond_dim),
        "n_holes": holes,
        "sector": [n_up, n_dn],
        "shots": int(projection.total_shots),
        "repaired_shots": int(projection.repaired_shots),
        "n_batches": int(n_batches),
        "score_iters": int(score_iters),
        "score_tol": float(score_tol),
        "recovery": bool(recovery),
        "sample_file": sample_path,
        "loaded_samples": loading,
        # Result: the plain projection, or the lower ext-SQD energy. The
        # dimension reported here is always the projection space; the extended
        # space has its own ext_sqd_dim.
        "sqd_energy": sqd_energy,
        "sqd_dim": int(determinants.size),
        "sqd_configurations": sqd_configurations,
        # ext-SQD, when enabled.
        "ext_sqd": bool(ext_sqd),
        "ext_sqd_coeff_tol": float(ext_sqd_coeff_tol),
        "ext_sqd_order": int(ext_sqd_order),
        "ext_sqd_energy": ext_sqd_energy,
        "ext_sqd_dim": ext_sqd_dimension,
        "ext_sqd_history": ext_sqd_history,
        "ext_sqd_configurations": ext_sqd_configurations,
        "elapsed_s": time.time() - start_time,
    }
