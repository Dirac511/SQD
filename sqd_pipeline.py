"""Driver: run the LUCJ + SQD stages in order and report results.

Stage 1  sqd_config    parameters, sector, model
Stage 2a sqd_ccsd      HF/CCSD reference for the two-body part
Stage 2b sqd_lucj      CCSD amplitudes -> LUCJ parameters -> circuit
Stage 3  sqd_sampling  Aer sampling, one process per batch
Stage 4  sqd_recovery  self-consistent probabilistic recovery
Stage 5  sqd_optimize  ext-SQD expansion
"""
import os
import time
import warnings

import numpy as np

from model import load_model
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
from sqd_sampling import (flip_spin_bits, lowest_eigenpair, prepare_circuit,
                          project_hamiltonian, sample_batch)

# pyscf and ffsim warn about their own internals; the run log reports only what
# the pipeline measures.
warnings.filterwarnings("ignore")


def _log_model_and_sampling(model, holes, n_up, n_dn, n_reps, bond_dim,
                            loaded_from=None):
    """Describe the model, the sector, and how the samples are produced."""
    n_orb = model.n_orb
    log_section("Model and sampling")
    log_value("spatial orbitals", f"{n_orb} spatial / {2 * n_orb} spin")
    log_value("holes / sector", f"{holes} holes, (N_up,N_dn)=({n_up},{n_dn})")
    if loaded_from:
        log_value("samples source", f"{loaded_from} (sampling skipped)")
    else:
        method = reference_method(n_up, n_dn)
        log_value("ansatz", f"LUCJ, {n_reps} layer{'s' if n_reps > 1 else ''}, "
                            f"parameters from the {method} amplitudes, "
                            "not optimized")
        log_value("sampling path", f"{method} -> LUCJ circuit in the MO basis "
                                   "-> orbital rotation to the site basis -> "
                                   f"Jordan-Wigner -> Aer MPS (bond dim "
                                   f"{bond_dim})")
    if any(len(operators) >= 6 for operators, _ in model.terms):
        log_value("note", "3/4-body terms are included only in the SQD "
                          "projection")


def _prepare_state(model, n_up, n_dn, n_reps):
    """Stage 2: fix the LUCJ parameters from the converged CCSD amplitudes."""
    n_orb = model.n_orb

    log_section("HF / CCSD")
    start = time.time()
    hf, ccsd = solve_reference(model, n_up, n_dn)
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
    """Sample the batches in parallel OS processes, one per batch.

    Aer's MPS build is single-threaded, so each process rebuilds the circuit
    and samples its batch: one batch per core, extra batches in waves. A built
    MPS cannot be shared, because Aer 0.17 does not reproduce the distribution
    after ``set_matrix_product_state``. Returns the raw determinants of every
    batch in order and their wall times; recovery happens in the parent.
    """
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    from qiskit import qpy

    # One batch per core: one process, one thread. The pool is capped at the
    # allocation, so extra batches run in waves and unused cores stay idle.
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


def _recover_space(model, samples, n_orb, n_up, n_dn, iterations, tolerance,
                   seed):
    """Self-consistent recovery: repair, diagonalize, update the occupations.

    ``samples`` are the pooled shots, repetitions included. In-sector
    determinants are deduplicated, while the bad shots are each repaired once,
    so a frequently sampled error still contributes proportionally more
    candidates. The in-sector space gives the first occupation estimate; each
    round repairs the bad shots with it, diagonalizes, and recomputes the
    estimate from the new eigenvector. Returns the lowest-energy space over
    the rounds and its energy.
    """
    in_sector = configurations_in_sector(samples, n_orb, n_up, n_dn)
    known = np.unique(samples[in_sector])
    bad = samples[~in_sector]
    if bad.size == 0:
        energy, _ = lowest_eigenpair(project_hamiltonian(model, known))
        return known, energy

    counts = defect_counts(bad, n_orb, n_up, n_dn)
    largest = max(counts, key=counts.get)
    log_value("recovery",
              f"{samples.size} samples: {int(in_sector.sum())} in sector "
              f"({known.size} unique), {bad.size} bad shots repaired once")
    log_value("defect classes",
              f"{len(counts)} classes (largest {largest} with "
              f"{counts[largest]} samples)")
    if known.size:
        energy, vector = lowest_eigenpair(project_hamiltonian(model, known))
        occupation = occupation_from_state(known, vector, n_orb)
        log_value("in-sector seed", f"dim={known.size:,}, E={energy:.8f} eV")
        best_space, best_energy = known, energy
    else:
        occupation = np.full(2 * n_orb, 0.5)
        best_space, best_energy = known, np.inf

    rng = np.random.default_rng(seed)
    previous_energy = None
    previous_occupation = occupation
    for iteration in range(iterations):
        repaired = repaired_configurations(bad, n_orb, n_up, n_dn,
                                           occupation, rng)
        space = np.union1d(known, repaired)
        energy, vector = lowest_eigenpair(project_hamiltonian(model, space))
        if energy < best_energy:
            best_space, best_energy = space, energy
        occupation = occupation_from_state(space, vector, n_orb)
        change = np.max(np.abs(occupation - previous_occupation))
        log_value(f"recovery iteration {iteration + 1}/{iterations}",
                  f"dim={len(space):>7}, E={energy:.8f} eV, "
                  f"|dn|={change:.4f}")
        previous_occupation = occupation
        if (previous_energy is not None
                and abs(energy - previous_energy) < tolerance):
            break
        previous_energy = energy
    return best_space, best_energy


def _sample_batches(model, state, hf, n_up, n_dn, shots, seed, bond_dim,
                    n_batches, score_iters=10, score_tol=1e-3,
                    sample_file=None):
    """Stages 3-4: sample once per batch, then recover the pooled samples.

    Every batch gets its own seed (``seed``, ``seed + 1``, ...) and the full
    ``shots`` budget, so batches are independent repetitions rather than
    random splits. Each runs in its own single-threaded process, so set
    ``n_batches`` to the number of allocated cores. All batches are pooled
    into one array before recovery, and ``sample_file`` saves that array.
    """
    n_orb = model.n_orb
    start = time.time()
    circuit = build_lucj_circuit(state, hf.mo_coeff, n_orb, n_up, n_dn)
    prepared = prepare_circuit(circuit)
    samples, durations = _sample_in_processes(
        prepared, n_orb, shots, seed, bond_dim, n_batches)

    in_sector_total = 0
    total_samples = 0
    for index, sampled in enumerate(samples):
        count = len(sampled)
        in_sector = int(configurations_in_sector(
            sampled, n_orb, n_up, n_dn).sum())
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
    if in_sector_total < 0.1 * total_samples:
        fraction = 100 * in_sector_total / total_samples
        log_value("note", f"only {fraction:.1f}% of samples were already in "
                          "the sector; the MPS is heavily truncated, so the "
                          "energy is not converged with respect to --bond-dim")
    pooled = np.concatenate(samples)
    if sample_file:
        _save_samples(sample_file, pooled, model, n_up, n_dn, bond_dim, seed,
                      shots, n_batches)
    subspace, energy = _recover_space(
        model, pooled, n_orb, n_up, n_dn, score_iters, score_tol, seed)
    log_value("samples", f"{total_samples} samples in {n_batches} "
                         f"{'batch' if n_batches == 1 else 'batches'}, "
                         f"{time.time() - start:.1f} s")
    return subspace, energy, total_samples - in_sector_total, total_samples


def _run_ext_sqd(model, determinants, coefficient_tolerance,
                 max_excitation_order):
    """Stage 5: ext-SQD expansion; returns (energy, dimension, history)."""
    log_section("ext-SQD expansion")
    log_value("config", f"amplitude threshold {coefficient_tolerance:g}, "
                        f"order {max_excitation_order}")
    start = time.time()
    determinant_pool, energy, history = expand_determinant_pool(
        model, determinants,
        coefficient_tolerance=coefficient_tolerance,
        max_excitation_order=max_excitation_order)
    energy = float(energy)
    log_value("ext-SQD result",
              f"dim={len(determinant_pool):,}, E={energy:.8f} eV")
    log_value("elapsed", f"{time.time() - start:.1f} s")
    return energy, int(len(determinant_pool)), history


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


def run_sqd(holes=DEFAULT_HOLES, *, shots=200000, n_batches=1,
            seed=42,
            n_reps=1, bond_dim=64, n_up=None, n_dn=None,
            ext_sqd=False, ext_sqd_coeff_tol=1e-3, ext_sqd_order=2,
            score_iters=10, score_tol=1e-3,
            hamiltonian="Hamitonian.py", log_file="results/sqd_lucj.log",
            sample_file=""):
    """Run the full LUCJ + SQD workflow and return a flat result dict.

    Energies include the model constant. All batches are pooled and recovered
    once, so there is a single space: ``sqd_energy`` is its projection (or the
    lower ext-SQD energy) and ``sqd_dim`` its dimension. An empty
    ``sample_file`` computes the samples and saves them next to the log as
    ``<log stem>_samples.npz``; a path loads them, skips HF/CCSD and sampling,
    and reruns recovery, SQD and ext-SQD.
    """
    start_time = time.time()

    validate_run_parameters(
        shots=shots, n_batches=n_batches,
        ext_sqd=ext_sqd, ext_sqd_coeff_tol=ext_sqd_coeff_tol,
        ext_sqd_order=ext_sqd_order,
        score_iters=score_iters, score_tol=score_tol)

    model = load_model(hamiltonian)
    n_up, n_dn = resolve_particle_sector(holes, model.n_orb, n_up, n_dn)
    spin_flipped = n_up < n_dn
    sampling_up, sampling_dn = ((n_dn, n_up) if spin_flipped
                                else (n_up, n_dn))
    loading = bool(sample_file)
    sample_path = sample_file or default_sample_file(log_file)
    _log_model_and_sampling(model, holes, n_up, n_dn, n_reps, bond_dim,
                            loaded_from=sample_file or None)

    if loading:
        samples = _load_samples(sample_file, model, sampling_up, sampling_dn)
        total_samples = int(samples.size)
        repaired = int((~configurations_in_sector(
            samples, model.n_orb, sampling_up, sampling_dn)).sum())
        log_value("loaded samples", f"{total_samples:,} shots, {repaired:,} "
                                    "outside the sector")
        determinants, projection_energy = _recover_space(
            model, samples, model.n_orb, sampling_up, sampling_dn,
            score_iters, score_tol, seed)
        if spin_flipped:
            determinants = flip_spin_bits(determinants, model.n_orb)
    else:
        if spin_flipped:
            log_value("sector note",
                      f"sampling in ({sampling_up},{sampling_dn}) and flipping "
                      f"samples to ({n_up},{n_dn})")
        hf, state = _prepare_state(model, sampling_up, sampling_dn, n_reps)
        determinants, projection_energy, repaired, total_samples = (
            _sample_batches(model, state, hf, sampling_up, sampling_dn, shots,
                            seed, bond_dim, n_batches, score_iters, score_tol,
                            sample_file=sample_path))
        if spin_flipped:
            # The global spin flip is a symmetry of H, so the recovered energy
            # belongs to the flipped space as well.
            determinants = flip_spin_bits(determinants, model.n_orb)
    log_section("SQD projection")
    log_value("subspace", f"dim={len(determinants):,}, "
                          f"E={projection_energy:.8f} eV")

    # The recovered energy is the plain SQD result; ext-SQD, when enabled,
    # only competes for the reported energy.
    ext_sqd_energy = None
    ext_sqd_dimension = None
    ext_sqd_history = []
    sqd_energy = projection_energy
    if ext_sqd:
        ext_sqd_energy, ext_sqd_dimension, ext_sqd_history = _run_ext_sqd(
            model, determinants, ext_sqd_coeff_tol, ext_sqd_order)
        sqd_energy = min(sqd_energy, ext_sqd_energy)

    return {
        "sampler": "aer_mps",
        "bond_dim": int(bond_dim),
        "n_holes": holes,
        "sector": [n_up, n_dn],
        "shots": int(total_samples),
        "repaired_shots": int(repaired),
        "n_batches": int(n_batches),
        "score_iters": int(score_iters),
        "score_tol": float(score_tol),
        "sqd_energy": sqd_energy,
        "sqd_dim": int(determinants.size),
        "sample_file": sample_path,
        "loaded_samples": loading,
        "ext_sqd": bool(ext_sqd),
        "ext_sqd_coeff_tol": float(ext_sqd_coeff_tol),
        "ext_sqd_order": int(ext_sqd_order),
        "ext_sqd_energy": ext_sqd_energy,
        "ext_sqd_dim": ext_sqd_dimension,
        "ext_sqd_history": ext_sqd_history,
        "elapsed_s": time.time() - start_time,
    }
