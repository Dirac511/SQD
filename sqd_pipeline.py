"""LUCJ + SQD 主流程：按顺序执行各阶段并汇总结果。

整体流程（每个阶段对应一个模块）：

  阶段 1  sqd_config    读取 input.json，确定模型参数与 (N_up, N_dn) 扇区
  阶段 2a sqd_ccsd      拟合 HF/CCSD 参考态（只含两体部分）
  阶段 2b sqd_lucj      把 CCSD 振幅转成 LUCJ 参数并构造稀疏采样电路
  阶段 3  sqd_sampling  Aer MPS（每个 batch 一个进程）或精确扇区态矢量采样
  阶段 4  sqd_recovery  可选：修复落在扇区外的采样，或直接丢弃（post-select）
  阶段 5  sqd_spin      补全自旋封闭空间，按总自旋 S 求自旋纯基态与构型
  阶段 6  sqd_optimize  可选：ext-SQD 在扩展空间上重复自旋投影与对角化

统一约定（贯穿全部模块）：

* 一个 *det（行列式/组态）* 用 int64 位掩码表示：
  第 2p 位是轨道 p 的自旋向上空穴，第 2p+1 位是自旋向下空穴；
* 一个 *space（子空间）* 是排好序、去重后的 det 数组，一行一个行列式；
* *projected energy（投影能量）* 是在这个子空间上对 H 做变分得到的
  <psi|H|psi>，已经包含模型常数项，因此可以直接和日志中的 SQD 能量比较。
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
from sqd_spin import project_spin_states, spin_square_expectation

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
    log_value("pressure", f"{float(model.pressure):g} GPa")
    log_value("one_body", model.one_body)
    if model.one_body == "full_dft":
        log_value("dft dir", str(model.dft_dir))
    else:
        log_value("parameter file", str(model.parameter_file))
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


def _build_lucj_state(model, n_up, n_dn, n_reps, seed_pattern=None):
    """Stage 2：先收敛 HF/CCSD 参考态，再把 CCSD 振幅转成 LUCJ 参数。

    返回 ``(hf, lucj_state)``；不优化 LUCJ 参数，直接使用参考态振幅。
    """
    n_orb = model.n_orb

    log_section("HF / CCSD")
    hf, ccsd = solve_reference(model, n_up, n_dn, seed_pattern=seed_pattern)
    lucj_state = lucj_parameters_from_ccsd(hf, ccsd, n_orb, n_reps)
    parameter_count = lucj_parameter_count(lucj_state, n_orb, n_reps)

    # 报告参考总能量（包含模型常数），使其可与 SQD 能量直接比较。
    constant = constant_term(model.terms)
    log_value("reference total", f"{constant + ccsd.e_tot:.6f} eV "
                                 "(constant included, comparable to SQD)")
    log_value("ansatz parameters", parameter_count)
    return hf, lucj_state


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


def _start_batch(workdir, circuit_path, index, shots, seed, bond_dim):
    """Start one batch in its own process."""
    import json
    import sys

    output = os.path.join(workdir, f"batch_{index}.npz")
    error = os.path.join(workdir, f"batch_{index}.log")
    job_path = os.path.join(workdir, f"batch_{index}.json")
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "sqd_worker.py")
    with open(job_path, "w", encoding="utf-8") as job_file:
        json.dump({"circuit": circuit_path, "output": output,
                   "shots": shots, "seed": seed + index,
                   "bond_dim": bond_dim, "threads": 1}, job_file)
    command = [sys.executable, worker, job_path]
    handle = open(error, "wb")
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                               stderr=handle)
    return _BatchJob(index, output, process, handle)


def _run_batches(workdir, circuit_path, shots, seed, bond_dim, n_batches,
                 allocated):
    """Run every batch, keeping at most ``allocated`` processes alive.

    Returns ``{index: output path}`` for the batches whose process exited
    cleanly; a failed batch is simply absent and the caller resamples it
    in-process.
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
                    finished[job.index] = job.output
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
    batch in order; the projection happens in the parent.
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

        samples = []
        for index in range(n_batches):
            if index in finished:
                with np.load(finished[index]) as data:
                    samples.append(data["determinants"])
                continue
            # The batch process failed: sample it here, at the same seed.
            samples.append(sample_batch(prepared, shots, seed + index,
                                        bond_dim=bond_dim, verbose=False,
                                        threads=1))
        return samples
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


def _log_batch_samples(samples, n_orb, n_up, n_dn):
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
                  f"unique, {100 * in_sector / count:.1f}% already in sector")

    fraction = 100 * in_sector_total / total_samples
    print(flush=True)
    log_value("in-sector",
              f"{fraction:.1f}% ({in_sector_total} of {total_samples} "
              f"samples already in (N_up,N_dn)=({n_up},{n_dn}))")
    print(flush=True)
    if in_sector_total < 0.1 * total_samples:
        log_value("note", f"only {fraction:.1f}% of samples were already in "
                          "the sector; the MPS is heavily truncated, so the "
                          "energy is not converged with respect to bond_dim")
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
    vector = sector_statevector(lucj_op, hf.mo_coeff, n_orb, n_up, n_dn)

    samples = []
    for index in range(n_batches):
        samples.append(draw_determinants(vector, shots, seed + index,
                                         n_orb, n_up, n_dn))
    del vector
    return samples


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
    if sampler == "sector":
        samples = _sample_sector(state, hf, n_orb, n_up, n_dn,
                                 shots, seed, n_batches)
    else:
        circuit = build_lucj_circuit(state, hf.mo_coeff, n_orb, n_up, n_dn)
        prepared = prepare_circuit(circuit)
        samples = _sample_in_processes(prepared, shots, seed,
                                       bond_dim, n_batches)
    total_samples, in_sector_total = _log_batch_samples(
        samples, n_orb, n_up, n_dn)
    _warn_out_of_sector(total_samples, in_sector_total, n_up, n_dn, bond_dim,
                        recovery)

    pooled = np.concatenate(samples)
    if sample_file:
        _save_samples(sample_file, pooled, model, n_up, n_dn, bond_dim, seed,
                      shots, n_batches)
    space, energy, amplitudes = _space_from_samples(
        model, pooled, n_up, n_dn, score_iters, score_tol, recovery, seed)
    log_value("samples", f"{total_samples} samples in {n_batches} "
                         f"{'batch' if n_batches == 1 else 'batches'}")
    repaired = (total_samples - in_sector_total) if recovery else 0
    return _Projection(space, energy, amplitudes, repaired, total_samples)


def _spin_pure_ground_state(model, determinants, amplitudes, n_up, n_dn,
                            source="sampled"):
    """Spin-close a determinant space and diagonalize H in every S sector.

    ``source`` labels the input in the log: ``sampled`` for the SQD sampling
    space, ``expanded`` for the ext-SQD determinant pool. Returns
    ``(energy, spin_space, spin_amplitudes, diagnostics)``.
    """
    spin_before = spin_square_expectation(
        determinants, amplitudes, model.n_orb, n_up, n_dn)
    energy, spin_space, spin_amplitudes, info = project_spin_states(
        model, determinants, n_up, n_dn)
    info["spin_square_before"] = spin_before
    log_value(f"{source} space", f"dim={info['input_dim']:,}, "
                                 f"<S^2>={spin_before:.4f}")
    for state in info["states"]:
        log_value(f"S={state['spin']:g}",
                  f"<S^2>={state['spin_square_expectation']:.4f}, "
                  f"states={state['state_count']:,} "
                  f"({state['input_states']:,} from {source} + "
                  f"{state['added_states']:,} added), "
                  f"E={state['energy']:.8f} eV")
    for spin in info["skipped_spins"]:
        log_value(f"S={spin:g}",
                  "skipped (0 spin-pure states from input, not completed)")
    log_value("ground spin",
              f"S={info['ground_spin']:g}, E={energy:.8f} eV")
    return energy, spin_space, spin_amplitudes, info


def _run_ext_sqd(model, determinants, coefficient_tolerance,
                 max_excitation_order, n_up=None, n_dn=None):
    """Stage 6: ext-SQD expansion.

    Returns (energy, dimension, history, configuration analysis, spin
    projection diagnostics).
    """
    log_section("ext-SQD expansion")
    log_value("config", f"amplitude threshold {coefficient_tolerance:g}, "
                        f"order {max_excitation_order}")
    determinant_pool, _, history, raw_amplitudes = expand_determinant_pool(
        model, determinants,
        coefficient_tolerance=coefficient_tolerance,
        max_excitation_order=max_excitation_order)

    log_section("ext-SQD spin projection")
    energy, spin_space, amplitudes, spin_info = _spin_pure_ground_state(
        model, determinant_pool, raw_amplitudes, n_up, n_dn,
        source="expanded")

    energy = float(energy)
    log_value("ext-SQD result",
              f"dim={len(spin_space):,}, E={energy:.8f} eV")
    # How much of the final state still sits on determinants that were in
    # the original sampling space.
    sampled = np.isin(spin_space, determinants)
    share = float(np.sum(amplitudes[sampled] ** 2))
    log_value("sampled share", f"{int(sampled.sum()):,} of "
                               f"{len(spin_space):,} determinants "
                               f"({100 * share:.1f}% of the weight) were in "
                               "the original sampled space")
    analysis = log_configuration_analysis("ext-SQD configurations",
                                          spin_space, amplitudes, model)
    if analysis is not None:
        analysis["sampled_determinants"] = int(sampled.sum())
        analysis["sampled_weight"] = share
    return energy, int(len(spin_space)), history, analysis, spin_info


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
            hamiltonian="Hamitonian.py", pressure=0,
            one_body="reduced_dft", dft_dir="DFT_data",
            parameter_file="parameters.txt",
            log_file="results/sqd_lucj.log", sample_file=""):
    """运行完整的 LUCJ + SQD 流程，返回一个扁平的结果字典。

    能量均包含模型常数项。所有 batch 的采样会合并成一个子空间；
    ``recovery=False`` 时直接丢弃扇区外样本（post-select），
    ``recovery=True`` 时先修复再对角化。投影之后会把采样空间补全为
    对自旋操作封闭的空间，并在所有总自旋 S 子空间里分别对角化 H，
    取最低的自旋纯态作为 SQD 结果（构型表也用这个态统计）。
    返回的 ``sqd_energy`` 是该自旋纯基态能量（若开启 ext-SQD，则取普通
    SQD 与 ext-SQD 中较低者），``sqd_dim`` 是自旋闭合子空间的维数。

    ``sample_file`` 为空时：正常计算参考态并采样，同时把样本保存到日志
    同目录的 ``<log stem>_samples.npz``。``sample_file`` 指向已有文件时：
    跳过 HF/CCSD 与采样，直接用保存的样本来做投影和 ext-SQD。
    """
    start_time = time.time()

    # ---------- 1. 输入校验与模型构建 ----------
    validate_run_parameters(
        shots=shots, n_batches=n_batches,
        ext_sqd=ext_sqd, ext_sqd_coeff_tol=ext_sqd_coeff_tol,
        ext_sqd_order=ext_sqd_order,
        score_iters=score_iters, score_tol=score_tol, recovery=recovery)

    model = load_model(hamiltonian, pressure=pressure, one_body=one_body,
                       dft_dir=dft_dir, parameter_file=parameter_file)
    n_up, n_dn = resolve_particle_sector(holes, model.n_orb, n_up, n_dn)
    if seed_pattern is not None:
        _check_seed_pattern(seed_pattern, n_up, n_dn, model.n_orb)

    # pyscf 要求 N_up >= N_dn，否则自旋为负。
    # 整个哈密顿量在全局自旋翻转下不变，因此可以在镜像扇区
    # (N_dn, N_up) 中采样，再把每个行列式的自旋位翻转回来，结果精确等价。
    need_spin_flip = n_up < n_dn
    if need_spin_flip:
        sample_n_up, sample_n_dn = n_dn, n_up
    else:
        sample_n_up, sample_n_dn = n_up, n_dn

    load_saved_samples = bool(sample_file)
    samples_path = sample_file or default_sample_file(log_file)
    _log_model_and_sampling(
        model, holes, n_up, n_dn, n_reps, bond_dim,
        loaded_from=sample_file or None,
        seed_pattern=seed_pattern, sampler=sampler)

    # 若在镜像扇区采样，参考态的 alpha/beta 种子也要跟着互换。
    sample_seed_pattern = seed_pattern
    if need_spin_flip and seed_pattern is not None:
        sample_seed_pattern = (seed_pattern[1], seed_pattern[0])

    # ---------- 2~4. 取得投影结果 ----------
    if load_saved_samples:
        # 路径 A：复用已有样本，跳过参考态与采样。
        projection = _projection_from_file(
            model, sample_file, sample_n_up, sample_n_dn, recovery,
            score_iters, score_tol, seed)
    else:
        # 路径 B：构建参考态 + LUCJ 参数，再采样并投影。
        if need_spin_flip:
            log_value(
                "sector note",
                f"sampling in ({sample_n_up},{sample_n_dn}) and flipping "
                f"samples to ({n_up},{n_dn})")
        hf, lucj_state = _build_lucj_state(
            model, sample_n_up, sample_n_dn, n_reps, sample_seed_pattern)
        projection = _sample_batches(
            model, lucj_state, hf, sample_n_up, sample_n_dn,
            shots, seed, bond_dim, n_batches, score_iters, score_tol,
            recovery=recovery, sample_file=samples_path, sampler=sampler)

    # ---------- 5. 回到目标扇区，做普通 SQD 投影 ----------
    determinants = projection.space
    if need_spin_flip:
        # 哈密顿量具有全局自旋翻转对称性，能量在翻转前后不变。
        determinants = flip_spin_bits(determinants, model.n_orb)

    log_section("SQD projection")
    log_value("subspace", f"dim={len(determinants):,}, "
                          f"E={projection.energy:.8f} eV")
    sqd_energy = projection.energy
    sqd_amplitudes = projection.amplitudes

    # ---------- 6. 自旋投影：在所有总自旋 S 子空间里求自旋纯基态 ----------
    log_section("Spin projection")
    sqd_energy, sqd_space, sqd_amplitudes, sqd_spin_info = (
        _spin_pure_ground_state(model, determinants, sqd_amplitudes,
                                n_up, n_dn))
    sqd_configurations = log_configuration_analysis(
        "SQD configurations", sqd_space, sqd_amplitudes, model)

    # ---------- 7. 可选的 ext-SQD 展开 ----------
    # 普通投影能量记录在 projection.energy；
    # ext-SQD 开启时再单独计算，最终能量取两者较低值。
    ext_sqd_energy = None
    ext_sqd_dimension = None
    ext_sqd_history = []
    ext_sqd_configurations = None
    ext_sqd_spin_info = None
    if ext_sqd:
        (ext_sqd_energy, ext_sqd_dimension, ext_sqd_history,
         ext_sqd_configurations, ext_sqd_spin_info) = _run_ext_sqd(
            model, determinants, ext_sqd_coeff_tol, ext_sqd_order,
            n_up=n_up, n_dn=n_dn)
        sqd_energy = min(sqd_energy, ext_sqd_energy)

    # ---------- 8. 汇总返回结果 ----------
    return {
        # 运行设置
        "sampler": ("sector_statevector" if sampler == "sector"
                    else "aer_mps"),
        "bond_dim": int(bond_dim),
        "n_holes": holes,
        "sector": [n_up, n_dn],
        "pressure": float(model.pressure),
        "one_body": model.one_body,
        "dft_dir": str(model.dft_dir),
        "parameter_file": str(model.parameter_file),
        "shots": int(projection.total_shots),
        "repaired_shots": int(projection.repaired_shots),
        "n_batches": int(n_batches),
        "score_iters": int(score_iters),
        "score_tol": float(score_tol),
        "recovery": bool(recovery),
        "sample_file": samples_path,
        "loaded_samples": load_saved_samples,
        "spin_projection": sqd_spin_info,
        # SQD 结果：sqd_dim 是自旋闭合子空间的维数；
        # ext-SQD 的维数单独放在 ext_sqd_dim。
        "sqd_energy": sqd_energy,
        "sqd_energy_unprojected": float(projection.energy),
        "sqd_dim": int(len(sqd_space)),
        "sqd_configurations": sqd_configurations,
        # ext-SQD 结果（未开启时为 None）
        "ext_sqd": bool(ext_sqd),
        "ext_sqd_coeff_tol": float(ext_sqd_coeff_tol),
        "ext_sqd_order": int(ext_sqd_order),
        "ext_sqd_energy": ext_sqd_energy,
        "ext_sqd_dim": ext_sqd_dimension,
        "ext_sqd_history": ext_sqd_history,
        "ext_sqd_configurations": ext_sqd_configurations,
        "ext_sqd_spin_projection": ext_sqd_spin_info,
        "elapsed_s": time.time() - start_time,
    }
