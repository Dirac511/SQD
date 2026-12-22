"""LUCJ + SQD entry point: read input.json -> run -> write the run log.

Usage:
  python sqd_main.py                 # input.json (required, in the cwd)
  python sqd_main.py other.json      # another config file
  python sqd_main.py input.json --shots 20000     # override one option

Product: results/sqd_lucj.log (parameters, environment, terminal output).

CLI options override the file; omitted keys use the defaults in INPUT.md.
Stages live in sqd_config / sqd_ccsd / sqd_lucj / sqd_sampling /
sqd_recovery / sqd_optimize, driven by sqd_pipeline.run_sqd (one batch per
sqd_worker process).
"""
import os
import sys


def _pin_threads_to_allocation():
    """Match OpenMP/BLAS threads to the cores PBS allocated.

    Module files often export their own OMP_NUM_THREADS, so the allocation
    overrides any inherited value. Outside PBS nothing is changed.
    """
    allocated = (os.environ.get("PBS_NUM_PPN")
                 or os.environ.get("NCPUS") or "")
    if not (allocated.isdigit() and int(allocated) > 0):
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ[name] = allocated


_pin_threads_to_allocation()

from sqd_config import (format_run_header, parse_args, parse_sites,
                        runtime_versions)
from sqd_logging import log_block, log_section, log_value
from sqd_pipeline import run_sqd


class TeeOutput:
    """Write stdout to the terminal and a log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def seed_pattern_from(args):
    """Broken-symmetry seed as ``(alpha, beta)``, or ``None`` when off."""
    if not args.seeded_reference:
        return None
    alpha = parse_sites(args.seed_alpha, "--seed-alpha")
    beta = parse_sites(args.seed_beta, "--seed-beta")
    if not alpha and not beta:
        raise SystemExit("--seeded-reference needs --seed-alpha/--seed-beta")
    return alpha, beta


def main():
    args = parse_args()

    if not args.log_file.strip():
        raise SystemExit("--log-file must not be empty")
    log_path = os.path.normpath(args.log_file)
    log_directory = os.path.dirname(log_path)
    if log_directory:
        os.makedirs(log_directory, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log_file:
        terminal_output = sys.stdout
        sys.stdout = TeeOutput(terminal_output, log_file)
        try:
            log_block(format_run_header(args, log_path, runtime_versions()))
            run_sqd(args.holes, shots=args.shots, n_batches=args.n_batches,
                    seed=args.seed, n_reps=args.n_reps,
                    bond_dim=args.bond_dim, n_up=args.n_up, n_dn=args.n_dn,
                    sampler=args.sampler,
                    ext_sqd=args.ext_sqd,
                    ext_sqd_coeff_tol=args.ext_sqd_coeff_tol,
                    ext_sqd_order=args.ext_sqd_order,
                    score_iters=args.score_iters,
                    score_tol=args.score_tol,
                    recovery=args.recovery,
                    seed_pattern=seed_pattern_from(args),
                    hamiltonian=args.hamiltonian,
                    log_file=log_path,
                    sample_file=args.sample_file)
        except Exception as error:
            log_section("Run failed")
            log_value("error", f"{type(error).__name__}: {error}")
            raise
        finally:
            sys.stdout = terminal_output


if __name__ == "__main__":
    main()
