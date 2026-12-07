"""LUCJ + SQD entry point: read input.json -> run -> write the run log.

input.json is required. It is read from the working directory by default;
pass another file as the first argument to use it instead. The program
exits if the file is missing.

Usage:
  python sqd_main.py                 # uses input.json (required)
  python sqd_main.py other.json      # uses another config file
  python sqd_main.py input.json --shots 20000     # override one option
  python sqd_main.py input.json --ext-sqd         # singles/doubles expansion

Product:
  results/sqd_lucj.log   full log (parameters, environment, terminal output)

CLI options override values from the file; omitted keys use the defaults
documented in INPUT.md.

Computation is staged in sqd_config / sqd_ccsd / sqd_lucj / sqd_sampling /
sqd_recovery / sqd_optimize, driven by sqd_pipeline.run_sqd; parallel
sampling runs one batch per sqd_worker process.
"""
import os
import sys


def _pin_threads_to_allocation():
    """Match OpenMP/BLAS threads to the cores PBS allocated.

    Without this, a job that requests 15 cores starts one thread per core of
    the node, and module files often export their own OMP_NUM_THREADS.  The
    allocation is authoritative, so it overrides an inherited value; outside
    PBS (no PBS_NUM_PPN) nothing is changed.
    """
    allocated = (os.environ.get("PBS_NUM_PPN")
                 or os.environ.get("NCPUS") or "")
    if not (allocated.isdigit() and int(allocated) > 0):
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ[name] = allocated


_pin_threads_to_allocation()

from sqd_config import format_run_header, parse_args, runtime_versions
from sqd_logging import log_section, log_value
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
            print(format_run_header(args, log_path, runtime_versions()),
                  flush=True)
            log_value("OpenMP threads",
                      os.environ.get("OMP_NUM_THREADS", "auto"))
            run_sqd(args.holes, shots=args.shots, n_batches=args.n_batches,
                    seed=args.seed, n_reps=args.n_reps,
                    bond_dim=args.bond_dim, n_up=args.n_up, n_dn=args.n_dn,
                    ext_sqd=args.ext_sqd,
                    ext_sqd_iters=args.ext_sqd_iters,
                    ext_sqd_seeds=args.ext_sqd_seeds,
                    ext_sqd_order=args.ext_sqd_order,
                    ext_sqd_tol=args.ext_sqd_tol,
                    hamiltonian=args.hamiltonian,
                    reference=args.reference)
        except Exception as error:
            log_section("Run failed")
            log_value("error", f"{type(error).__name__}: {error}")
            raise
        finally:
            sys.stdout = terminal_output


if __name__ == "__main__":
    main()
