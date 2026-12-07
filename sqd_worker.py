"""Sample one batch in its own process (started by sqd_pipeline).

Aer's MPS build is single-threaded, so the only way to use several cores is
one OS process per batch: each process builds the circuit for itself and
samples its own seed.  The determinants go to an ``.npz`` file so nothing
large crosses a process boundary, and the exit status tells the parent
whether the batch succeeded.  Configuration recovery happens in the parent,
so the raw samples are written unfiltered.

The worker pins BLAS/OpenMP to its ``--threads`` share before anything is
imported.  Without that it inherits the job-wide ``OMP_NUM_THREADS`` (one per
allocated core) and one process per core then runs one BLAS pool per core on
every core, so the machine spends its time in kernel-side thread sync instead
of the MPS update.
"""
import argparse
import os
import sys


def parse_args(argv=None):
    """Read the batch parameters written by :mod:`sqd_pipeline`."""
    parser = argparse.ArgumentParser(description="Sample one SQD batch")
    parser.add_argument("circuit", help="prepared circuit (.qpy)")
    parser.add_argument("output", help="determinant file (.npz)")
    parser.add_argument("--n-orb", type=int, required=True)
    parser.add_argument("--shots", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bond-dim", type=int, required=True)
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args(argv)


def pin_threads(threads):
    """Limit this process to ``threads`` BLAS/OpenMP threads (>= 1).

    The variables are read when numpy/Aer are first imported, so this must run
    before those imports.
    """
    value = str(max(1, threads))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ[name] = value


def main(argv=None):
    """Sample the batch and store the raw determinant masks."""
    args = parse_args(argv)
    pin_threads(args.threads)

    import numpy as np
    from qiskit import qpy

    from sqd_sampling import sample_batch

    with open(args.circuit, "rb") as handle:
        circuit = qpy.load(handle)[0]
    determinants = sample_batch(circuit, args.n_orb, args.shots, args.seed,
                                bond_dim=args.bond_dim, verbose=False,
                                threads=args.threads)
    # savez, not save: np.save would append ".npy" and write the file under a
    # different name than the parent expects to read back.
    np.savez(args.output, determinants=determinants)
    return 0


if __name__ == "__main__":
    sys.exit(main())
