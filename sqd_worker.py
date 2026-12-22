"""在独立进程中采样一个 batch（由 ``sqd_pipeline`` 启动）。

父进程把本 batch 的参数写入 JSON job 文件；子进程读出电路与采样设置，
采样后把行列式写入 ``.npz`` 文件，退出码表示是否成功。
投影与统计分析都在父进程完成。在导入 numpy/Aer 之前必须先按 job 中的
``threads`` 设置 BLAS/OpenMP 线程数，否则每个进程都会开满线程导致节点超载。
"""
import json
import os
import sys


def pin_threads(threads):
    """Limit this process to ``threads`` BLAS/OpenMP threads (>= 1).

    The variables are read when numpy/Aer are first imported, so this must run
    before those imports.
    """
    value = str(max(1, int(threads)))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS"):
        os.environ[name] = value


def main(argv=None):
    """Sample the batch described by the job file and store determinant masks."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: sqd_worker.py JOB.json", file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as handle:
        job = json.load(handle)
    threads = int(job.get("threads", 0))
    pin_threads(threads)

    import numpy as np
    from qiskit import qpy

    from sqd_sampling import sample_batch

    with open(job["circuit"], "rb") as handle:
        circuit = qpy.load(handle)[0]
    determinants = sample_batch(circuit, int(job["shots"]), int(job["seed"]),
                                bond_dim=int(job["bond_dim"]), verbose=False,
                                threads=threads)
    # savez, not save: np.save would append ".npy" and write the file under a
    # different name than the parent expects to read back.
    np.savez(job["output"], determinants=determinants)
    return 0


if __name__ == "__main__":
    sys.exit(main())
