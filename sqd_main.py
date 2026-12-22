"""LUCJ + SQD 主入口：读取 input.json -> 运行全流程 -> 同时输出到终端和日志。

用法：
  python sqd_main.py                 # 读取当前目录的 input.json

不接受任何命令行参数，所有运行参数都来自 input.json（省略的字段使用
sqd_config.DEFAULTS 中的默认值，详见 INPUT.md）。
产物：results/sqd_lucj.log（参数、环境信息与完整运行输出）。

各阶段实现分别在 sqd_config / sqd_ccsd / sqd_lucj / sqd_sampling /
sqd_recovery / sqd_optimize，由 sqd_pipeline.run_sqd 串联调度
（每个 batch 对应一个 sqd_worker 进程）。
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
    alpha = parse_sites(args.seed_alpha, "seed_alpha")
    beta = parse_sites(args.seed_beta, "seed_beta")
    if not alpha and not beta:
        raise SystemExit(
            "seeded_reference needs seed_alpha and/or seed_beta in input.json")
    return alpha, beta


def main():
    args = parse_args()

    if not args.log_file.strip():
        raise SystemExit("input.json: log_file must not be empty")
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
                    pressure=args.pressure,
                    one_body=args.one_body,
                    dft_dir=args.dft_dir,
                    parameter_file=args.parameter_file,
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
