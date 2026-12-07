"""Stage 1: run parameters, particle-number sector, and model loading.

This module owns the CLI/JSON schema (``build_parser``/``parse_args``), the
hole-count to (N_up, N_dn) mapping (``resolve_particle_sector``), and
re-exports ``load_model`` from ``model``, so a run can be described
and validated before any expensive work starts.
"""
import argparse
import json
import os
import sys
from datetime import datetime

from model import load_model  # re-exported for the pipeline
from sqd_logging import LOG_LINE_WIDTH

DEFAULT_HOLES = 5
DEFAULT_CONFIG = "input.json"


def load_config(path):
    """Read run parameters (JSON object); keys match CLI option names."""
    try:
        with open(path, encoding="utf-8") as config_file:
            config = json.load(config_file)
    except FileNotFoundError:
        raise SystemExit(f"Input file not found: {path}")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path}: JSON parse error ({exc})")
    if not isinstance(config, dict):
        raise SystemExit(f"{path}: top-level JSON must be an object")
    return config


def build_parser():
    """Define the command-line interface; its names are the JSON keys."""
    parser = argparse.ArgumentParser(
        description="LUCJ + SQD for the La3Ni2O7 p-d model")
    parser.add_argument(
        "config", nargs="?",
        help="input JSON (default: input.json); required")
    parser.add_argument("--hamiltonian", default="Hamitonian.py",
                        help="path of the Hamiltonian module, which must "
                             "define N_ORB and build_hamiltonian")
    parser.add_argument("--reference", choices=("rhf", "uhf"), default="uhf",
                        help="HF/CCSD reference: uhf (default, one-shot "
                             "UCCSD) or rhf (with uhf retry)")
    parser.add_argument("--holes", type=int, default=DEFAULT_HOLES)
    parser.add_argument("--n-up", type=int, default=None)
    parser.add_argument("--n-dn", type=int, default=None)
    parser.add_argument("--shots", type=int, default=200000)
    parser.add_argument("--n-batches", type=int, default=1,
                        help="number of independent sampling runs, and the "
                             "number of sampling processes; set it to the "
                             "allocated core count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-file", default="results/sqd_lucj.log",
                        help="path of the run log; parent directories are "
                             "created when missing")
    parser.add_argument("--n-reps", type=int, default=1,
                        help="number of LUCJ layers")
    parser.add_argument("--bond-dim", type=int, default=64,
                        help="maximum Aer MPS bond dimension")
    parser.add_argument(
        "--ext-sqd", action=argparse.BooleanOptionalAction, default=False,
        help="enable ext-SQD excitation subspace expansion")
    parser.add_argument("--ext-sqd-iters", type=int, default=5,
                        help="maximum number of ext-SQD rounds")
    parser.add_argument(
        "--ext-sqd-seeds", type=int, default=128,
        help="number of CI-heavy determinants used as seeds per round")
    parser.add_argument(
        "--ext-sqd-order", type=int, default=2,
        help="maximum excitation order (2 = singles + doubles)")
    parser.add_argument("--ext-sqd-tol", type=float, default=1e-5,
                        help="energy convergence threshold for ext-SQD")
    return parser


def parse_args(argv=None):
    """Parse CLI options; ``input.json`` is required.

    A different config file can be passed as the first positional argument.
    CLI options override values from the file; omitted keys use the built-in
    defaults documented in INPUT.md.
    """
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = args.config or DEFAULT_CONFIG
    if not os.path.exists(config_path):
        raise SystemExit(
            f"Config file not found: {config_path}; "
            f"the run requires input.json")

    config = load_config(config_path)
    # Argument dest names are exactly the accepted JSON keys.
    known_keys = {action.dest for action in parser._actions}
    unknown_keys = set(config) - known_keys
    if unknown_keys:
        raise SystemExit(
            f"{config_path}: unknown parameters {sorted(unknown_keys)}")
    parser.set_defaults(**config)
    args = parser.parse_args(argv)     # explicit CLI options still win
    args.config = config_path

    return args


def resolve_particle_sector(holes, n_orb, n_up=None, n_dn=None):
    """Return (N_up, N_dn) for a hole count, filling an unspecified spin."""
    if not (0 <= holes <= 2 * n_orb):
        raise SystemExit(
            f"Number of holes {holes} is outside [0, {2 * n_orb}]")

    if n_up is None and n_dn is None:
        n_dn = holes // 2
        n_up = holes - n_dn
    elif n_up is None:
        n_up = holes - n_dn
    elif n_dn is None:
        n_dn = holes - n_up

    if not (0 <= n_up <= n_orb and 0 <= n_dn <= n_orb):
        raise SystemExit(
            f"Invalid sector (N_up,N_dn)=({n_up},{n_dn}): each spin count "
            f"must be within [0,{n_orb}]")
    if n_up + n_dn != holes:
        raise SystemExit(
            f"Sector (N_up,N_dn)=({n_up},{n_dn}) does not match holes={holes}")
    return n_up, n_dn


def validate_run_parameters(*, shots, n_batches, reference, ext_sqd,
                            ext_sqd_iters, ext_sqd_seeds, ext_sqd_order):
    """Validate run options before any expensive work starts."""
    if shots < 1:
        raise SystemExit("--shots must be >= 1")
    if n_batches < 1:
        raise SystemExit("--n-batches must be >= 1")
    if reference not in ("rhf", "uhf"):
        raise SystemExit("--reference must be 'rhf' or 'uhf'")
    if ext_sqd and ext_sqd_iters < 1:
        raise SystemExit("--ext-sqd-iters must be >= 1")
    if ext_sqd and ext_sqd_seeds < 1:
        raise SystemExit("--ext-sqd-seeds must be >= 1")
    if ext_sqd and ext_sqd_order < 1:
        raise SystemExit("--ext-sqd-order must be >= 1")


def runtime_versions():
    """Record the actual runtime environment for reproducibility."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    packages = ("numpy", "scipy", "qiskit", "qiskit-aer", "ffsim", "pyscf")
    environment = {"python": platform.python_version()}
    for package in packages:
        try:
            environment[package] = version(package)
        except PackageNotFoundError:
            environment[package] = None
    return environment


def format_run_header(args, log_path, environment):
    """Build an aligned, human-readable parameter/environment log block."""
    if args.n_up is not None and args.n_dn is not None:
        sector = f"({args.n_up}, {args.n_dn})"
    else:
        sector = "auto (derived from holes)"

    rows = [
        ("config", args.config or "-"),
        ("log", log_path),
        ("hamiltonian", args.hamiltonian),
        ("reference", args.reference),
        ("holes", args.holes),
        ("sector", sector),
        ("n_up", args.n_up if args.n_up is not None else "auto"),
        ("n_dn", args.n_dn if args.n_dn is not None else "auto"),
        ("shots_per_batch", args.shots),
        ("n_batches", args.n_batches),
        ("seed", args.seed),
        ("n_reps", args.n_reps),
        ("bond_dim", args.bond_dim),
        ("ext_sqd", "on" if args.ext_sqd else "off"),
        ("ext_sqd_iters", args.ext_sqd_iters),
        ("ext_sqd_seeds", args.ext_sqd_seeds),
        ("ext_sqd_order", args.ext_sqd_order),
        ("ext_sqd_tol", args.ext_sqd_tol),
    ]
    width = max(len(name) for name, _ in rows)
    lines = [
        "",
        "=" * LOG_LINE_WIDTH,
        f"LUCJ + SQD run log  {datetime.now():%Y-%m-%d %H:%M:%S}",
        "=" * LOG_LINE_WIDTH,
        "Run parameters",
        "-" * LOG_LINE_WIDTH,
    ]
    lines.extend(f"  {name:<{width}} : {value}" for name, value in rows)
    lines.extend(["", "Runtime environment", "-" * LOG_LINE_WIDTH])

    environment_width = max(len(name) for name in environment)
    for name, value in environment.items():
        shown_value = "not installed" if value is None else value
        lines.append(f"  {name:<{environment_width}} : {shown_value}")
    lines.append("=" * LOG_LINE_WIDTH)

    return "\n".join(lines)
