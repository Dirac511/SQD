"""Stage 1: run parameters and particle-number sector.

This module owns the CLI/JSON schema (``build_parser``/``parse_args``) and the
hole-count to (N_up, N_dn) mapping (``resolve_particle_sector``), so a run can
be described and validated before any expensive work starts.
"""
import argparse
import json
import os
import sys

DEFAULT_HOLES = 5
DEFAULT_CONFIG = "input.json"


def default_sample_file(log_path):
    """Save the samples next to the log: ``<log stem>_samples.npz``."""
    return os.path.splitext(log_path)[0] + "_samples.npz"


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

    # Model and particle sector.
    parser.add_argument("--hamiltonian", default="Hamitonian.py",
                        help="path of the Hamiltonian module, which must "
                             "define N_ORB and build_hamiltonian")
    parser.add_argument("--holes", type=int, default=DEFAULT_HOLES,
                        help="total number of holes")
    parser.add_argument("--n-up", type=int, default=None,
                        help="spin-up holes (default: derived from --holes)")
    parser.add_argument("--n-dn", type=int, default=None,
                        help="spin-down holes (default: derived from --holes)")

    # Reference and circuit: what the samples are drawn from.
    parser.add_argument("--n-reps", type=int, default=1,
                        help="number of LUCJ layers")
    parser.add_argument("--seeded-reference", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="start UHF from the seed_alpha/seed_beta pattern "
                             "(broken symmetry) instead of the default "
                             "reference")
    parser.add_argument("--seed-alpha", default="",
                        help="alpha hole sites of the broken-symmetry seed, "
                             "e.g. 0,1,2")
    parser.add_argument("--seed-beta", default="",
                        help="beta hole sites of the broken-symmetry seed, "
                             "e.g. 2,3")

    # Sampling.
    parser.add_argument("--shots", type=int, default=200000,
                        help="samples per batch; the total is "
                             "shots * n_batches")
    parser.add_argument("--n-batches", type=int, default=1,
                        help="number of independent sampling runs, and the "
                             "number of sampling processes; set it to the "
                             "allocated core count")
    parser.add_argument("--seed", type=int, default=42,
                        help="sampling seed; batch i uses seed + i")
    parser.add_argument("--bond-dim", type=int, default=64,
                        help="maximum Aer MPS bond dimension; a bond that "
                             "reaches it is truncating, which is logged and "
                             "the run continues")
    parser.add_argument(
        "--sampler", choices=("mps", "sector"), default="mps",
        help="how the circuit is sampled. 'mps' runs Aer one process per "
             "batch with every bond capped at --bond-dim, so the shots come "
             "from whatever that cap leaves. 'sector' builds the exact "
             "statevector of the (N_up,N_dn) sector: nothing is truncated "
             "and every shot is drawn from the circuit distribution; the "
             "cost is linear in the sector dimension (26.9 GiB at 24 "
             "orbitals / 10 holes)")

    # Configuration recovery; off by default, where bad shots are dropped.
    parser.add_argument("--recovery", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="repair out-of-sector shots and iterate; off by "
                             "default, where they are post-selected away")
    parser.add_argument("--score-iters", type=int, default=10,
                        help="number of self-consistent recovery iterations; "
                             "only used when --recovery is on")
    parser.add_argument("--score-tol", type=float, default=1e-3,
                        help="recovery stops when the energy of consecutive "
                             "iterations changes less than this")

    # ext-SQD expansion.
    parser.add_argument(
        "--ext-sqd", action=argparse.BooleanOptionalAction, default=False,
        help="enable the single-pass ext-SQD excitation expansion")
    parser.add_argument(
        "--ext-sqd-coeff-tol", type=float, default=1e-3,
        help="drop the SQD configurations with |amplitude| below this "
             "threshold before applying the excitations")
    parser.add_argument(
        "--ext-sqd-order", type=int, default=2,
        help="maximum excitation order (2 = singles + doubles)")

    # Output and sample reuse.
    parser.add_argument("--log-file", default="results/sqd_lucj.log",
                        help="path of the run log; parent directories are "
                             "created when missing")
    parser.add_argument("--sample-file", default="",
                        help="empty saves the raw samples next to the log as "
                             "<log stem>_samples.npz; a path loads them, skips "
                             "HF/CCSD and sampling, and reruns the projection "
                             "and ext-SQD")
    return parser


def parse_sites(value, label):
    """``"0,1,2"`` or ``[0, 1, 2]`` -> ``(0, 1, 2)``; empty -> ``()``."""
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
    else:
        items = list(value)
    try:
        return tuple(int(item) for item in items if str(item).strip())
    except (TypeError, ValueError) as error:
        raise SystemExit(f"{label}: {error}") from error


def sites_text(value):
    """Render a seed list for the log."""
    if value is None or value == "":
        return "-"
    if isinstance(value, str):
        return value
    return ",".join(str(item) for item in value)


def parse_args(argv=None):
    """Parse CLI options; ``input.json`` is required.

    A different config file can be passed as the first positional argument.
    CLI options override values from the file; omitted keys use the built-in
    defaults documented in INPUT.md.
    """
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    # First pass: only locate the config file, before any default applies.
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
    # The JSON object supplies the defaults; parsing again lets an explicit
    # CLI option win over its file value.
    parser.set_defaults(**config)
    args = parser.parse_args(argv)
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


def validate_run_parameters(*, shots, n_batches, ext_sqd,
                            ext_sqd_coeff_tol, ext_sqd_order,
                            score_iters, score_tol, recovery):
    """Validate run options before any expensive work starts."""
    if shots < 1:
        raise SystemExit("--shots must be >= 1")
    if n_batches < 1:
        raise SystemExit("--n-batches must be >= 1")
    if ext_sqd and ext_sqd_coeff_tol <= 0:
        raise SystemExit("--ext-sqd-coeff-tol must be > 0")
    if ext_sqd and ext_sqd_order < 1:
        raise SystemExit("--ext-sqd-order must be >= 1")
    if recovery and score_iters < 1:
        raise SystemExit("--score-iters must be >= 1 when --recovery is on")
    if score_tol <= 0:
        raise SystemExit("--score-tol must be > 0")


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
    environment["omp_threads"] = os.environ.get("OMP_NUM_THREADS", "auto")
    return environment


def format_run_header(args, log_path, environment):
    """Build the aligned parameter/environment block of the run log."""
    if args.n_up is not None and args.n_dn is not None:
        sector = f"({args.n_up}, {args.n_dn})"
    else:
        sector = "auto (derived from holes)"

    rows = [
        ("config", args.config or "-"),
        ("log", log_path),
        ("hamiltonian", args.hamiltonian),
        ("holes", args.holes),
        ("sector", sector),
        ("n_up", args.n_up if args.n_up is not None else "auto"),
        ("n_dn", args.n_dn if args.n_dn is not None else "auto"),
        ("shots_per_batch", args.shots),
        ("n_batches", args.n_batches),
        ("seed", args.seed),
        ("n_reps", args.n_reps),
        ("bond_dim", args.bond_dim),
        ("sampler", args.sampler),
        ("recovery", "on" if args.recovery else "off"),
        ("score_iters", args.score_iters),
        ("score_tol", args.score_tol),
        ("seeded_reference", "on" if args.seeded_reference else "off"),
        ("seed_alpha", sites_text(args.seed_alpha)),
        ("seed_beta", sites_text(args.seed_beta)),
        ("sample_file", args.sample_file or
                        f"auto ({default_sample_file(args.log_file)})"),
        ("ext_sqd", "on" if args.ext_sqd else "off"),
        ("ext_sqd_coeff_tol", args.ext_sqd_coeff_tol),
        ("ext_sqd_order", args.ext_sqd_order),
    ]
    width = max(len(name) for name, _ in rows)
    lines = ["Run parameters"]
    lines.extend(f"  {name:<{width}} : {value}" for name, value in rows)
    lines.extend(["", "Runtime environment"])

    environment_width = max(len(name) for name in environment)
    for name, value in environment.items():
        shown_value = "not installed" if value is None else value
        lines.append(f"  {name:<{environment_width}} : {shown_value}")

    return "\n".join(lines)
