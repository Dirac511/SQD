"""阶段 1：运行参数（input.json）与粒子数扇区。

本模块统一定义：
* input.json 的字段模式和默认值（``DEFAULTS``）；
* 参数读取与校验（``parse_args``）；
* 把总空穴数 holes 分解成 (N_up, N_dn)（``resolve_particle_sector``）；
* 运行环境版本与日志抬头文本（``runtime_versions`` / ``format_run_header``）。

所有子程序不接受命令行参数，参数只能来自输入文件。
"""
import json
import os
import sys
from types import SimpleNamespace

DEFAULT_HOLES = 5
DEFAULT_CONFIG = "input.json"
ONE_BODY_CHOICES = ("reduced_dft", "full_dft")
DEFAULTS = {
    "log_file": "results/sqd_lucj.log",
    "hamiltonian": "Hamitonian.py",
    "holes": DEFAULT_HOLES,
    "pressure": 0,
    "one_body": "reduced_dft",
    "dft_dir": "DFT_data",
    "parameter_file": "parameters.txt",
    "n_up": None,
    "n_dn": None,
    "n_reps": 1,
    "seeded_reference": False,
    "seed_alpha": "",
    "seed_beta": "",
    "shots": 200000,
    "n_batches": 1,
    "seed": 42,
    "bond_dim": 64,
    "sampler": "mps",
    "recovery": False,
    "score_iters": 10,
    "score_tol": 1e-3,
    "ext_sqd": False,
    "ext_sqd_coeff_tol": 1e-3,
    "ext_sqd_order": 2,
    "sample_file": "",
}


def default_sample_file(log_path):
    """Save the samples next to the log: ``<log stem>_samples.npz``."""
    return os.path.splitext(log_path)[0] + "_samples.npz"


def load_config(path):
    """Read the run parameters from a JSON object."""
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
    """Read ``input.json``; omitted keys use the defaults in ``DEFAULTS``.

    No command-line options are accepted: every parameter comes from the file.
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        raise SystemExit("不接受命令行参数，请修改 input.json")
    config = load_config(DEFAULT_CONFIG)
    unknown = sorted(set(config) - set(DEFAULTS))
    if unknown:
        raise SystemExit(f"{DEFAULT_CONFIG}: unknown parameters {unknown}")
    params = dict(DEFAULTS)
    params.update(config)
    try:
        params["pressure"] = float(params["pressure"])
    except (TypeError, ValueError):
        raise SystemExit(f"{DEFAULT_CONFIG}: pressure must be a number")
    if params["one_body"] not in ONE_BODY_CHOICES:
        raise SystemExit(
            f"{DEFAULT_CONFIG}: one_body must be one of {ONE_BODY_CHOICES}, "
            f"got {params['one_body']!r}")
    if params["one_body"] == "reduced_dft" and not params["parameter_file"]:
        raise SystemExit(f"{DEFAULT_CONFIG}: parameter_file must not be empty")
    if params["one_body"] == "full_dft" and not params["dft_dir"]:
        raise SystemExit(f"{DEFAULT_CONFIG}: dft_dir must not be empty")
    if params["sampler"] not in ("mps", "sector"):
        raise SystemExit(
            f"{DEFAULT_CONFIG}: sampler must be mps or sector, "
            f"got {params['sampler']!r}")
    params["config"] = DEFAULT_CONFIG
    return SimpleNamespace(**params)


def model_overrides(options):
    """Model kwargs from parsed input.json options, for ``load_model``."""
    return {
        "pressure": options.pressure,
        "one_body": options.one_body,
        "dft_dir": options.dft_dir,
        "parameter_file": options.parameter_file,
    }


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
        raise SystemExit("input.json: shots must be >= 1")
    if n_batches < 1:
        raise SystemExit("input.json: n_batches must be >= 1")
    if ext_sqd and ext_sqd_coeff_tol <= 0:
        raise SystemExit("input.json: ext_sqd_coeff_tol must be > 0")
    if ext_sqd and ext_sqd_order < 1:
        raise SystemExit("input.json: ext_sqd_order must be >= 1")
    if recovery and score_iters < 1:
        raise SystemExit(
            "input.json: score_iters must be >= 1 when recovery is on")
    if score_tol <= 0:
        raise SystemExit("input.json: score_tol must be > 0")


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
        ("pressure", args.pressure),
        ("one_body", args.one_body),
        ("dft_dir", args.dft_dir),
        ("parameter_file", args.parameter_file),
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
