"""Configuration analysis of the SQD and ext-SQD eigenstates.

Both stages end in a normalized eigenvector over a fixed determinant space.
This report says where the weight sits - how many configurations carry
50/90/95/99% of it, how many reach the amplitude cuts, and which
configurations lead by occupation - so the sampled space and the expanded
space can be compared line by line.
"""
import numpy as np

from model import spin_orbital_bit
from sqd_logging import log_section, log_value

WEIGHT_LEVELS = (0.5, 0.9, 0.95, 0.99, 0.999)
AMPLITUDE_CUTS = (1e-1, 1e-2, 1e-3)


def format_configuration(determinant, n_orb):
    """Occupation string of one determinant, alpha then beta."""
    parts = []
    for spin, label in ((0, "a"), (1, "b")):
        sites = [str(orbital) for orbital in range(n_orb)
                 if int(determinant) & spin_orbital_bit(orbital, spin)]
        parts.append(f"{label}:{','.join(sites) if sites else '-'}")
    return " ".join(parts)


def weight_summary(amplitudes):
    """Weight distribution of a normalized eigenvector.

    ``levels`` counts the configurations needed to reach each cumulative
    weight, ``cuts`` counts the amplitudes at or above each cut, and
    ``effective`` is the participation ratio 1/sum(w^2): the number of
    configurations the weight is effectively spread over.
    """
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    weight = amplitudes ** 2
    total = float(weight.sum())
    if total <= 0.0:
        raise ValueError("eigenvector carries no weight")
    ordered = np.sort(weight)[::-1]
    cumulative = np.cumsum(ordered)
    return {
        "dim": int(weight.size),
        "max_amplitude": float(np.sqrt(ordered[0] / total)),
        "levels": {level: int(np.searchsorted(cumulative, level * total) + 1)
                   for level in WEIGHT_LEVELS},
        "cuts": {cut: int(np.count_nonzero(np.abs(amplitudes) >= cut))
                 for cut in AMPLITUDE_CUTS},
        "effective": float(total ** 2 / float(np.dot(weight, weight))),
    }


def log_configuration_analysis(heading, determinants, amplitudes, n_orb,
                               leading=5):
    """Print the weight distribution and the leading configurations.

    Returns the summary with a ``leading`` list, or ``None`` when there is
    no eigenvector to analyse.
    """
    log_section(heading)
    determinants = np.asarray(determinants, dtype=np.int64)
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    if determinants.size == 0 or amplitudes.size != determinants.size:
        log_value("space", f"dim={determinants.size:,}, "
                           "no eigenvector to analyse")
        return None

    summary = weight_summary(amplitudes)
    log_value("space", f"dim={summary['dim']:,}")
    log_value("amplitude", f"max |c|={summary['max_amplitude']:.4f}, " + ", ".join(
        f">= {cut:g}: {summary['cuts'][cut]:,}" for cut in AMPLITUDE_CUTS))
    log_value("weight", ", ".join(
        f"{100 * level:g}% in {summary['levels'][level]:,}"
        for level in WEIGHT_LEVELS))
    log_value("effective", f"{summary['effective']:,.0f} configurations "
                           f"({100 * summary['effective'] / summary['dim']:.2f}% "
                           "of the space, 1/sum w^2)")

    magnitude = np.abs(amplitudes)
    count = min(leading, magnitude.size)
    top = np.argpartition(magnitude, -count)[-count:]
    top = top[np.argsort(magnitude[top])[::-1]]
    total = float(np.dot(amplitudes, amplitudes))
    entries = []
    for rank, index in enumerate(top, start=1):
        share = float(magnitude[index] ** 2 / total)
        occupation = format_configuration(determinants[index], n_orb)
        log_value(f"leading {rank}/{count}",
                  f"|c|={magnitude[index]:.4f} ({100 * share:5.2f}%), "
                  f"{occupation}")
        entries.append({"determinant": int(determinants[index]),
                        "amplitude": float(magnitude[index]),
                        "weight": share, "occupation": occupation})
    summary["leading"] = entries
    return summary
