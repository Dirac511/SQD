"""Aligned console/log output helpers shared by the SQD modules."""
import unicodedata

LOG_LINE_WIDTH = 80


def display_width(text):
    """Terminal display width (CJK/full-width characters count as 2)."""
    return sum(2 if unicodedata.east_asian_width(character) in ("W", "F")
               else 1 for character in text)


def log_section(title):
    """Print a section header."""
    print(f"\n{'=' * LOG_LINE_WIDTH}\n{title}\n{'-' * LOG_LINE_WIDTH}",
          flush=True)


def log_value(label, value):
    """Print one aligned ``label : value`` line."""
    padding = " " * max(0, 20 - display_width(label))
    print(f"  {label}{padding}: {value}", flush=True)
