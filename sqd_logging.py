"""Console/log output: ``timestamp | elapsed | message`` on every line."""
import time
import unicodedata
from datetime import datetime

_START = time.monotonic()


def display_width(text):
    """Terminal display width (CJK/full-width characters count as 2)."""
    return sum(2 if unicodedata.east_asian_width(character) in ("W", "F")
               else 1 for character in text)


def _prefix():
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    seconds = time.monotonic() - _START
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, rest = divmod(rest, 60)
    elapsed = (f"{int(days):02d}-{int(hours):02d}:{int(minutes):02d}:"
               f"{rest:06.3f}")
    return f"{stamp} | {elapsed}"


def log_line(text=""):
    """Print one line with the wall clock and the elapsed time."""
    print(f"{_prefix()} | {text}", flush=True)


def log_block(text):
    """Print a multi-line block, one prefix per line."""
    for line in text.splitlines():
        if line:
            log_line(line)
        else:
            print(flush=True)


def log_section(title):
    """Print a section header."""
    print(flush=True)
    log_line(f"===== {title} =====")


def log_value(label, value):
    """Print one aligned ``label : value`` line."""
    padding = " " * max(0, 20 - display_width(label))
    log_line(f"  {label}{padding}: {value}")
