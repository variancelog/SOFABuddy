"""Output HRIR length for SOFA mastering ("Auto" / "Manual").

The length an HRIR needs is set by time (about 10.7 ms), not by samples, so Auto
scales it with the output sample rate.  Longer outputs cost no latency: the
arrival stays at the same sample (onset_buffer).  Pure Python, so the UI and
sofa_processor can both import it cheaply.
"""
import math

MODES = ("Auto", "Manual")
_BASE_LENGTH = 512
_BASE_RATE = 48000


def auto_hrir_length(fs) -> int:
    """512 samples at 44.1/48 kHz, 1024 at 96 kHz (512 * ceil(fs / 48000))."""
    return _BASE_LENGTH * max(1, math.ceil(float(fs) / _BASE_RATE))


def resolve_hrir_length(mode, manual_value, fs) -> int:
    """Length to use for a job at sample rate *fs*; Manual ignores *fs*."""
    if str(mode) == "Manual":
        return int(manual_value)
    return auto_hrir_length(fs)
