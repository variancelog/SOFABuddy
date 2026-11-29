"""
Reflection gate: removes rig-reflection ripple from the diffuse-field spectrum.

Measured HRTF sets contain reflections from the measurement rig that arrive
more than about 1.6 ms after the direct sound. In the direction-averaged power
spectrum they show up as ripple with a constant period in linear Hz. The
direction-averaged power spectrum is the Fourier transform of the mean
autocorrelation, so a reflection at delay tau is a peak at lag +/- tau. Zeroing
the autocorrelation beyond the gate length (with a raised-cosine taper) and
transforming back removes that ripple while leaving the smooth, short-lag
structure of the head and pinna alone.

The gated spectrum is blended with the original in dB by a frequency weight
that is 0 below fade_in_start_hz, rises to 1 at fade_in_end_hz (raised cosine
over log-frequency), falls back to 0 between fade_out_start_hz and
fade_out_end_hz, and is 0 above. The gate misbehaves below about 500 Hz on some
datasets and above about 16 kHz on band-limited ones, so it is faded out there.

numpy only (the backend scripts import this without scipy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GATE_MS_RANGE = (0.5, 10.0)
FADE_HZ_RANGE = (20.0, 48000.0)

# Lag window: flat up to LAG_FLAT_FRACTION * T, raised-cosine to 0 at LAG_END_FRACTION * T.
LAG_FLAT_FRACTION = 0.75
LAG_END_FRACTION = 1.25

# Non-positive bins of the gated power spectrum are raised to this fraction of
# the curve's maximum before converting to dB.
_POWER_FLOOR = 1e-12


@dataclass(frozen=True)
class ReflectionGateParams:
    """Parameters of the reflection gate. Defaults are the shipped ones.

    Keep in sync with dfhrtf.advanced.reflection_gate* in default_settings.json,
    the --reflection-gate* defaults in generate_dfhrtf.py and the fallbacks in
    dfhrtf_processor.py (tests/test_defaults_parity.py).
    """

    enabled: bool = True
    gate_ms: float = 1.6
    fade_in_start_hz: float = 400.0
    fade_in_end_hz: float = 600.0
    fade_out_start_hz: float = 16000.0
    fade_out_end_hz: float = 18000.0

    def __post_init__(self):
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ValueError(f"enabled must be a bool, got {self.enabled!r}")

        def check(name, rng):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
            if not rng[0] <= v <= rng[1]:
                raise ValueError(f"{name} must be in [{rng[0]}, {rng[1]}], got {v!r}")

        check("gate_ms", GATE_MS_RANGE)
        for name in ("fade_in_start_hz", "fade_in_end_hz",
                     "fade_out_start_hz", "fade_out_end_hz"):
            check(name, FADE_HZ_RANGE)
        if self.fade_in_start_hz >= self.fade_in_end_hz:
            raise ValueError(
                f"fade_in_start_hz ({self.fade_in_start_hz!r}) must be below "
                f"fade_in_end_hz ({self.fade_in_end_hz!r})")
        if self.fade_out_start_hz >= self.fade_out_end_hz:
            raise ValueError(
                f"fade_out_start_hz ({self.fade_out_start_hz!r}) must be below "
                f"fade_out_end_hz ({self.fade_out_end_hz!r})")
        if self.fade_in_end_hz > self.fade_out_start_hz:
            raise ValueError(
                f"fade_in_end_hz ({self.fade_in_end_hz!r}) must not exceed "
                f"fade_out_start_hz ({self.fade_out_start_hz!r})")


def _ramp(freqs, start_hz, end_hz):
    """0 below start_hz, 1 above end_hz, raised cosine over log-frequency between."""
    f = np.asarray(freqs, dtype=np.float64)
    out = np.zeros_like(f)
    out[f >= end_hz] = 1.0
    mid = (f > start_hz) & (f < end_hz)
    t = np.log(f[mid] / start_hz) / np.log(end_hz / start_hz)
    out[mid] = 0.5 * (1.0 - np.cos(np.pi * t))
    return out


def gate_weights(freqs, params):
    """Blend weight w(f) in [0, 1] for each frequency (see module docstring)."""
    return (_ramp(freqs, params.fade_in_start_hz, params.fade_in_end_hz)
            * (1.0 - _ramp(freqs, params.fade_out_start_hz, params.fade_out_end_hz)))


def reflection_gate_db(db, fs, n_fft, params):
    """Gate the diffuse-field spectrum *db* (dB, shape (receivers, n_fft//2+1) or
    1-D, full rfft grid including DC) and return a new array of the same shape.

    Returns *db* itself when params.enabled is False.
    """
    if not params.enabled:
        return db
    db = np.asarray(db, dtype=np.float64)
    n_bins = n_fft // 2 + 1
    if db.shape[-1] != n_bins:
        raise ValueError(f"db has {db.shape[-1]} bins, expected n_fft//2+1 = {n_bins}")

    power = 10.0 ** (db / 10.0)
    r = np.fft.irfft(power, n_fft, axis=-1)          # mean autocorrelation

    k = np.arange(n_fft)
    lag = np.minimum(k, n_fft - k) / float(fs)       # |lag| in seconds
    t = params.gate_ms / 1000.0
    lo, hi = LAG_FLAT_FRACTION * t, LAG_END_FRACTION * t
    lag_w = np.where(lag <= lo, 1.0,
                     np.where(lag >= hi, 0.0, 0.5 * (1.0 + np.cos(np.pi * (lag - lo) / (hi - lo)))))

    gated = np.fft.rfft(r * lag_w, axis=-1).real
    peak = gated.max(axis=-1, keepdims=True)
    gated = np.maximum(gated, _POWER_FLOOR * peak)
    gated_db = 10.0 * np.log10(gated)

    w = gate_weights(np.fft.rfftfreq(n_fft, d=1.0 / fs), params)
    return np.where(w > 0.0, db + w * (gated_db - db), db)
