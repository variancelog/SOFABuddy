"""Reflection gate (core/reflection_gate.py): headless, synthetic spectra only."""

import json

import numpy as np
import pytest

import core.config as C
from core.reflection_gate import ReflectionGateParams, gate_weights, reflection_gate_db

FS = 48000.0
N_FFT = 16384
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / FS)


def _band(lo, hi):
    return (FREQS >= lo) & (FREQS <= hi)


def _smooth_envelope_db():
    """Broad Gaussians in dB on the rfft grid (a stand-in for a head response)."""
    lf = np.log2(np.maximum(FREQS, 1.0) / 3000.0)
    return (4.0 * np.exp(-(lf / 0.8) ** 2) + 2.0 * np.exp(-((lf + 2.0) / 1.0) ** 2)
            - 3.0 * np.exp(-((lf - 1.5) / 0.5) ** 2))


def _with_reflection(tau_s, a=0.1):
    """dB spectrum of h = delta + a*delta(t - tau) times a smooth power envelope.

    Power of (1 + a e^{-j w tau}) is 1 + a^2 + 2 a cos(w tau): ripple of period
    1/tau in Hz."""
    ripple = 1.0 + a * a + 2.0 * a * np.cos(2.0 * np.pi * FREQS * tau_s)
    db = 10.0 * np.log10(ripple) + _smooth_envelope_db()
    return db[None, :], 10.0 * np.log10(ripple)


def _ripple_pp(x, lo, hi):
    m = _band(lo, hi)
    return float(np.ptp(x[m]))


# --- identity cases -------------------------------------------------------

def test_disabled_gate_returns_input_unchanged():
    db = _with_reflection(3e-3)[0]
    out = reflection_gate_db(db, FS, N_FFT, ReflectionGateParams(enabled=False))
    assert np.array_equal(out, db)


def test_zero_weight_everywhere_is_identity():
    # Fades entirely above Nyquist: w is 0 on every bin of the grid.
    p = ReflectionGateParams(fade_in_start_hz=30000.0, fade_in_end_hz=31000.0,
                             fade_out_start_hz=32000.0, fade_out_end_hz=33000.0)
    db = _with_reflection(3e-3)[0]
    assert np.array_equal(reflection_gate_db(db, FS, N_FFT, p), db)


def test_smooth_spectrum_is_barely_changed():
    lf = np.log2(np.maximum(FREQS, 1.0) / 3000.0)      # broad (>= 1 octave wide) bumps only
    db = (4.0 * np.exp(-(lf / 1.2) ** 2) + 2.0 * np.exp(-((lf + 1.0) / 1.5) ** 2)
          - 3.0 * np.exp(-((lf - 1.5) / 1.0) ** 2))[None, :]
    out = reflection_gate_db(db, FS, N_FFT, ReflectionGateParams())
    assert np.max(np.abs(out - db)[:, _band(600, 16000)]) < 0.01


def test_output_equals_input_outside_the_fades():
    p = ReflectionGateParams()
    db = _with_reflection(3e-3)[0]
    out = reflection_gate_db(db, FS, N_FFT, p)
    outside = (FREQS <= p.fade_in_start_hz) | (FREQS >= p.fade_out_end_hz)
    assert outside.any() and np.array_equal(out[:, outside], db[:, outside])


def test_input_is_not_modified_and_1d_input_works():
    db = _with_reflection(3e-3)[0]
    before = db.copy()
    out2d = reflection_gate_db(db, FS, N_FFT, ReflectionGateParams())
    assert np.array_equal(db, before)
    out1d = reflection_gate_db(db[0], FS, N_FFT, ReflectionGateParams())
    assert out1d.shape == db[0].shape and np.allclose(out1d, out2d[0])


# --- the point of the gate ------------------------------------------------

def test_late_reflection_ripple_is_removed():
    db, ripple_db = _with_reflection(3e-3)
    out = reflection_gate_db(db, FS, N_FFT, ReflectionGateParams())
    before = _ripple_pp(db[0] - _smooth_envelope_db(), 1000, 10000)
    after = _ripple_pp(out[0] - _smooth_envelope_db(), 1000, 10000)
    assert before > 1.0               # the synthetic ripple is real (about 1.7 dB p-p)
    assert after < 0.05 * before


def test_early_reflection_is_preserved():
    db, _ = _with_reflection(0.3e-3)
    out = reflection_gate_db(db, FS, N_FFT, ReflectionGateParams())
    env = _smooth_envelope_db()
    before = _ripple_pp(db[0] - env, 1000, 10000)
    after = _ripple_pp(out[0] - env, 1000, 10000)
    assert after > 0.95 * before


# --- weights ---------------------------------------------------------------

def test_gate_weights_shape():
    p = ReflectionGateParams()
    f = np.array([0.0, 100.0, 400.0, 500.0, 600.0, 5000.0, 16000.0, 17000.0, 18000.0, 22000.0])
    w = gate_weights(f, p)
    assert w[0] == 0 and w[1] == 0 and w[2] == 0
    assert 0 < w[3] < 1 and w[4] == 1 and w[5] == 1 and w[6] == 1
    assert 0 < w[7] < 1 and w[8] == 0 and w[9] == 0
    # raised cosine over log-frequency: half way (geometric mean) is 0.5
    assert gate_weights(np.array([np.sqrt(400.0 * 600.0)]), p)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("fs", [44100.0, 32000.0])
def test_fade_out_above_nyquist_does_not_crash(fs):
    # defaults put fade_out_end at 18 kHz: above Nyquist for fs=32000 (16 kHz)
    n = 8192
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    db = (3.0 * np.exp(-(np.log2(np.maximum(f, 1.0) / 3000.0) / 0.8) ** 2))[None, :]
    out = reflection_gate_db(db, fs, n, ReflectionGateParams(fade_out_start_hz=30000.0,
                                                             fade_out_end_hz=40000.0))
    assert out.shape == db.shape and np.all(np.isfinite(out))
    out = reflection_gate_db(db, fs, n, ReflectionGateParams())
    assert np.all(np.isfinite(out))


def test_wrong_bin_count_raises():
    with pytest.raises(ValueError):
        reflection_gate_db(np.zeros((2, 100)), FS, N_FFT, ReflectionGateParams())


# --- params validation -------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {"gate_ms": 0.4}, {"gate_ms": 10.5}, {"gate_ms": float("nan")}, {"gate_ms": "1.6"},
    {"enabled": 1},
    {"fade_in_start_hz": 600.0, "fade_in_end_hz": 600.0},
    {"fade_in_start_hz": 700.0},                                  # start above end
    {"fade_out_start_hz": 18000.0, "fade_out_end_hz": 16000.0},
    {"fade_in_end_hz": 17000.0},                                  # past fade_out_start
    {"fade_in_start_hz": 5.0},
    {"fade_out_end_hz": 60000.0},
])
def test_bad_params_raise(kw):
    with pytest.raises(ValueError):
        ReflectionGateParams(**kw)


def test_fade_in_end_may_equal_fade_out_start():
    ReflectionGateParams(fade_in_end_hz=600.0, fade_out_start_hz=600.0, fade_out_end_hz=900.0)


# --- settings / CLI plumbing ------------------------------------------------

_GATE_SETTINGS = [
    ("reflection_gate_ms", 3.0, 50.0),
    ("reflection_gate_fade_in_start_hz", 300.0, 1.0),
    ("reflection_gate_fade_in_end_hz", 700.0, 99999.0),
    ("reflection_gate_fade_out_start_hz", 15000.0, 1.0),
    ("reflection_gate_fade_out_end_hz", 19000.0, 99999.0),
]


def test_gate_is_on_by_default_in_factory_settings():
    adv = C.load_defaults()["dfhrtf"]["advanced"]
    assert adv["reflection_gate"] is True and adv["reflection_gate_ms"] == 1.6


@pytest.mark.parametrize("key, good, bad", _GATE_SETTINGS)
def test_config_validation_per_gate_key(key, good, bad):
    cfg = C.load_defaults()
    cfg["dfhrtf"]["advanced"][key] = good
    out, warns = C.validate(cfg)
    assert out["dfhrtf"]["advanced"][key] == good and not warns

    cfg = C.load_defaults()
    cfg["dfhrtf"]["advanced"][key] = bad
    out, warns = C.validate(cfg)
    assert out["dfhrtf"]["advanced"][key] != bad and any(key in w for w in warns)


def test_config_rejects_misordered_fades_and_reverts_all_four():
    cfg = C.load_defaults()
    adv = cfg["dfhrtf"]["advanced"]
    adv["reflection_gate_fade_in_start_hz"] = 1000.0   # above fade_in_end (600)
    out, warns = C.validate(cfg)
    dflt = C.load_defaults()["dfhrtf"]["advanced"]
    for k in ("fade_in_start_hz", "fade_in_end_hz", "fade_out_start_hz", "fade_out_end_hz"):
        assert out["dfhrtf"]["advanced"]["reflection_gate_" + k] == dflt["reflection_gate_" + k]
    assert any("reflection_gate_fade" in w for w in warns)


def test_old_user_settings_file_gets_the_gate_on(tmp_path):
    user = tmp_path / "user_settings.json"
    user.write_text(json.dumps({"schema_version": 2, "dfhrtf": {"advanced": {"n_fft": 8192}}}))
    cfg, _ = C.load_merged(user)
    adv = cfg["dfhrtf"]["advanced"]
    assert adv["reflection_gate"] is True and adv["reflection_gate_ms"] == 1.6


def test_cli_flags_build_the_params():
    from core.scripts.generate_dfhrtf import build_parser, reflection_gate_params_from_args
    parse = build_parser().parse_args
    assert reflection_gate_params_from_args(parse([])) == ReflectionGateParams()
    assert not reflection_gate_params_from_args(parse(["--no-reflection-gate"])).enabled
    p = reflection_gate_params_from_args(parse([
        "--reflection-gate", "--reflection-gate-ms", "2.5",
        "--reflection-gate-fade-in-start-hz", "300", "--reflection-gate-fade-in-end-hz", "700",
        "--reflection-gate-fade-out-start-hz", "15000", "--reflection-gate-fade-out-end-hz", "19000"]))
    assert p == ReflectionGateParams(True, 2.5, 300.0, 700.0, 15000.0, 19000.0)


def test_cli_rejects_out_of_range_gate_values():
    from core.scripts.generate_dfhrtf import build_parser, reflection_gate_params_from_args
    ns = build_parser().parse_args(["--reflection-gate-ms", "99"])
    with pytest.raises(ValueError):
        reflection_gate_params_from_args(ns)


def test_manifest_style_namespace_without_gate_keys_means_gate_off():
    from types import SimpleNamespace
    from core.scripts.generate_dfhrtf import reflection_gate_params_from_args
    assert not reflection_gate_params_from_args(SimpleNamespace()).enabled
