"""DFEQ top-band rule (generate_sofa.limit_dfeq_top_band), applied to every DFEQ output.

DFEQ must not boost a band the source does not contain: above min(20 kHz, 0.9 x source
Nyquist) the EQ holds its last in-band gain and fades to 0 dB, and no boost exceeds
+18 dB (soft knee from +15 dB). Otherwise a measurement that rolls off below 20 kHz gets
its empty top band raised by tens of dB, which shows up as a burst before the arrival.
"""

import numpy as np
import pytest

from core.scripts.generate_sofa import DFEQ_TOP_BAND, limit_dfeq_top_band, _soft_cap_boost


def _eq(freqs, seed=0, sigma=0.8):
    """A (2, bins) EQ magnitude with structure everywhere (2 ears)."""
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(0.0, sigma, size=(2, freqs.size)))


def _old_band_limit(eq_filter_mag, freqs, src_fs, target_fs):
    """The previous upsampling-only rule, kept verbatim as the reference for 44.1 kHz sources."""
    if target_fs - src_fs <= 1.0:
        return eq_filter_mag
    src_nyq = src_fs / 2.0
    f_lim = 0.9 * src_nyq
    above = freqs > f_lim
    if not above.any():
        return eq_filter_mag
    hold = (freqs >= f_lim * 2.0 ** (-1.0 / 6.0)) & ~above
    if not hold.any():
        hold = np.zeros_like(above)
        hold[np.flatnonzero(~above)[-1]] = True
    hold_gain = np.mean(np.log(np.maximum(eq_filter_mag[..., hold], 1e-30)), axis=-1, keepdims=True)
    t = np.minimum(np.log2(freqs[above] / f_lim) / np.log2(src_nyq / f_lim), 1.0)
    out = eq_filter_mag.copy()
    out[..., above] = np.exp(hold_gain * 0.5 * (1.0 + np.cos(np.pi * t)))
    return out


# --- the helper ---------------------------------------------------------------------

def test_native_48k_is_limited_at_20k():
    freqs = np.fft.rfftfreq(4096, 1.0 / 48000)
    eq = _eq(freqs, sigma=0.3)                      # max boost well under the cap
    out, info = limit_dfeq_top_band(eq, freqs, 48000.0)
    assert info["f_top"] == 20000.0 and not info["cap_engaged"]
    assert np.array_equal(out[:, freqs <= 20000.0], eq[:, freqs <= 20000.0])
    assert np.array_equal(eq, _eq(freqs, sigma=0.3))                    # input not modified
    f_end = 20000.0 * 2 ** (1 / 3)                                      # 25.2 kHz > Nyquist, so 24 kHz
    assert np.all(out[:, freqs >= 24000.0] == 1.0)
    above = freqs > 20000.0
    hold = (freqs >= 20000.0 * 2 ** (-1 / 6)) & ~above
    hold_db = 20 * np.log10(np.exp(np.mean(np.log(eq[:, hold]), axis=-1)))
    t = np.minimum(np.log2(freqs[above] / 20000.0) / np.log2(24000.0 / 20000.0), 1.0)
    np.testing.assert_allclose(20 * np.log10(out[:, above]),
                               hold_db[:, None] * 0.5 * (1 + np.cos(np.pi * t)), atol=1e-9)
    assert f_end > 24000.0


def test_96k_source_fade_ends_a_third_octave_above_f_top():
    freqs = np.fft.rfftfreq(8192, 1.0 / 96000)
    out, info = limit_dfeq_top_band(_eq(freqs, sigma=0.3), freqs, 96000.0)
    assert info["f_top"] == 20000.0
    assert np.all(out[:, freqs >= 20000.0 * 2 ** (1 / 3)] == 1.0)
    assert np.all(out[:, (freqs > 20000.0) & (freqs < 20000.0 * 2 ** (1 / 3))] != 1.0)


@pytest.mark.parametrize("target_fs", [48000, 96000])
def test_44k1_source_matches_the_old_upsampling_rule(target_fs):
    freqs = np.fft.rfftfreq(4096, 1.0 / target_fs)
    eq = _eq(freqs, sigma=0.5)
    new, info = limit_dfeq_top_band(eq, freqs, 44100.0)
    assert not info["cap_engaged"]
    assert np.array_equal(new, _old_band_limit(eq, freqs, 44100.0, target_fs))


def test_returns_input_itself_when_nothing_to_do():
    # grid stops below f_top = 0.9 x 22050 Hz and the EQ is under the cap's knee
    freqs = np.linspace(0.0, 19800.0, 300)
    eq = _eq(freqs, sigma=0.3)
    out, info = limit_dfeq_top_band(eq, freqs, 44100.0)
    assert out is eq and not info["cap_engaged"]


def test_cap_leaves_a_small_eq_untouched_and_limits_a_huge_one():
    freqs = np.fft.rfftfreq(2048, 1.0 / 48000)
    small = np.full((2, freqs.size), 10 ** (14.9 / 20))                   # below the 15 dB knee start
    assert _soft_cap_boost(small, 18.0, 6.0) is small
    assert limit_dfeq_top_band(small[:, freqs <= 19000], freqs[freqs <= 19000], 48000.0)[0].max() == small.max()
    huge = np.full((2, freqs.size), 10 ** (40 / 20))
    out, info = limit_dfeq_top_band(huge, freqs, 48000.0)
    assert info["cap_engaged"] and out.max() <= 10 ** (18.0 / 20) * (1 + 1e-12)
    assert abs(info["max_boost_db"] - 18.0) < 1e-9
    assert np.all(out[:, freqs <= 20000.0] == out[:, 0:1])                # flat in band, capped alike


def test_cuts_are_untouched_by_the_cap():
    cut = np.full((2, 64), 10 ** (-30 / 20))
    assert _soft_cap_boost(cut, 18.0, 6.0) is cut


def test_knee_is_continuous_and_monotonic():
    g = np.linspace(-20.0, 60.0, 80001)
    y = 20 * np.log10(_soft_cap_boost(10 ** (g / 20), 18.0, 6.0))
    assert np.all(np.diff(y) >= -1e-9)                                     # never decreases
    assert np.max(np.abs(np.diff(y))) <= np.diff(g)[0] + 1e-9              # slope <= 1: no jump
    np.testing.assert_allclose(y[g <= 15.0], g[g <= 15.0], atol=1e-9)      # identity up to the knee
    assert y[g >= 21.0].max() <= 18.0 + 1e-9 and abs(y[-1] - 18.0) < 1e-9  # flat at the cap


def test_constants_are_the_measured_ones():
    p = DFEQ_TOP_BAND
    assert (p.top_hz, p.nyquist_frac, p.cap_db, p.knee_db) == (20000.0, 0.9, 18.0, 6.0)


# --- through the real mastering path -------------------------------------------------

def _band_rel_db(ir, fs, lo, hi):
    """Mean power in [lo, hi) relative to 1-10 kHz, over all directions and ears."""
    f = np.fft.rfftfreq(ir.shape[-1], 1.0 / fs)
    P = np.abs(np.fft.rfft(ir, axis=-1)) ** 2
    band = lambda a, b: P[..., (f >= a) & (f < b)].mean()
    return 10 * np.log10(band(lo, hi) / band(1000.0, 10000.0))


def _lowpass_source(path, synthetic_sofa_file, fs, cutoff_hz, onset=40):
    """Synthetic file whose spectrum falls off a cliff at cutoff_hz (like ARI / SS2)."""
    import sofar as sf
    from scipy.signal import firwin
    src = synthetic_sofa_file(path, fs=fs, n_points=96, onset=onset)
    s = sf.read_sofa(src, verbose=False)
    taps = firwin(161, cutoff_hz, fs=fs, window=("kaiser", 12.0))
    ir = np.asarray(s.Data_IR, float)
    s.Data_IR = np.apply_along_axis(lambda x: np.convolve(x, taps, mode="same"), -1, ir)
    sf.write_sofa(src, s)
    return src


def _master(tmp_path, sofa_common, src, jobs, **over):
    from core.subprocess_utils import write_manifest
    import core.scripts.generate_sofa as gs
    cfg = dict(rig_correction=False, hutubs_14k7_repair=False, lf_extend=False, hrir_length=512)
    cfg.update(over)
    mp = write_manifest(str(tmp_path), sofa_common(**cfg), jobs)
    assert gs.run_manifest(mp) == 0


def _read(path):
    import sofar as sf
    return np.asarray(sf.read_sofa(path, verbose=False).Data_IR, float)


def test_48k_file_mastered_at_96k_gets_no_ultrasonic_boost(tmp_path, capsys, synthetic_sofa_file, sofa_common):
    import sofar as sf
    src = synthetic_sofa_file(tmp_path / "src.sofa", fs=48000, n_points=96, onset=40)
    s = sf.read_sofa(src, verbose=False)     # roll the top off towards 24 kHz, like a real measurement
    s.Data_IR = np.apply_along_axis(np.convolve, -1, np.asarray(s.Data_IR), [0.25, 0.5, 0.25], mode="same")
    sf.write_sofa(src, s)
    jobs = [{"input": src, "output": str(tmp_path / f"{eq}_{fs}.sofa"), "target_fs": fs, "dfeq": eq == "dfeq"}
            for fs in (48000, 96000) for eq in ("uneq", "dfeq")]
    _master(tmp_path, sofa_common, src, jobs)
    out = capsys.readouterr().out
    assert out.count("EQ held and faded out above 20000 Hz") == 2   # both DFEQ jobs, none of the uneq ones
    ir = {(j["dfeq"], j["target_fs"]): _read(j["output"]) for j in jobs}

    uneq = _band_rel_db(ir[False, 96000], 96000, 24000, 45000)   # everything above the source Nyquist
    dfeq = _band_rel_db(ir[True, 96000], 96000, 24000, 45000)
    assert uneq < -60                                            # the premise: the band is empty
    assert dfeq < uneq + 6                                       # and DFEQ leaves it empty (was ~0 dB)
    # the arrival is still at the onset buffer (64 samples), not an early junk peak (was sample 17)
    assert np.abs(ir[True, 96000]).argmax(-1).min() >= 64 - 4
    # the audible band is EQ'd as at 48 kHz: same 1-10 kHz vs 200-1000 Hz balance
    tilt = lambda fs: _band_rel_db(ir[True, fs], fs, 200, 1000)
    assert abs(tilt(96000) - tilt(48000)) < 0.2


def _pre_arrival_db(dfeq_ir, uneq_ir):
    """Per direction and ear: loudest sample before the arrival (found in the uneq output) relative
    to the loudest sample from the arrival on, in dB."""
    shape = dfeq_ir.shape[:2]
    out = np.empty(shape)
    for m in range(shape[0]):
        for e in range(shape[1]):
            u = np.abs(uneq_ir[m, e])
            arr = int(np.flatnonzero(u >= 0.1 * u.max())[0])
            d = np.abs(dfeq_ir[m, e])
            out[m, e] = 20 * np.log10(max(d[:max(arr - 1, 1)].max(), 1e-30) / d[arr - 1:].max())
    return out


@pytest.mark.parametrize("fs", [48000])
def test_cliff_at_17k5_gives_no_pre_arrival_burst(tmp_path, synthetic_sofa_file, sofa_common, fs, monkeypatch):
    src = _lowpass_source(tmp_path / "src.sofa", synthetic_sofa_file, fs, 17500.0)
    jobs = [{"input": src, "output": str(tmp_path / f"{eq}.sofa"), "target_fs": fs, "dfeq": eq == "dfeq"}
            for eq in ("uneq", "dfeq")]
    _master(tmp_path, sofa_common, src, jobs)
    uneq, dfeq = _read(jobs[0]["output"]), _read(jobs[1]["output"])
    limited = _pre_arrival_db(dfeq, uneq).max()
    assert limited < -6.0

    # the premise: without the rule the pre-arrival response is clearly louder (about 5 dB on this clean
    # synthetic file; real ARI/SS2 files, which carry noise in the stopband, reach +3 to +17 dB)
    import core.scripts.generate_sofa as gs
    monkeypatch.setattr(gs, "limit_dfeq_top_band",
                        lambda eq, freqs, src_fs, params=None: (eq, dict(f_top=0.0, cap_engaged=False, max_boost_db=0.0)))
    jobs[1]["output"] = str(tmp_path / "dfeq_unlimited.sofa")
    _master(tmp_path, sofa_common, src, jobs[1:])
    assert _pre_arrival_db(_read(jobs[1]["output"]), uneq).max() > limited + 3.0
