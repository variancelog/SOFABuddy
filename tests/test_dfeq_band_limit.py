"""DFEQ band limit for upsampled outputs (generate_sofa.band_limit_dfeq).

When the output rate is above the source rate, everything above the source's
Nyquist is resampler noise; the diffuse-field EQ must not raise it to full level.
"""

import numpy as np
import pytest

from core.scripts.generate_sofa import band_limit_dfeq


def _eq(freqs, seed=0):
    """A (2, bins) EQ magnitude with structure everywhere (2 ears)."""
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(0.0, 0.8, size=(2, freqs.size)))


# --- the helper ---------------------------------------------------------------------

@pytest.mark.parametrize("src_fs, target_fs", [
    (48000.0, 48000),      # same rate
    (48000.5, 48000),      # within the resample step's 1 Hz tolerance
    (48000.0, 48001),      # upsampled by only 1 Hz: still "same rate"
    (96000.0, 48000),      # downsampled
    (48000.0, 44100),
])
def test_returns_input_itself_when_not_upsampled(src_fs, target_fs):
    freqs = np.fft.rfftfreq(512, 1.0 / target_fs)
    eq = _eq(freqs)
    assert band_limit_dfeq(eq, freqs, src_fs, target_fs) is eq


def test_returns_input_itself_when_no_bins_lie_above_the_limit():
    # upsampled 44.1 -> 48 kHz, but a grid that stops below f_lim = 0.9 x 22050 Hz
    freqs = np.linspace(0.0, 19800.0, 300)
    eq = _eq(freqs)
    assert band_limit_dfeq(eq, freqs, 44100.0, 48000) is eq


def test_shape_hold_then_raised_cosine_taper_to_unity():
    src_fs, fs = 48000.0, 96000
    freqs = np.fft.rfftfreq(4096, 1.0 / fs)
    eq = _eq(freqs)
    out = band_limit_dfeq(eq, freqs, src_fs, fs)
    src_nyq = src_fs / 2
    f_lim = 0.9 * src_nyq
    below, above = freqs <= f_lim, freqs > f_lim
    assert np.array_equal(out[:, below], eq[:, below])          # untouched below f_lim
    assert out is not eq and np.array_equal(eq, _eq(freqs))     # input not modified
    hold = (freqs >= f_lim * 2 ** (-1 / 6)) & below
    hold_db = 20 * np.log10(np.exp(np.mean(np.log(eq[:, hold]), axis=-1)))
    out_db = 20 * np.log10(out[:, above])
    f_up = freqs[above]
    t = np.log2(f_up / f_lim) / np.log2(src_nyq / f_lim)      # 0 at f_lim, 1 at the source Nyquist
    expect = hold_db[:, None] * np.where(t < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(t, 1))), 0.0)
    np.testing.assert_allclose(out_db, expect, atol=1e-9)
    assert np.all(out[:, freqs >= src_nyq] == 1.0)              # exactly 0 dB from the source Nyquist up
    assert np.all(out[:, (freqs > f_lim) & (freqs < src_nyq)] != 1.0)  # the fade lies wholly below it
    # the taper never overshoots the held gain
    assert np.all(np.abs(out_db) <= np.abs(hold_db)[:, None] + 1e-9)


# --- through the real mastering path -------------------------------------------------

def _band_rel_db(ir, fs, lo, hi):
    """Mean power in [lo, hi) relative to 1-10 kHz, over all directions and ears."""
    f = np.fft.rfftfreq(ir.shape[-1], 1.0 / fs)
    P = np.abs(np.fft.rfft(ir, axis=-1)) ** 2
    band = lambda a, b: P[..., (f >= a) & (f < b)].mean()
    return 10 * np.log10(band(lo, hi) / band(1000.0, 10000.0))


def test_48k_file_mastered_at_96k_gets_no_ultrasonic_boost(tmp_path, capsys, synthetic_sofa_file, sofa_common):
    import sofar as sf
    import core.scripts.generate_sofa as gs
    from core.subprocess_utils import write_manifest

    src = synthetic_sofa_file(tmp_path / "src.sofa", fs=48000, n_points=96, onset=40)
    s = sf.read_sofa(src, verbose=False)     # roll the top off towards 24 kHz, like a real measurement
    s.Data_IR = np.apply_along_axis(np.convolve, -1, np.asarray(s.Data_IR), [0.25, 0.5, 0.25], mode="same")
    sf.write_sofa(src, s)
    jobs = [{"input": src, "output": str(tmp_path / f"{eq}_{fs}.sofa"), "target_fs": fs, "dfeq": eq == "dfeq"}
            for fs in (48000, 96000) for eq in ("uneq", "dfeq")]
    mp = write_manifest(str(tmp_path), sofa_common(rig_correction=False, hutubs_14k7_repair=False,
                                                   lf_extend=False, hrir_length=512), jobs)
    assert gs.run_manifest(mp) == 0
    out = capsys.readouterr().out
    assert out.count("Upsampled from 48000 Hz") == 1             # only the 96 kHz DFEQ job is limited
    ir = {(j["dfeq"], j["target_fs"]): np.asarray(sf.read_sofa(j["output"], verbose=False).Data_IR, float)
          for j in jobs}

    uneq = _band_rel_db(ir[False, 96000], 96000, 24000, 45000)   # everything above the source Nyquist
    dfeq = _band_rel_db(ir[True, 96000], 96000, 24000, 45000)
    assert uneq < -60                                            # the premise: the band is empty
    assert dfeq < uneq + 6                                       # and DFEQ leaves it empty (was ~0 dB)
    # the arrival is still at the onset buffer (32 samples), not an early junk peak (was sample 17)
    assert np.abs(ir[True, 96000]).argmax(-1).min() >= 32 - 4
    # the audible band is EQ'd as at 48 kHz: same 1-10 kHz vs 200-1000 Hz balance
    tilt = lambda fs: _band_rel_db(ir[True, fs], fs, 200, 1000)
    assert abs(tilt(96000) - tilt(48000)) < 0.2
