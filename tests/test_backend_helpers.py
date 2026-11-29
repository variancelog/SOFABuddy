"""Headless unit tests for the pure helper functions in the backend scripts.

Covers the small, side-effect-free maths helpers scattered across
``core/scripts/generate_sofa.py``, ``core/scripts/generate_dfhrtf.py`` and the
grid helper in ``core/averaging.py``.  Everything here runs on synthetic numpy
inputs: no SOFA files, no subprocesses, no Qt.
"""

import numpy as np
import pytest

from core.averaging import _fractional_octave_grid
from core.scripts.generate_sofa import get_blend_weights
from core.scripts.generate_dfhrtf import (
    apply_lf_extension,
    apply_spectral_tilt,
    find_closest_grid_point,
    generate_fractional_octave_frequencies,
    make_smoother,
)


def _log_freqs(start=10.0, stop=20000.0, num=800):
    return np.logspace(np.log10(start), np.log10(stop), num)


class TestGetBlendWeights:
    """`get_blend_weights` is the SOFA-side LF-splice crossfade: 0 (all
    synthetic LF) below the band, 1 (all measured) above it."""

    XOVER = 1000.0
    LOW_OCT = 0.50
    HIGH_OCT = 0.75

    def _band(self):
        return (self.XOVER / 2 ** self.LOW_OCT, self.XOVER * 2 ** self.HIGH_OCT)

    def test_complementary_weights_sum_to_one_pointwise(self):
        freqs = _log_freqs()
        w = get_blend_weights(freqs, self.XOVER, self.LOW_OCT, self.HIGH_OCT)
        # The splice blends `w * measured + (1 - w) * synthetic`; the pair must
        # be a partition of unity at every frequency, with no bin outside [0, 1]
        # (an out-of-range weight would boost or invert one of the two sources).
        assert np.all(w >= 0.0) and np.all(w <= 1.0)
        np.testing.assert_allclose(w + (1.0 - w), 1.0, rtol=0, atol=0)

    def test_hard_zero_and_one_outside_transition_band(self):
        f_low, f_high = self._band()
        freqs = _log_freqs()
        w = get_blend_weights(freqs, self.XOVER, self.LOW_OCT, self.HIGH_OCT)

        below = freqs <= f_low
        above = freqs >= f_high
        assert below.any() and above.any()
        # Exact 0/1, not merely "close": outside the band the crossfade must not
        # contaminate either source with a residual sliver of the other.
        assert np.all(w[below] == 0.0)
        assert np.all(w[above] == 1.0)

    def test_transition_is_monotonic_and_half_at_band_center(self):
        f_low, f_high = self._band()
        freqs = _log_freqs()
        w = get_blend_weights(freqs, self.XOVER, self.LOW_OCT, self.HIGH_OCT)
        assert np.all(np.diff(w) >= -1e-15)

        mid = np.array([np.sqrt(f_low * f_high)])  # geometric (log) center
        w_mid = get_blend_weights(mid, self.XOVER, self.LOW_OCT, self.HIGH_OCT)
        assert w_mid[0] == pytest.approx(0.5, abs=1e-12)


class TestApplySpectralTilt:
    """Tilt pivots at `ref_freq` (default 1 kHz) and is `slope` dB per octave."""

    def test_zero_slope_is_exact_identity(self):
        freqs = _log_freqs()
        mags = np.sin(np.log2(freqs)) * 3.0
        out = apply_spectral_tilt(freqs, mags, 0.0)
        np.testing.assert_array_equal(out, mags)

    def test_one_db_per_octave_at_anchor_and_octaves_out(self):
        freqs = np.array([250.0, 500.0, 1000.0, 2000.0, 4000.0])
        mags = np.zeros_like(freqs)
        out = apply_spectral_tilt(freqs, mags, -1.0, ref_freq=1000.0)
        # -1 dB/oct pivoting at 1 kHz: +2/+1/0/-1/-2 dB going up in octaves.
        np.testing.assert_allclose(out, [2.0, 1.0, 0.0, -1.0, -2.0], atol=1e-12)

    def test_tilt_is_additive_offset_not_a_rescale(self):
        freqs = _log_freqs()
        mags = np.linspace(-6.0, 6.0, freqs.size)
        out = apply_spectral_tilt(freqs, mags, -0.5)
        flat = apply_spectral_tilt(freqs, np.zeros_like(mags), -0.5)
        np.testing.assert_allclose(out - mags, flat, atol=1e-12)


class TestMakeSmoother:
    """`make_smoother(args)` dispatches on `args.smoothing`, returning
    `(smooth_fn, label)`; `smooth_fn(freqs, mags, out_freqs)` evaluates the
    smoothed spectrum directly at `out_freqs`."""

    OUT = np.array([100.0, 1000.0, 5000.0, 12000.0, 19000.0])

    def _data(self, seed):
        freqs = _log_freqs(20.0, 24000.0, 400)
        return freqs, np.random.default_rng(seed).normal(0.0, 2.0, freqs.size)

    def test_variable_mode_dispatch(self, dfhrtf_args):
        from core.smoothing import SmoothingParams, parse_profile, variable_smooth

        args = dfhrtf_args(smoothing="variable")
        smooth_fn, label = make_smoother(args)
        assert callable(smooth_fn)
        assert label == "Variable Smoothing"

        freqs, mags = self._data(0)
        params = SmoothingParams(
            points=parse_profile(args.var_smooth_profile),
            mean_mode=args.smoothing_mean_mode,
            window=args.smoothing_window,
        )
        np.testing.assert_allclose(
            smooth_fn(freqs, mags, self.OUT),
            variable_smooth(freqs, mags, params, self.OUT), atol=1e-12,
        )

    def test_profile_and_window_flags_reach_the_smoother(self, dfhrtf_args):
        from core.smoothing import SmoothingParams, parse_profile, variable_smooth

        profile = "500:3,2000:6:0.7,9000:6,15000:24:2"
        args = dfhrtf_args(smoothing="variable", var_smooth_profile=profile,
                           smoothing_window="flat", smoothing_mean_mode="db")
        smooth_fn, _ = make_smoother(args)
        freqs, mags = self._data(5)
        expected = variable_smooth(
            freqs, mags,
            SmoothingParams(points=parse_profile(profile), mean_mode="db", window="flat"),
            self.OUT)
        np.testing.assert_allclose(smooth_fn(freqs, mags, self.OUT), expected, atol=1e-12)

    @pytest.mark.parametrize("window", ["gaussian", "flat"])
    def test_window_applies_to_fixed_smoothing(self, dfhrtf_args, window):
        from core.smoothing import fixed_smooth

        args = dfhrtf_args(smoothing="6", smoothing_window=window)
        smooth_fn, _ = make_smoother(args)
        freqs, mags = self._data(6)
        np.testing.assert_allclose(
            smooth_fn(freqs, mags, self.OUT),
            fixed_smooth(freqs, mags, 6, self.OUT, window=window), atol=1e-12)

    def test_gaussian_and_flat_differ(self, dfhrtf_args):
        freqs, mags = self._data(7)
        g, _ = make_smoother(dfhrtf_args(smoothing="12", smoothing_window="gaussian"))
        f, _ = make_smoother(dfhrtf_args(smoothing="12", smoothing_window="flat"))
        assert not np.allclose(g(freqs, mags, self.OUT), f(freqs, mags, self.OUT), atol=1e-6)

    def test_bad_profile_string_raises(self, dfhrtf_args):
        with pytest.raises(ValueError):
            make_smoother(dfhrtf_args(smoothing="variable", var_smooth_profile="900:2,400:3"))

    def test_variable_mode_is_case_insensitive(self, dfhrtf_args):
        _, label = make_smoother(dfhrtf_args(smoothing="Variable"))
        assert label == "Variable Smoothing"

    @pytest.mark.parametrize("fraction", [3, 12, 48])
    def test_fixed_octave_dispatch(self, dfhrtf_args, fraction):
        from core.smoothing import fixed_smooth

        args = dfhrtf_args(smoothing=str(fraction))
        smooth_fn, label = make_smoother(args)
        assert label == f"1/{fraction} Octave Smoothing"

        freqs, mags = self._data(1)
        np.testing.assert_allclose(
            smooth_fn(freqs, mags, self.OUT),
            fixed_smooth(freqs, mags, fraction, self.OUT,
                         mean_mode=args.smoothing_mean_mode, window=args.smoothing_window),
            atol=1e-12,
        )

    @pytest.mark.parametrize("mode", ["power", "db", "cubic"])
    def test_mean_mode_applies_to_fixed_smoothing(self, dfhrtf_args, mode):
        from core.smoothing import fixed_smooth

        args = dfhrtf_args(smoothing="3", smoothing_mean_mode=mode)
        smooth_fn, _ = make_smoother(args)
        freqs, mags = self._data(4)
        np.testing.assert_allclose(
            smooth_fn(freqs, mags, self.OUT),
            fixed_smooth(freqs, mags, 3, self.OUT, mean_mode=mode), atol=1e-12,
        )

    def test_hybrid_mode_dispatch(self, dfhrtf_args):
        from core.hybrid_smoothing import HybridParams, hybrid_smooth

        args = dfhrtf_args(smoothing="hybrid", hybrid_huber_window=11)
        smooth_fn, label = make_smoother(args)
        assert label == "Hybrid Smoothing"
        freqs, mags = self._data(8)
        out = np.array([100.0, 1000.0, 5000.0, 12000.0, 19000.0])
        expected = hybrid_smooth(freqs, mags, HybridParams(huber_window=11), out,
                                 mean_mode=args.smoothing_mean_mode, window=args.smoothing_window)
        np.testing.assert_allclose(smooth_fn(freqs, mags, out), expected, atol=1e-12)

    def test_hybrid_smoother_reports_the_s_of_its_last_call(self, dfhrtf_args):
        smooth_fn, _ = make_smoother(dfhrtf_args(smoothing="hybrid", hybrid_low_mode="spline"))
        freqs, mags = self._data(8)
        out = np.array([100.0, 1000.0, 5000.0, 12000.0, 19000.0])
        smooth_fn(freqs, mags, out)
        s_first = smooth_fn.last_s
        smooth_fn(freqs, mags + np.random.default_rng(1).normal(0, 4.0, mags.size), out)
        assert 4.0 <= s_first <= 12.0 and smooth_fn.last_s == 12.0

    def test_non_hybrid_smoothers_report_no_s(self, dfhrtf_args):
        smooth_fn, _ = make_smoother(dfhrtf_args(smoothing="variable"))
        assert getattr(smooth_fn, "last_s", None) is None

    def test_swapped_hybrid_s_bounds_fail_cleanly(self, dfhrtf_args):
        with pytest.raises(ValueError, match="s_min"):
            make_smoother(dfhrtf_args(smoothing="hybrid", hybrid_s_min=20.0, hybrid_s_max=6.0))

    def test_cli_rejects_swapped_hybrid_s_bounds(self):
        import subprocess, sys
        from pathlib import Path
        script = Path(__file__).parent.parent / "core" / "scripts" / "generate_dfhrtf.py"
        r = subprocess.run([sys.executable, str(script), "--smoothing", "hybrid",
                            "--hybrid-s-min", "20", "--hybrid-s-max", "6", "--input", "x.sofa"],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "s_min" in r.stderr

    def test_run_dfhrtf_logs_hybrid_s_and_titles_the_graphs(self, dfhrtf_args, tmp_path,
                                                            monkeypatch, capsys):
        from types import SimpleNamespace
        from core.scripts import generate_dfhrtf as gd
        rng = np.random.default_rng(0)
        az = np.concatenate([np.arange(0, 360, 30.0)] * 3)
        el = np.repeat([-30.0, 0.0, 30.0], 12)
        fake = SimpleNamespace(
            Data_IR=rng.normal(0, 1, (36, 2, 256)) * np.exp(-np.arange(256) / 40.0),
            Data_SamplingRate=48000.0,
            SourcePosition=np.column_stack([az, el, np.ones(36)]))
        monkeypatch.setattr(gd, "read_sofa_robust", lambda path: fake)
        titles = []
        plt = gd._get_pyplot()
        real_title = plt.title
        monkeypatch.setattr(plt, "title", lambda t, *a, **k: (titles.append(t), real_title(t, *a, **k))[1])
        (tmp_path / "x.sofa").write_bytes(b"")
        args = dfhrtf_args(smoothing="hybrid", hybrid_low_mode="spline", input=str(tmp_path / "x.sofa"),
                           graph_out=str(tmp_path / "df.png"),
                           graph_stereo_out=str(tmp_path / "st.png"))
        gd.run_dfhrtf(args)
        out = capsys.readouterr().out
        import re
        m_df = re.search(r"-> Hybrid s: L (\d+\.\d), R (\d+\.\d)\n", out)
        m_st = re.search(r"-> Hybrid s \(stereo\): L (\d+\.\d), R (\d+\.\d)\n", out)
        assert m_df and m_st
        assert f"Smoothing: Hybrid (s L {m_df[1]}, R {m_df[2]})" in titles[0]
        assert f"Smoothing: Hybrid (s L {m_st[1]}, R {m_st[2]})" in titles[1]

    @pytest.mark.parametrize("mode", ["none", "huber"])
    def test_hybrid_low_mode_reaches_the_smoother_and_has_no_s(self, dfhrtf_args, mode):
        from core.hybrid_smoothing import HybridParams, hybrid_smooth
        args = dfhrtf_args(smoothing="hybrid", hybrid_low_mode=mode)
        smooth_fn, _ = make_smoother(args)
        freqs, mags = self._data(0)
        np.testing.assert_allclose(
            smooth_fn(freqs, mags, self.OUT),
            hybrid_smooth(freqs, mags, HybridParams(low_mode=mode), self.OUT,
                          mean_mode=args.smoothing_mean_mode, window=args.smoothing_window),
            rtol=0, atol=1e-12)
        assert smooth_fn.last_s is None

    def test_bad_hybrid_low_mode_fails_cleanly(self, dfhrtf_args):
        with pytest.raises(ValueError, match="low_mode"):
            make_smoother(dfhrtf_args(smoothing="hybrid", hybrid_low_mode="bogus"))

    def test_cli_rejects_bad_hybrid_low_mode(self):
        import subprocess, sys
        from pathlib import Path
        script = Path(__file__).resolve().parents[1] / "core" / "scripts" / "generate_dfhrtf.py"
        r = subprocess.run([sys.executable, str(script), "--smoothing", "hybrid",
                            "--hybrid-low-mode", "bogus", "--input", "x.sofa"],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "hybrid-low-mode" in r.stderr

    @pytest.mark.parametrize("mode, label", [("none", "Hybrid (HF only)"),
                                              ("huber", "Hybrid (robust, full range)")])
    def test_run_dfhrtf_without_a_spline_logs_the_mode_and_titles_the_graphs(
            self, dfhrtf_args, tmp_path, monkeypatch, capsys, mode, label):
        from types import SimpleNamespace
        from core.scripts import generate_dfhrtf as gd
        rng = np.random.default_rng(0)
        az = np.concatenate([np.arange(0, 360, 30.0)] * 3)
        el = np.repeat([-30.0, 0.0, 30.0], 12)
        fake = SimpleNamespace(
            Data_IR=rng.normal(0, 1, (36, 2, 256)) * np.exp(-np.arange(256) / 40.0),
            Data_SamplingRate=48000.0,
            SourcePosition=np.column_stack([az, el, np.ones(36)]))
        monkeypatch.setattr(gd, "read_sofa_robust", lambda path: fake)
        titles = []
        plt = gd._get_pyplot()
        real_title = plt.title
        monkeypatch.setattr(plt, "title", lambda t, *a, **k: (titles.append(t), real_title(t, *a, **k))[1])
        (tmp_path / "x.sofa").write_bytes(b"")
        gd.run_dfhrtf(dfhrtf_args(smoothing="hybrid", hybrid_low_mode=mode,
                                  input=str(tmp_path / "x.sofa"),
                                  graph_out=str(tmp_path / "df.png"),
                                  graph_stereo_out=str(tmp_path / "st.png")))
        out = capsys.readouterr().out
        assert f"-> Hybrid low/mid: {mode} (no spline s)\n" in out
        assert f"-> Hybrid low/mid (stereo): {mode} (no spline s)\n" in out
        assert "Hybrid s" not in out
        assert f"Smoothing: {label}" in titles[0] and f"Smoothing: {label}" in titles[1]

    def test_hybrid_mode_is_case_insensitive(self, dfhrtf_args):
        _, label = make_smoother(dfhrtf_args(smoothing="Hybrid"))
        assert label == "Hybrid Smoothing"

    def test_bad_hybrid_value_raises_at_make_smoother(self, dfhrtf_args):
        # manifest mode bypasses argparse, so this is what turns into [JOB FAIL]
        with pytest.raises(ValueError):
            make_smoother(dfhrtf_args(smoothing="hybrid", hybrid_huber_window=8))

    def test_bad_hybrid_value_is_ignored_unless_hybrid_is_selected(self, dfhrtf_args):
        make_smoother(dfhrtf_args(smoothing="12", hybrid_huber_window=8))

    def test_cli_rejects_bad_hybrid_value(self):
        from core.scripts.generate_dfhrtf import build_parser
        import subprocess, sys
        from pathlib import Path
        script = Path(__file__).parent.parent / "core" / "scripts" / "generate_dfhrtf.py"
        r = subprocess.run([sys.executable, str(script), "--smoothing", "hybrid",
                            "--hybrid-huber-window", "8", "--input", "x.sofa"],
                           capture_output=True, text=True)
        assert r.returncode == 2
        assert "hybrid" in r.stderr.lower()

    def test_variable_and_fixed_produce_different_curves(self, dfhrtf_args):
        freqs, mags = self._data(2)
        var_fn, _ = make_smoother(dfhrtf_args(smoothing="variable"))
        fix_fn, _ = make_smoother(dfhrtf_args(smoothing="3"))
        assert not np.allclose(var_fn(freqs, mags, self.OUT),
                               fix_fn(freqs, mags, self.OUT), atol=1e-6)


class TestApplyLfExtension:
    """The reference LF curve is level-matched to the measured curve at the
    crossover before the cosine crossfade, so the splice must be seamless
    there."""

    XOVER = 1000.0

    def _fixtures(self, val_level=0.0):
        target_freqs = _log_freqs(10.0, 20000.0, 1000)
        val_db = np.full_like(target_freqs, val_level)
        # Reference sits at a deliberately wrong absolute level and slopes, so
        # an un-matched splice would leave an obvious step at the crossover.
        ref_freqs = _log_freqs(5.0, 20000.0, 300)
        ref_db = -20.0 + 4.0 * np.log2(ref_freqs / 1000.0)
        return target_freqs, val_db, ref_freqs, ref_db

    def test_output_equals_measured_level_at_crossover(self):
        target_freqs, val_db, ref_freqs, ref_db = self._fixtures(val_level=-3.0)
        out = apply_lf_extension(target_freqs, val_db, ref_freqs, ref_db, self.XOVER)
        xover_idx = int(np.abs(target_freqs - self.XOVER).argmin())
        assert out[xover_idx] == pytest.approx(val_db[xover_idx], abs=1e-6)

    def test_no_discontinuity_across_the_splice(self):
        target_freqs, val_db, ref_freqs, ref_db = self._fixtures()
        out = apply_lf_extension(target_freqs, val_db, ref_freqs, ref_db, self.XOVER)
        # A level-match failure shows up as a single large bin-to-bin jump.
        assert np.max(np.abs(np.diff(out))) < 1.0

    def test_far_above_crossover_is_untouched_measured_data(self):
        target_freqs, val_db, ref_freqs, ref_db = self._fixtures(val_level=-3.0)
        out = apply_lf_extension(target_freqs, val_db, ref_freqs, ref_db, self.XOVER)
        f_high = self.XOVER * 2 ** 1.0  # default blend_high_oct
        above = target_freqs >= f_high
        assert above.any()
        np.testing.assert_allclose(out[above], val_db[above], atol=1e-6)

    def test_far_below_crossover_follows_level_matched_reference(self):
        target_freqs, val_db, ref_freqs, ref_db = self._fixtures(val_level=-3.0)
        out = apply_lf_extension(target_freqs, val_db, ref_freqs, ref_db, self.XOVER)
        f_low = self.XOVER / 2 ** 0.50  # default blend_low_oct
        below = target_freqs <= f_low
        interp_ref = np.interp(target_freqs, ref_freqs, ref_db)
        xover_idx = int(np.abs(target_freqs - self.XOVER).argmin())
        offset = val_db[xover_idx] - interp_ref[xover_idx]
        np.testing.assert_allclose(out[below], (interp_ref + offset)[below], atol=1e-6)


class TestFindClosestGridPoint:
    """Matching is done in Cartesian space, so it must wrap around azimuth
    0/360 rather than comparing raw degree values linearly."""

    def test_wraps_across_the_azimuth_seam(self):
        # A naive |az_query - az_grid| would score 355 deg (4 deg away) as 4
        # and 1 deg (2 deg away) as 358, picking the wrong point.
        source_pos = np.array([[1.0, 0.0], [355.0, 0.0], [180.0, 0.0], [90.0, 0.0]])
        idx = find_closest_grid_point(source_pos, 359.0, 0.0)
        assert idx == 0

    def test_wraps_for_a_query_just_above_zero(self):
        source_pos = np.array([[358.0, 0.0], [5.0, 0.0], [180.0, 0.0]])
        idx = find_closest_grid_point(source_pos, 359.5, 0.0)
        assert idx == 0

    def test_negative_and_positive_azimuth_conventions_agree(self):
        source_pos = np.array([[30.0, 0.0], [330.0, 0.0], [180.0, 0.0]])
        # -30 deg is the same direction as 330 deg.
        assert find_closest_grid_point(source_pos, -30.0, 0.0) == 1
        assert find_closest_grid_point(source_pos, 330.0, 0.0) == 1

    def test_exact_hit_and_elevation_discrimination(self):
        source_pos = np.array([[0.0, 0.0], [0.0, 45.0], [0.0, -45.0]])
        assert find_closest_grid_point(source_pos, 0.0, 40.0) == 1
        assert find_closest_grid_point(source_pos, 0.0, -40.0) == 2
        assert find_closest_grid_point(source_pos, 0.0, 0.0) == 0


class TestFractionalOctaveGrids:
    """`generate_dfhrtf.generate_fractional_octave_frequencies` and
    `core.averaging._fractional_octave_grid` are documented as producing the
    same axis (the averaging output must land on the same frequency grid as the
    per-SOFA text files it averages)."""

    def test_shipped_pipeline_range_agrees(self):
        # The range the app actually uses: 20 Hz -> 20 kHz at the default
        # 1/48 octave.  Here the two implementations do agree.
        a = generate_fractional_octave_frequencies(20, 20000, fraction=48)
        b = _fractional_octave_grid(20, 20000, 48)
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b)

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Real shipping discrepancy: _fractional_octave_grid() loops while "
            "f <= max_freq + 1e-6 but generate_fractional_octave_frequencies() "
            "loops while f <= end_freq with no tolerance. When end_freq is an "
            "exact 1/N-octave multiple of start_freq (here 100 -> 3200 = 5 "
            "octaves at 1/6 oct), the iterated multiplication overshoots the "
            "endpoint by ~4e-12, so the averaging grid keeps a final 3200 Hz "
            "point (31 points) that the dfhrtf grid drops (30 points, ending "
            "at 2850.88 Hz) -- the two axes differ by one point at the top."
        ),
    )
    def test_fractional_octave_grids_agree(self):
        a = generate_fractional_octave_frequencies(100, 3200, fraction=6)
        b = _fractional_octave_grid(100, 3200, 6)
        assert a.shape == b.shape, (a.shape, b.shape, a[-1], b[-1])
        np.testing.assert_allclose(a, b, rtol=1e-12)

    @pytest.mark.parametrize("fraction", [2, 6, 12, 24, 48])
    def test_grids_agree_on_a_non_boundary_range(self, fraction):
        # When the endpoint is not itself a grid point, the 1e-6 tolerance is
        # irrelevant and the two implementations match exactly.
        a = generate_fractional_octave_frequencies(20, 20000, fraction=fraction)
        b = _fractional_octave_grid(20, 20000, fraction)
        np.testing.assert_array_equal(a, b)

    def test_spacing_is_one_nth_octave(self):
        f = generate_fractional_octave_frequencies(20, 20000, fraction=12)
        ratios = f[1:] / f[:-1]
        np.testing.assert_allclose(ratios, 2 ** (1 / 12), rtol=1e-12)
        assert f[0] == 20
        assert f[-1] <= 20000
