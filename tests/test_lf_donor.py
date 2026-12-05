"""Tests for the per-direction LF extension (core/lf_donor.py and its switch in
generate_sofa.py).

Headless and synthetic except the last class, which masters real measured files
and is marked needs_sofa_fixtures (see tests/data/sofa/README.md). The donor is the
shipped asset, so the fixtures here are built from it: a "recipient" made from the
donor's own impulses is the case where the right answer is known.
"""

import glob
import json
import os

import numpy as np
import pytest
import scipy.fft as fft

import core.config as C
import core.lf_donor as LD
from core.scripts.generate_sofa import _prepare_master, master_sofa

FS = 48000
N = 2048
FREQS = fft.rfftfreq(N, 1.0 / FS)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def donor():
    return LD.load_donor()


def _donor_recipient(donor):
    """The donor's own impulses as a 'file': (H (440, 2, N/2+1), positions)."""
    H = fft.rfft(donor._h, n=N, axis=-1)
    pos = np.column_stack((donor.az, donor.el, np.full(len(donor.az), 1.5)))
    return H, pos


def _delayed(H, seconds):
    return H * np.exp(-2j * np.pi * FREQS * seconds)[None, None, :]


def _db(x):
    return 20 * np.log10(np.abs(x) + 1e-30)


@pytest.fixture
def per_direction_args(sofa_args):
    """generate_sofa args for the Per-direction mode with a manual crossover."""
    def _make(fx=300.0, **overrides):
        base = dict(lf_extend=True, lf_mode=LD.PER_DIRECTION, lf_crossover_auto=False,
                    lf_crossover_per_direction=fx, target_radius=1.5, hrir_length=512, dfeq=False)
        base.update(overrides)
        return sofa_args(**base)
    return _make


# --------------------------------------------------------------------------- #
# Asset and helpers
# --------------------------------------------------------------------------- #
class TestAsset:
    def test_shapes_and_range(self, donor):
        z = np.load(os.path.join(LD.DATA_DIR, LD.DONOR_FILE), allow_pickle=False)
        assert z["freq_hz"].shape == (33,)
        assert z["freq_hz"][0] == 0 and z["freq_hz"][-1] == 3000.0
        assert z["spec"].shape == (440, 2, 33) and np.iscomplexobj(z["spec"])
        assert z["az_deg"].shape == z["el_deg"].shape == (440,)
        assert z["delay_s"].shape == (440, 2)
        assert float(z["distance_m"]) == 1.5 and float(z["fs_hz"]) == 48000.0
        assert np.isfinite(z["spec"]).all()
        assert donor.freq[1] - donor.freq[0] == pytest.approx(93.75)

    def test_stored_onsets_are_plausible_arrival_times(self, donor):
        """Arrival delay (restored on load) is the removed delay plus the 3 ms pre-roll:
        between 0 and 2 ms for a head at 1.5 m with the propagation delay stripped."""
        assert donor.onset.min() > 0.0 and donor.onset.max() < 2.0e-3
        assert np.all(donor.delay < 0)

    def test_upsampler_equals_scipy(self):
        from scipy.signal import resample_poly
        x = np.random.default_rng(1).standard_normal((7, 2, 80))
        np.testing.assert_allclose(x @ LD._upsample_matrix(80), resample_poly(x, 8, 1, axis=-1), atol=1e-12)

    def test_module_is_numpy_only(self):
        """Importing it must not pull in scipy or netCDF4 (the backend scripts rely on this)."""
        import subprocess
        import sys
        code = ("import sys; import core.lf_donor; "
                "print([m for m in ('scipy', 'netCDF4', 'sofar') if m in sys.modules])")
        root = os.path.join(os.path.dirname(__file__), "..")
        out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
        assert out.stdout.strip() == "[]", out.stdout + out.stderr


# --------------------------------------------------------------------------- #
# The extension itself
# --------------------------------------------------------------------------- #
class TestExtend:
    FX = 300.0

    def test_self_splice_returns_the_input(self, donor):
        H, pos = _donor_recipient(donor)
        out, d = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        k = FREQS <= 2 * self.FX
        assert d["pol"] == 1.0
        assert np.sqrt(np.mean((_db(out[..., k]) - _db(H[..., k])) ** 2)) < 0.02
        assert np.abs(_db(out[..., k]) - _db(H[..., k])).max() < 0.05
        # The recipient here is the donor cut at 3 kHz, whose ringing makes the onset
        # search unreliable for a minority of directions; the rest come back exactly.
        err = np.abs(out - H)[..., k].max(-1) / np.abs(H[..., k]).max(-1)
        assert np.percentile(err, 75) < 1e-3
        assert np.abs(d["gain_file_db"]).max() < 0.05

    def test_input_is_not_modified(self, donor):
        H, pos = _donor_recipient(donor)
        before = H.copy()
        out, _ = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        assert np.array_equal(H, before) and out is not H

    def test_above_the_blend_the_output_is_the_input(self, donor):
        H, pos = _donor_recipient(donor)
        H = _delayed(H, 0.4e-3) * 1.7                       # not the donor any more
        out, _ = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        hi = FREQS >= self.FX * 2 ** 0.5
        np.testing.assert_allclose(out[..., hi], H[..., hi], rtol=1e-10, atol=1e-12)
        assert not np.allclose(out[..., ~hi], H[..., ~hi])

    def test_bins_above_2fx_are_exactly_copied(self, donor):
        H, pos = _donor_recipient(donor)
        out, _ = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        assert np.array_equal(out[..., FREQS > 2 * self.FX], H[..., FREQS > 2 * self.FX])

    @pytest.mark.parametrize("delay_samples", [0.37, 3.0, -2.25])
    def test_delay_estimator_recovers_a_known_fractional_delay(self, donor, delay_samples):
        H, pos = _donor_recipient(donor)
        _, d0 = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        _, d1 = LD.extend(_delayed(H, delay_samples / FS), FREQS, pos, FS, self.FX, donor)
        err = np.abs((d1["tau_s"] - d0["tau_s"]) * FS - delay_samples)
        # (a minority of directions have no clean correlation peak with this band-limited recipient)
        assert np.median(err) < 0.01 and np.percentile(err, 75) < 0.05

    def test_inverted_polarity_is_detected_and_followed(self, donor):
        H, pos = _donor_recipient(donor)
        out, d = LD.extend(-H, FREQS, pos, FS, self.FX, donor)
        ref, d_ref = LD.extend(H, FREQS, pos, FS, self.FX, donor)
        assert d["pol"] == -1.0 and d_ref["pol"] == 1.0
        np.testing.assert_allclose(out, -ref, atol=1e-9 * np.abs(ref).max())

    def test_level_gain_is_the_file_gain(self, donor):
        H, pos = _donor_recipient(donor)
        _, d = LD.extend(H * 10 ** (4.0 / 20), FREQS, pos, FS, self.FX, donor)
        assert d["gain_file_db"] == pytest.approx([4.0, 4.0], abs=0.05)

    def test_rejects_other_than_two_receivers_and_too_high_a_crossover(self, donor):
        H, pos = _donor_recipient(donor)
        with pytest.raises(ValueError):
            LD.extend(H[:, :1], FREQS, pos, FS, self.FX, donor)
        with pytest.raises(ValueError):
            LD.extend(H, FREQS, pos, FS, 1600.0, donor)

    def test_chunking_does_not_change_the_result(self, donor):
        H, pos = _donor_recipient(donor)
        H = _delayed(H, 0.2e-3) * 0.8
        a, da = LD.extend(H, FREQS, pos, FS, self.FX, donor, chunk=500)
        b, db_ = LD.extend(H, FREQS, pos, FS, self.FX, donor, chunk=37)
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(da["tau_s"], db_["tau_s"], atol=1e-15)

    def test_works_at_other_sample_rates(self, donor):
        for fs in (44100, 96000):
            n = 2048 if fs < 90000 else 4096
            fr = fft.rfftfreq(n, 1.0 / fs)
            h = np.zeros((440, 2, n))
            h[..., 100] = 1.0
            H = fft.rfft(h, axis=-1)
            pos = np.column_stack((donor.az, donor.el, np.full(440, 1.5)))
            out, d = LD.extend(H, fr, pos, fs, 300.0, donor)
            assert np.isfinite(out).all() and d["edge_frac"] < 0.5


# --------------------------------------------------------------------------- #
# Crossover resolution
# --------------------------------------------------------------------------- #
ARI = dict(DatabaseName="ARI", Origin="http://www.kfs.oeaw.ac.at/hrtf", History="measurement,equalize,window")
FINGERPRINTS = {
    # dataset id -> (file attributes as found in the real files, expected crossover or None for skip)
    "ARI-A": (dict(ARI, Title="HRTF"), 400.0),
    "ARI-B": (dict(ARI, Title="HRTF B"), 400.0),
    "ARI-C": (dict(ARI, Title="HRTF C"), 400.0),
    "SONICOM": (dict(Title="HRTF C", Origin="Acoustically measured", DatabaseName="AXD HRTF database",
                     History="Measured and created with AMTatARI", ApplicationName="AMTatARI"), 250.0),
    "BILI": (dict(Title="1105", Origin="http://www.hrtf.ircam.fr", DatabaseName="IRCAM BILI",
                  History="raw measurement, HRIR truncation, windowing, loudspeakers equalization"), 350.0),
    "LISTEN": (dict(Title="1030", Origin="http://www.hrtf.ircam.fr", DatabaseName="IRCAM LISTEN",
                    History="raw measurement"), 250.0),
    "COAT": (dict(Title="MEMS HRIR measurement of ER07ED05 at the blocked ear canal entrance",
                  Origin="Acoustically measured at hemi-anechoic chamber at RWTH Aachen University",
                  DatabaseName="COAT - Cross-site Oldenburg-Aachener transfer-functions",
                  History="Measured, windowed and divided by free-field response in a regularized manner."), 250.0),
    "SS2": (dict(Title="", Origin="", DatabaseName="Meta SS2", History="created with a script"), 250.0),
    "RIEC": (dict(Title="HRTFs", Origin="http://www.riec.tohoku.ac.jp/pub/hrtf/", DatabaseName="RIEC",
                  History="Converted from the RIEC database"), None),
    "HUTUBS-measured": (dict(Title="head-related impulse responses", Origin="", DatabaseName="HUTUBS", History=""), None),
    "HUTUBS-simulated": (dict(Title="head-related impulse responses", Origin="", DatabaseName="HUTUBS", History=""), None),
    "FABIAN-measured": (dict(Title="FABIAN HRIRs. Head-above-torso-orientation (HATO) = 0 degree",
                             Origin="HRIRs were acoustically measured in an anechoic chamber using swept sines",
                             DatabaseName="FABIAN head-related transfer function database",
                             History="Original data set."), None),
}


SADIE_ATTRS = dict(Title="H16 BRIRs", Origin="Exponential Swept Sine Wave Measurement", DatabaseName="SADIE II",
                    History="Measurement, Microphone Free Field Equalization, Trim")


class TestCrossoverChoice:
    @pytest.mark.parametrize("name", sorted(FINGERPRINTS))
    def test_known_datasets(self, name):
        attrs, want = FINGERPRINTS[name]
        c = LD.resolve_crossover(attrs, True, 300.0)
        assert c.rule == "dataset"
        if want is None:
            assert not c.apply and c.hz is None and "skipped" in c.describe()
        else:
            assert c.apply and c.hz == want
        assert name.split("-")[0] in c.why

    def test_sonicom_is_not_mistaken_for_ari_c(self):
        sonicom = LD.resolve_crossover(FINGERPRINTS["SONICOM"][0], True, 300.0)
        ari_c = LD.resolve_crossover(FINGERPRINTS["ARI-C"][0], True, 300.0)
        assert "SONICOM" in sonicom.why and "ARI-C" not in sonicom.why and sonicom.hz == 250.0
        assert "ARI-C" in ari_c.why and ari_c.hz == 400.0

    def test_simulated_metadata_is_skipped_before_the_table(self):
        for attrs in (dict(History="numerically simulated data", ApplicationName="Mesh2HRTF"),
                      dict(Origin="HRTFs were numerically simulated using the FMM-BEM"),
                      dict(ApplicationName="Mesh2HRTF"),
                      dict(DatabaseName="ARI", Title="HRTF B", History="Simulated"),    # table value never reached
                      ):
            c = LD.resolve_crossover(attrs, True, 300.0)
            assert not c.apply and c.rule == "simulated", attrs

    def test_the_fabian_model_is_skipped_as_simulated(self):
        attrs = dict(FINGERPRINTS["FABIAN-measured"][0],
                     Origin="HRTFs were numerically simulated using the FMM-BEM")
        assert LD.resolve_crossover(attrs, True, 300.0).rule == "simulated"

    def test_unknown_file_gets_the_fallback(self):
        c = LD.resolve_crossover(dict(DatabaseName="Something else", Title="x"), True, 450.0)
        assert c.apply and c.hz == 300.0 and c.rule == "fallback" and "not recognised" in c.why
        assert LD.resolve_crossover({}, True, 450.0).hz == 300.0

    def test_missing_attributes_never_match_a_dataset(self):
        assert LD.resolve_crossover({}, True, 300.0).rule == "fallback"

    def test_manual_value_is_used_and_limited(self):
        assert LD.resolve_crossover(FINGERPRINTS["HUTUBS-measured"][0], False, 420.0).hz == 420.0   # no skipping
        assert LD.resolve_crossover({}, False, 100.0).hz == 250.0
        assert LD.resolve_crossover({}, False, 900.0).hz == LD.MAX_CROSSOVER_HZ
        c = LD.resolve_crossover({}, False, 420.0)
        assert c.rule == "manual" and "manual" in c.describe()

    def test_non_free_field_files_are_skipped(self):
        """A SADIE II room response is not a free-field HRIR set; free-field SADIE files get the fallback."""
        sadie = dict(SADIE_ATTRS, SOFAConventions="SingleRoomSRIR", RoomType="reverberant")
        c = LD.resolve_crossover(sadie, True, 300.0)
        assert not c.apply and c.rule == "not_free_field" and "SingleRoomSRIR" in c.why
        c = LD.resolve_crossover(dict(SOFAConventions="SimpleFreeFieldHRIR", RoomType="reverberant"), True, 300.0)
        assert c.rule == "not_free_field" and "reverberant" in c.why
        c = LD.resolve_crossover(dict(SOFAConventions="MultiSpeakerBRIR"), True, 300.0)
        assert c.rule == "not_free_field"
        # free-field sets are not: the conventions seen in real files, either RoomType spelling, or none
        for attrs in (dict(SOFAConventions="SimpleFreeFieldHRIR", RoomType="free field"),
                      dict(SOFAConventions="GeneralFIR", RoomType="free-field"),
                      dict(SOFAConventions="SimpleFreeFieldHRIR"), {}):
            assert LD.resolve_crossover(dict(FINGERPRINTS["BILI"][0], **attrs), True, 300.0).rule == "dataset"
        # Auto off: the user's choice stands
        assert LD.resolve_crossover(sadie, False, 400.0).apply
        free = LD.resolve_crossover(SADIE_ATTRS, True, 300.0)
        assert free.apply and free.hz == 300.0 and free.rule == "fallback"

    def test_missing_or_broken_dataset_table_falls_back(self, tmp_path):
        (tmp_path / LD.DATASETS_FILE).write_text("{ not json")
        for d in (str(tmp_path / "nowhere"), str(tmp_path)):         # missing file, unreadable file
            c = LD.resolve_crossover(FINGERPRINTS["ARI-B"][0], True, 420.0, directory=d)
            assert c.apply and c.hz == 300.0 and c.rule == "fallback" and "unreadable" in c.why
            c = LD.resolve_crossover(FINGERPRINTS["ARI-B"][0], False, 420.0, directory=d)
            assert c.apply and c.hz == 420.0 and c.rule == "manual"
            # metadata rules do not need the table
            assert LD.resolve_crossover(dict(History="simulated"), True, 300.0, directory=d).rule == "simulated"

    def test_ambiguous_dataset_falls_back(self, tmp_path):
        tbl = LD.load_datasets()
        bad = dict(tbl, datasets=[dict(id="A", match=["Title~x"], crossover_hz=300),
                                  dict(id="B", match=["Title~x"], crossover_hz=400)])
        (tmp_path / LD.DATASETS_FILE).write_text(json.dumps(bad))
        c = LD.resolve_crossover(dict(Title="xyz"), True, 300.0, directory=str(tmp_path))
        assert c.rule == "fallback" and "ambiguous" in c.why

    def test_table_is_well_formed(self):
        tbl = LD.load_datasets()
        ids = [e["id"] for e in tbl["datasets"]]
        assert len(ids) == len(set(ids))
        assert tbl["floor_hz"] == 250 and tbl["fallback_hz"] == 300
        for e in tbl["datasets"]:
            assert e["match"] and (e["crossover_hz"] == "skip" and e.get("reason") or
                                   tbl["floor_hz"] <= e["crossover_hz"] <= LD.MAX_CROSSOVER_HZ), e


# --------------------------------------------------------------------------- #
# generate_sofa.py switch
# --------------------------------------------------------------------------- #
class TestMasterSwitch:
    def _prep(self, raw, args):
        return _prepare_master(raw, 48000.0, args)

    def test_single_curve_ignores_the_new_arguments(self, measured_like_sofa, sofa_args, capsys):
        """Same H_rep whether the new arguments are absent (old callers), default or set to
        values that only the other mode reads."""
        raw = measured_like_sofa()
        base = dict(lf_extend=True, lf_crossover=1000.0, target_radius=1.5, hrir_length=512)
        legacy = sofa_args(**base)
        for attr in ("lf_mode", "lf_crossover_auto", "lf_crossover_per_direction"):
            delattr(legacy, attr)
        a = self._prep(raw, legacy)
        b = self._prep(raw, sofa_args(**base, lf_mode=LD.SINGLE_CURVE, lf_crossover_per_direction=555.0,
                                      lf_crossover_auto=False))
        assert np.array_equal(a["H_rep"], b["H_rep"]) and np.array_equal(a["anchor_level"], b["anchor_level"])
        assert "Per-direction" not in capsys.readouterr().out

    def test_left_right_difference_and_spread_below_the_crossover_are_not_flattened(
            self, donor, per_direction_args, tmp_path):
        """Covers: a file with a strong, direction-dependent left/right level difference below the
        crossover (100-250 Hz, the region the extension rewrites) keeps it in Per-direction mode,
        while the Single curve mode gives every direction the same level. Does NOT cover the
        ear-level-balance defect: the recipient here is the donor itself, whose ears are balanced
        the way the donor's are, so a single gain for both ears would pass too. That regression is
        guarded by test_per_ear_level_offset_keeps_its_sign_and_size."""
        import sofar as sf
        raw = sf.Sofa("SimpleFreeFieldHRIR")
        raw.Data_IR = donor._h.copy()
        raw.Data_SamplingRate = float(donor.fs)
        raw.SourcePosition = np.column_stack((donor.az, donor.el, np.full(len(donor.az), 1.5)))
        levels = {}
        for tag, kw in (("per_direction", dict(fx=300.0)),
                        ("single", dict(fx=300.0, lf_mode=LD.SINGLE_CURVE, lf_crossover=1000.0))):
            dump = tmp_path / f"{tag}.npz"
            master_sofa(raw, donor.fs, False, str(tmp_path / f"{tag}.sofa"), per_direction_args(debug_dump=str(dump), **kw))
            z = np.load(dump)
            fr = z["freqs"]
            b = (fr >= 100) & (fr <= 250)
            lv = [10 * np.log10((np.abs(z[k][..., b]) ** 2).mean(-1)) for k in ("H_raw", "H_rep")]
            levels[tag] = (lv[0][:, 0] - lv[0][:, 1], lv[1][:, 0] - lv[1][:, 1], lv[0][:, 0].std(), lv[1][:, 0].std())
        ild_in, ild_out, spread_in, spread_out = levels["per_direction"]
        assert ild_in.std() > 1.0
        np.testing.assert_allclose(ild_out, ild_in, atol=0.05)
        assert spread_out == pytest.approx(spread_in, rel=0.01)
        _, ild_flat, _, spread_flat = levels["single"]
        assert ild_flat.std() < 0.01 and spread_flat < 0.01 * spread_in

    def test_per_ear_level_offset_keeps_its_sign_and_size(self, donor):
        """Regression: with one file gain for both ears a file whose right ear is 5 dB lower got the
        donor's balanced level at the low end. The gain is per ear, so the left/right difference below
        fx/2 follows the file (here: the donor's own plus 5 dB), including its sign."""
        H, pos = _donor_recipient(donor)
        for offset_db in (5.0, -5.0):
            H2 = H.copy()
            H2[:, 1] *= 10 ** (-offset_db / 20)                       # right ear lower by offset_db
            out, d = LD.extend(H2, FREQS, pos, FS, 300.0, donor)
            assert d["gain_file_db"][0] - d["gain_file_db"][1] == pytest.approx(offset_db, abs=0.05)
            k = (FREQS >= 80) & (FREQS <= 140)
            ild = lambda X: (10 * np.log10((np.abs(X[:, 0, k]) ** 2).mean(-1))
                             - 10 * np.log10((np.abs(X[:, 1, k]) ** 2).mean(-1)))
            np.testing.assert_allclose(ild(out), ild(H2), atol=0.1)
            assert np.sign(ild(out).mean() - ild(H).mean()) == np.sign(offset_db)

    def test_alignment_never_picks_a_late_reflection(self, donor):
        """A strong reflection 5 ms after the direct sound (a room response) must not attract the
        alignment: with the arrival window the aligned donor stays within ONSET_WINDOW_S of the file's
        onset; without it the alignment follows the reflection."""
        H, pos = _donor_recipient(donor)
        Hr = H * (1 + 1.5 * np.exp(-2j * np.pi * FREQS * 5e-3))[None, None, :]
        ref = 3.0e-3                                               # the recipient's own onset (the asset's pre-roll)
        lo, hi = ref + LD.ONSET_WINDOW_S[0], ref + LD.ONSET_WINDOW_S[1]
        _, free = LD.extend(Hr, FREQS, pos, FS, 300.0, donor)
        _, guarded = LD.extend(Hr, FREQS, pos, FS, 300.0, donor, onset_ref_s=ref)
        arrival = lambda dg: donor.onset[dg["donor_index"]] + dg["tau_s"]
        slack = 2 * (LD.SEARCH_S * 2 / (LD.SEARCH_N - 1))          # parabolic refinement may step one grid cell out
        assert arrival(guarded).max() <= hi + slack and arrival(guarded).min() >= lo - slack
        assert np.median(arrival(free)) > hi                       # unguarded: locked onto the reflection

    def test_onset_reference_is_wired_into_the_alignment(self, donor, per_direction_args, tmp_path):
        """Through _prepare_master: a file whose responses carry a strong reflection 5 ms after the
        direct sound must still be aligned to the direct sound. Fails if _extend_per_direction does
        not hand the onset reference (onset_buffer / fs) to extend()."""
        import sofar as sf
        h = np.zeros((440, 2, 1024))
        h[..., :512] = donor._h
        h[..., 240:752] += 1.5 * donor._h                            # 5 ms at 48 kHz, louder than the direct sound
        raw = sf.Sofa("SimpleFreeFieldHRIR")
        raw.Data_IR = h
        raw.Data_SamplingRate = 48000.0
        raw.SourcePosition = np.column_stack((donor.az, donor.el, np.full(440, 1.5)))
        args = per_direction_args(300.0, debug_dump=str(tmp_path / "d.npz"))
        master_sofa(raw, 48000, False, str(tmp_path / "o.sofa"), args)
        d = np.load(tmp_path / "d.npz")
        arrival = donor.onset[d["lf_donor_index"]] + d["lf_delay_s"]
        ref = args.onset_buffer / 48000
        slack = 2 * (LD.SEARCH_S * 2 / (LD.SEARCH_N - 1))
        assert arrival.max() <= ref + LD.ONSET_WINDOW_S[1] + slack, "donor aligned to the reflection"

    def test_corrupt_donor_file_skips_the_extension(self, measured_like_sofa, per_direction_args,
                                                    monkeypatch, capsys, tmp_path):
        real = open(os.path.join(LD.DATA_DIR, LD.DONOR_FILE), "rb").read()
        (tmp_path / LD.DONOR_FILE).write_bytes(real[:len(real) // 3])           # truncated download
        orig = LD.load_donor
        monkeypatch.setattr(LD, "load_donor", lambda *a, **k: orig(str(tmp_path)))
        raw = measured_like_sofa()
        p = _prepare_master(raw, 48000.0, per_direction_args(300.0))
        off = _prepare_master(raw, 48000.0, per_direction_args(lf_extend=False))
        assert np.array_equal(p["H_rep"], off["H_rep"])
        assert "donor file data/lf_donor.npz is unreadable" in capsys.readouterr().out

    def test_dataset_table_missing_a_key_falls_back(self, measured_like_sofa, per_direction_args,
                                                    monkeypatch, capsys, tmp_path):
        good = LD.load_datasets()
        for key in ("simulated", "datasets", "floor_hz", "fallback_hz"):
            (tmp_path / LD.DATASETS_FILE).write_text(json.dumps({k: v for k, v in good.items() if k != key}))
            c = LD.resolve_crossover({}, True, 420.0, directory=str(tmp_path))
            assert c.apply and c.hz == 300.0 and "unreadable (KeyError)" in c.why, key
        bad = dict(good, datasets=[dict(id="X", match=["Title~x"], crossover_hz="skip")])       # skip without reason
        (tmp_path / LD.DATASETS_FILE).write_text(json.dumps(bad))
        assert "unreadable" in LD.resolve_crossover({}, True, 420.0, directory=str(tmp_path)).why
        monkeypatch.setattr(LD, "load_datasets", lambda *a, **k: {k: v for k, v in good.items() if k != "simulated"})
        _prepare_master(measured_like_sofa(), 48000.0, per_direction_args(lf_crossover_auto=True))
        assert "Auto: lf_datasets.json unreadable (KeyError), fallback" in capsys.readouterr().out

    def test_per_direction_changes_only_the_low_end(self, measured_like_sofa, per_direction_args):
        raw = measured_like_sofa()
        off = _prepare_master(raw, 48000.0, per_direction_args(lf_extend=False))
        on = _prepare_master(raw, 48000.0, per_direction_args(300.0))
        fr = fft.rfftfreq(on["N"], 1.0 / 48000)
        hi = fr >= 300 * 2 ** 0.5
        np.testing.assert_allclose(on["H_rep"][..., hi], off["H_rep"][..., hi], rtol=1e-10, atol=1e-12)
        assert not np.allclose(on["H_rep"][..., ~hi], off["H_rep"][..., ~hi])

    def test_anchor_level_does_not_depend_on_the_crossover(self, measured_like_sofa, per_direction_args):
        """DFEQ output level: Per-direction reads the anchor at a fixed 1000 Hz (and does so
        when Auto skips the file), whatever crossover is used."""
        raw = measured_like_sofa()
        preps = [_prepare_master(raw, 48000.0, per_direction_args(fx)) for fx in (250.0, 400.0, 600.0)]
        for p in preps[1:]:
            assert np.array_equal(p["anchor_level"], preps[0]["anchor_level"])
        fr = fft.rfftfreq(preps[0]["N"], 1.0 / 48000)
        i = int(np.searchsorted(fr, 1000.0))
        np.testing.assert_allclose(preps[0]["anchor_level"],
                                   preps[0]["DF_mag"][:, i - 2:i + 3].mean(-1, keepdims=True))

    def test_auto_is_resolved_into_a_local_and_never_written_back(self, measured_like_sofa, per_direction_args, capsys):
        raw = measured_like_sofa()
        args = per_direction_args(lf_crossover_auto=True, lf_crossover_per_direction=555.0)
        before = dict(vars(args))
        _prepare_master(raw, 48000.0, args)
        assert vars(args) == before
        out = capsys.readouterr().out
        assert "Auto: dataset not recognised, fallback" in out and "crossover 300 Hz" in out

    def test_auto_skips_a_simulated_file_and_masters_it_without_extension(
            self, measured_like_sofa, per_direction_args, capsys, tmp_path):
        raw = measured_like_sofa()
        raw.GLOBAL_History = "numerically simulated data"
        skipped = per_direction_args(lf_crossover_auto=True, lf_crossover=1000.0)
        master_sofa(raw, 48000, True, str(tmp_path / "a.sofa"), skipped)
        out = capsys.readouterr().out
        assert "skipped, mastering without it (Auto: simulated file, History mentions 'simulated')" in out
        plain = per_direction_args(lf_extend=False, lf_crossover=1000.0)
        master_sofa(raw, 48000, True, str(tmp_path / "b.sofa"), plain)
        import sofar as sf
        a = sf.read_sofa(str(tmp_path / "a.sofa")).Data_IR
        b = sf.read_sofa(str(tmp_path / "b.sofa")).Data_IR
        assert np.array_equal(a, b)

    def test_missing_donor_file_skips_the_extension(self, measured_like_sofa, per_direction_args, monkeypatch, capsys):
        def gone(*a, **k):
            raise FileNotFoundError("lf_donor.npz")
        monkeypatch.setattr(LD, "load_donor", gone)
        raw = measured_like_sofa()
        p = _prepare_master(raw, 48000.0, per_direction_args(300.0))
        off = _prepare_master(raw, 48000.0, per_direction_args(lf_extend=False))
        assert np.array_equal(p["H_rep"], off["H_rep"])
        assert "donor file" in capsys.readouterr().out

    def test_missing_dataset_table_does_not_fail_the_job(self, measured_like_sofa, per_direction_args,
                                                         monkeypatch, capsys):
        def gone(*a, **k):
            raise FileNotFoundError(LD.DATASETS_FILE)
        monkeypatch.setattr(LD, "load_datasets", gone)
        raw = measured_like_sofa()
        off = _prepare_master(raw, 48000.0, per_direction_args(lf_extend=False))
        auto = _prepare_master(raw, 48000.0, per_direction_args(lf_crossover_auto=True))
        out = capsys.readouterr().out
        assert "crossover 300 Hz (Auto: lf_datasets.json unreadable (FileNotFoundError), fallback)" in out
        assert not np.array_equal(auto["H_rep"], off["H_rep"])        # the extension still ran
        manual = _prepare_master(raw, 48000.0, per_direction_args(420.0))
        assert "crossover 420 Hz (manual)" in capsys.readouterr().out
        assert not np.array_equal(manual["H_rep"], auto["H_rep"])

    def test_auto_skips_a_room_response_and_masters_it_without_extension(
            self, measured_like_sofa, per_direction_args, capsys):
        raw = measured_like_sofa()
        raw.GLOBAL_RoomType = "reverberant"
        off = _prepare_master(raw, 48000.0, per_direction_args(lf_extend=False))
        auto = _prepare_master(raw, 48000.0, per_direction_args(lf_crossover_auto=True))
        assert "skipped, mastering without it (Auto: not a free-field HRIR set, RoomType is reverberant)" \
            in capsys.readouterr().out
        assert np.array_equal(auto["H_rep"], off["H_rep"])

    def test_debug_dump_has_the_new_keys(self, measured_like_sofa, per_direction_args, tmp_path):
        npz = tmp_path / "d.npz"
        master_sofa(measured_like_sofa(), 48000, False, str(tmp_path / "o.sofa"),
                    per_direction_args(350.0, debug_dump=str(npz)))
        d = np.load(npz)
        assert str(d["lf_mode"]) == "Per-direction" and str(d["lf_rule"]) == "manual"
        assert float(d["lf_crossover_hz"]) == 350.0 and float(d["lf_polarity"]) in (-1.0, 1.0)
        assert d["lf_delay_s"].shape == d["lf_donor_index"].shape + (2,) and np.isfinite(d["lf_gain_file_db"]).all()

    def test_log_states_the_rule_and_the_crossover(self, measured_like_sofa, per_direction_args, capsys):
        _prepare_master(measured_like_sofa(), 48000.0, per_direction_args(350.0))
        assert "Per-direction LF extension: crossover 350 Hz (manual)" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Real files
# --------------------------------------------------------------------------- #
_SOFA_DIR = os.path.join(os.path.dirname(__file__), "data", "sofa")
_have = bool(glob.glob(os.path.join(_SOFA_DIR, "*.sofa")))


def _half_octave_ripple(ir, fs, lo=300.0, hi=2500.0, n=4096):
    """rms (dB) of the magnitude's departure from its own half-octave average, 300-2500 Hz."""
    fr = fft.rfftfreq(n, 1.0 / fs)
    L = _db(fft.rfft(ir, n=n, axis=-1))
    c = np.cumsum(np.concatenate([np.zeros(L.shape[:-1] + (1,)), L], axis=-1), axis=-1)
    a = np.searchsorted(fr, fr * 2 ** -0.25, "left")
    b = np.searchsorted(fr, fr * 2 ** 0.25, "right")
    smooth = (c[..., b] - c[..., a]) / (b - a)
    sel = (fr >= lo) & (fr <= hi)
    return float(np.sqrt(((L - smooth)[..., sel] ** 2).mean()))


@pytest.mark.needs_sofa_fixtures
@pytest.mark.skipif(not _have, reason="no real .sofa fixtures in tests/data/sofa/")
class TestRealFiles:
    @pytest.mark.parametrize("name, fx", [("measured_HUTUBS.sofa", 300.0), ("measured_ARI.sofa", 400.0),
                                          ("measured_BILI.sofa", 350.0)])
    def test_output_is_clean_at_256_samples(self, name, fx, per_direction_args, tmp_path):
        from core.sofa_io import read_sofa_robust
        path = os.path.join(_SOFA_DIR, name)
        if not os.path.exists(path):
            pytest.skip(f"{name} not present")
        raw = read_sofa_robust(path)
        fs = 48000.0
        res = {}
        for tag, ext in (("none", False), ("per_direction", True)):
            dump = tmp_path / f"{tag}.npz"
            master_sofa(raw, fs, False, str(tmp_path / f"{tag}.sofa"),
                        per_direction_args(fx, lf_extend=ext, hrir_length=256, processing_length=2048,
                                           debug_dump=str(dump)))
            d = np.load(dump)
            res[tag] = d["hrirs_final"], d["hrirs_precrop"]

        def tail(pre):          # share of the energy after sample 256, before the crop
            return (pre[..., 256:] ** 2).sum() / (pre ** 2).sum()

        # ripple 300 Hz-2.5 kHz no higher than without the extension (+0.05 dB)
        assert _half_octave_ripple(res["per_direction"][0], fs) <= _half_octave_ripple(res["none"][0], fs) + 0.05
        # the extension adds at most 0.1 % of the energy beyond the 256 samples that are kept
        assert tail(res["per_direction"][1]) <= tail(res["none"][1]) + 1e-3
        # the file's own response is untouched above the blend: band level moves by under 0.2 dB
        fr = fft.rfftfreq(4096, 1.0 / fs)
        hi = (fr >= 1.5 * fx) & (fr <= 8000)
        d = (_db(fft.rfft(res["per_direction"][0], n=4096, axis=-1))
             - _db(fft.rfft(res["none"][0], n=4096, axis=-1)))[..., hi].mean(-1)
        assert np.abs(d - d.mean()).max() < 0.2

    def test_auto_picks_the_dataset_value_for_a_real_file(self):
        from core.sofa_io import read_sofa_robust
        raw = read_sofa_robust(os.path.join(_SOFA_DIR, "measured_BILI.sofa")) \
            if os.path.exists(os.path.join(_SOFA_DIR, "measured_BILI.sofa")) else pytest.skip("no BILI fixture")
        c = LD.resolve_crossover(LD.file_attrs(raw), True, 300.0)
        assert c.apply and c.hz == 350.0 and "BILI" in c.why
