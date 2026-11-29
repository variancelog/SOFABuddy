"""Measurement-rig correction profiles (core/rig_profiles.py): headless, synthetic
profiles and impulse responses only (no real SOFA files)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

import core.rig_profiles as rp

FS = 48000.0
FREQ = np.linspace(117.1875, 6984.375, 294)
RING_EL = (-30.0, 0.0, 30.0)
AZ = np.arange(0.0, 360.0, 30.0)
N = 256
ONSET = 20


def _gain_curve(ring, ear):
    """dB to subtract: a bump near 2 kHz whose height depends on ring and ear."""
    height = 1.0 + 0.5 * ring + 0.25 * ear
    return height * np.exp(-((np.log2(FREQ / 2000.0)) / 0.6) ** 2)


def _grid():
    az = np.tile(AZ, len(RING_EL))
    el = np.repeat(RING_EL, len(AZ))
    return np.column_stack([az, el, np.full(len(az), 1.2)])


def write_profile(directory, pid="SYN-A", subjects=("NH0001",), require=("Title=HRTF X",),
                  fs=FS, positions=None):
    pos = _grid() if positions is None else positions
    az10 = np.round((pos[:, 0] % 360.0) * 10).astype(int) % 3600
    el10 = np.round(pos[:, 1] * 10).astype(int)
    rings = np.unique(el10)
    gain = np.array([[_gain_curve(k, e) for e in range(2)] for k in range(len(rings))])
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(
        os.path.join(directory, pid + ".npz"),
        profile_id=np.array(pid), fs_hz=np.array(float(fs)), freq_hz=FREQ,
        dir_az10=az10.astype(np.int16), dir_el10=el10.astype(np.int16),
        dir_ring=np.searchsorted(rings, el10).astype(np.int16),
        ring_el10=rings.astype(np.int16), gain_db=gain.astype(np.float32),
        subjects=np.array(list(subjects)), require_attrs=np.array(list(require)))
    return pid


def write_repair(directory, subs=("NH0001",)):
    F = np.linspace(13700.0, 15700.0, 201)
    T = np.stack([np.exp(-((F - 14700.0) / 120.0) ** 2), -np.exp(-((F - 14700.0) / 120.0) ** 2)])
    np.savez_compressed(
        os.path.join(directory, rp.H147_FILE), T=T, rho=np.ones((3, 2)), F=F,
        els=np.array(RING_EL), betas=np.full((len(subs), 2), 2.0), subs=np.array(list(subs)))


@pytest.fixture
def pdir(tmp_path):
    d = str(tmp_path / "profiles")
    write_profile(d)
    write_repair(d)
    return d


def synthetic_ir(m):
    ir = np.zeros((m, 2, N))
    ir[:, :, ONSET] = 1.0
    ir[:, :, ONSET + 1:ONSET + 60] = 0.01 * (0.9 ** np.arange(59))
    return ir


ATTRS = {"Title": "HRTF X", "ListenerShortName": "nh1"}


def db_of(ir_row, n=4096):
    return 20 * np.log10(np.abs(np.fft.rfft(ir_row, n)) + 1e-30), np.fft.rfftfreq(n, 1 / FS)


# --- the filter ------------------------------------------------------------

def test_applied_gain_matches_the_profile_in_band_and_is_flat_outside(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()
    out = rp.correct_ir(synthetic_ir(len(pos)), FS, pos, prof)
    assert out.shape == (len(pos), 2, rp.OUT_LEN)
    ref_db, f = db_of(synthetic_ir(1)[0, 0])
    for m in (0, 13, 30):                       # one direction from each ring
        ring = int(np.searchsorted(prof.ring_el10, round(pos[m, 1] * 10)))
        for ear in range(2):
            got = db_of(out[m, ear])[0] - ref_db
            want = -np.interp(f, FREQ, _gain_curve(ring, ear), left=0.0, right=0.0)
            band = (f > 300) & (f < 6000)
            assert np.max(np.abs(got - want)[band]) < 0.1
            far = f > 9000
            assert np.max(np.abs(got[far])) < 0.1


def test_filter_is_minimum_phase_so_the_onset_does_not_move(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()
    ir = np.zeros((len(pos), 2, N))
    ir[:, :, ONSET] = 1.0
    out = rp.correct_ir(ir, FS, pos, prof)
    assert np.all(np.argmax(np.abs(out), axis=-1) == ONSET)
    before = np.sum(out[..., :ONSET] ** 2, axis=-1)
    assert np.max(before) < 1e-12          # causal: nothing ahead of the onset


def test_matches_a_direct_convolution_with_the_designed_filter(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()[:1]
    ir = np.random.default_rng(1).standard_normal((1, 2, N))
    out = rp.correct_ir(ir, FS, pos, prof)
    ff = np.fft.rfftfreq(rp.NFFT_DESIGN, 1 / FS)
    for e in range(2):
        g = np.interp(ff, prof.freq_hz, prof.gain_db[0, e], left=0.0, right=0.0)
        h = rp._minphase(-g * (np.log(10) / 20), rp.OUT_LEN)
        y = np.convolve(ir[0, e], h)[:rp.OUT_LEN]
        y[-rp.END_FADE:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, rp.END_FADE)))
        assert np.max(np.abs(out[0, e] - y)) < 1e-12


def test_direction_order_does_not_matter(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()
    ir = np.random.default_rng(2).standard_normal((len(pos), 2, N))
    a = rp.correct_ir(ir, FS, pos, prof)
    perm = np.random.default_rng(3).permutation(len(pos))
    b = rp.correct_ir(ir[perm], FS, pos[perm], prof)
    assert np.array_equal(a[perm], b)


def test_azimuth_is_taken_modulo_360(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()[:3].copy()
    ir = np.random.default_rng(4).standard_normal((3, 2, N))
    a = rp.correct_ir(ir, FS, pos, prof)
    pos2 = pos.copy()
    pos2[:, 0] = [360.0, -330.0, 60.0 - 360.0]      # 0, 30, 60 written differently
    assert np.array_equal(a, rp.correct_ir(ir, FS, pos2, prof))


def test_correct_ir_refuses_wrong_rate_or_unknown_direction(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    pos = _grid()
    with pytest.raises(ValueError, match="Hz"):
        rp.correct_ir(synthetic_ir(len(pos)), 44100.0, pos, prof)
    bad = pos.copy()
    bad[0, 0] += 5.0
    with pytest.raises(ValueError, match="direction"):
        rp.correct_ir(synthetic_ir(len(pos)), FS, bad, prof)


# --- the 14.7 kHz repair -----------------------------------------------------

def test_repair_is_independent_of_the_wobble_profile(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    rep = rp.load_repair147(pdir)
    pos = _grid()
    ir = synthetic_ir(len(pos))
    base_db, f = db_of(ir[0, 0])
    only_rep = rp.correct_ir(ir, FS, pos, prof, rep, "NH0001", wobble=False)
    only_wob = rp.correct_ir(ir, FS, pos, prof)
    both = rp.correct_ir(ir, FS, pos, prof, rep, "NH0001")
    near147 = (f > 14400) & (f < 15000)
    mid = (f > 500) & (f < 5000)
    d_rep = db_of(only_rep[5, 0])[0] - base_db
    d_wob = db_of(only_wob[5, 0])[0] - base_db
    d_both = db_of(both[5, 0])[0] - base_db
    assert np.max(np.abs(d_rep[near147])) > 1.0 and np.max(np.abs(d_rep[mid])) < 0.1
    assert np.max(np.abs(d_wob[mid])) > 0.5 and np.max(np.abs(d_wob[near147])) < 0.1
    assert np.max(np.abs(d_both - (d_rep + d_wob))) < 0.1


def test_repair_needs_a_known_subject(pdir):
    prof = rp.load_profile("SYN-A", pdir)
    with pytest.raises(ValueError, match="14.7"):
        rp.correct_ir(synthetic_ir(36), FS, _grid(), prof, rp.load_repair147(pdir), "NH9999")


# --- matching ------------------------------------------------------------------

def find(pdir, fs=FS, pos=None, attrs=ATTRS, name=None, receivers=2):
    return rp.find_profile(fs, _grid() if pos is None else pos, receivers, attrs, name, pdir)


def test_a_fitting_file_matches_by_metadata_or_by_file_name(pdir):
    assert find(pdir)[0].profile_id == "SYN-A"
    named = {"Title": "HRTF X"}                       # no ListenerShortName: use the name
    assert find(pdir, attrs=named, name="X NH0001.sofa")[0].profile_id == "SYN-A"
    assert find(pdir, attrs=named)[0] is None         # nothing says who the subject is


@pytest.mark.parametrize("mutate, needle", [
    (lambda kw: kw.update(fs=44100.0), "sampling rate"),
    (lambda kw: kw.update(attrs={**ATTRS, "ListenerShortName": "nh7"}), "NH0007"),
    (lambda kw: kw.update(attrs={**ATTRS, "Title": "HRTF Y"}), "Title"),
    (lambda kw: kw.update(attrs={**ATTRS, "SourcePosition_Type": "cartesian"}), "spherical"),
    (lambda kw: kw.update(receivers=1), "receivers"),
    (lambda kw: kw.update(name="X NH0002.sofa"), "disagree|says"),
])
def test_each_mismatch_means_no_correction(pdir, mutate, needle):
    kw = {}
    mutate(kw)
    prof, msg = find(pdir, **kw)
    assert prof is None
    import re
    assert re.search(needle, msg), msg


def test_a_direction_missing_from_the_profile_means_no_correction(pdir):
    pos = _grid().copy()
    pos[3, 0] += 0.5                                  # 30 deg -> 30.5: not a profile direction
    prof, msg = find(pdir, pos=pos)
    assert prof is None and "not in the profile" in msg


def test_extra_directions_in_the_file_mean_no_correction(pdir):
    pos = np.vstack([_grid(), [[15.0, 0.0, 1.2]]])    # a simulation-like denser grid
    assert find(pdir, pos=pos)[0] is None


def test_a_file_with_a_few_missing_directions_still_matches_but_a_small_subset_does_not(pdir):
    assert find(pdir, pos=_grid()[1:])[0] is not None          # 35 of 36 (like ARI-B's 1549 of 1550)
    assert find(pdir, pos=_grid()[:10])[0] is None             # a small subset of the grid


def test_ambiguous_match_applies_nothing(pdir):
    write_profile(pdir, pid="SYN-B")                  # identical fingerprint and subjects
    prof, msg = find(pdir)
    assert prof is None and "ambiguous" in msg and "SYN-A" in msg and "SYN-B" in msg


def test_two_profiles_with_different_subject_lists_are_told_apart(pdir):
    write_profile(pdir, pid="SYN-B", subjects=("NH0002",))
    assert find(pdir)[0].profile_id == "SYN-A"
    assert find(pdir, attrs={**ATTRS, "ListenerShortName": "nh2"})[0].profile_id == "SYN-B"


def test_subject_code_sources():
    assert rp.subject_code({"ListenerShortName": "nh214"})[0] == "NH0214"
    assert rp.subject_code({"ListenerShortName": "pp1"})[0] == "pp001"
    assert rp.subject_code({"Title": "FABIAN HRIRs. Head-above-torso-orientation (HATO) = 10 degree"})[0] == "HATO010"
    assert rp.subject_code({}, "/x/HUTUBS-sim pp094.sofa")[0] == "pp094"
    assert rp.subject_code({"ListenerShortName": "pp94"}, "pp094 copy.sofa")[0] == "pp094"
    assert rp.subject_code({"ListenerShortName": "pp94"}, "pp095.sofa")[0] is None
    assert rp.subject_code({}, "something.sofa")[0] is None


# --- the hook used by generate_sofa -------------------------------------------

def fake_sofa(ir=None, history="", **attrs):
    pos = _grid()
    g = {"Title": "HRTF X", "ListenerShortName": "nh1", "History": history, **attrs}
    return SimpleNamespace(
        Data_IR=synthetic_ir(len(pos)) if ir is None else ir, Data_SamplingRate=FS,
        SourcePosition=pos, SourcePosition_Type="spherical",
        **{"GLOBAL_" + k: v for k, v in g.items()})


def test_options_off_is_a_bit_identical_passthrough(pdir):
    s = fake_sofa()
    before = s.Data_IR
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", False, False, log=lines.append, directory=pdir) is False
    assert s.Data_IR is before and lines == []


def test_matching_file_is_corrected_and_logged_once(pdir):
    s = fake_sofa()
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", True, False, log=lines.append, directory=pdir) is True
    assert s.Data_IR.shape[-1] == rp.OUT_LEN
    assert len(lines) == 1 and "SYN-A" in lines[0]


def test_non_matching_file_is_left_untouched_with_one_log_line(pdir):
    s = fake_sofa(Title="HRTF Y")
    before = s.Data_IR.copy()
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", True, True, log=lines.append, directory=pdir) is False
    assert np.array_equal(s.Data_IR, before) and len(lines) == 1 and "nothing applied" in lines[0]


def test_already_corrected_file_is_not_corrected_twice(pdir):
    s = fake_sofa(history="measurement," + rp.APPLIED_TAG + " (v4): SYN-A")
    before = s.Data_IR.copy()
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", True, False, log=lines.append, directory=pdir) is False
    assert np.array_equal(s.Data_IR, before) and "already corrected" in lines[0]


def test_applied_correction_appends_a_marker_to_history(pdir):
    s = fake_sofa(history="made by hand")
    assert rp.apply_rig_options(s, "x.sofa", True, False, log=lambda m: None, directory=pdir)
    assert s.GLOBAL_History == "made by hand; SOFA Buddy rig-artefact correction: profile SYN-A"
    s = fake_sofa()
    assert rp.apply_rig_options(s, "x.sofa", True, False, log=lambda m: None, directory=pdir)
    assert s.GLOBAL_History == "SOFA Buddy rig-artefact correction: profile SYN-A"


def test_marker_is_added_when_the_file_has_no_history_attribute(pdir):
    class Strict(SimpleNamespace):          # like sofar: unknown attributes are rejected
        def __setattr__(self, name, value):
            if name == "GLOBAL_History":
                raise TypeError("GLOBAL_History is an invalid attribute")
            super().__setattr__(name, value)

        def add_attribute(self, name, value):
            super().__setattr__(name, value)

    s = fake_sofa()
    del s.GLOBAL_History
    s = Strict(**vars(s))
    assert rp.apply_rig_options(s, "x.sofa", True, False, log=lambda m: None, directory=pdir)
    assert s.GLOBAL_History == "SOFA Buddy rig-artefact correction: profile SYN-A"


def test_nothing_applied_leaves_history_alone(pdir):
    s = fake_sofa(Title="HRTF Y", history="keep")
    rp.apply_rig_options(s, "x.sofa", True, True, log=lambda m: None, directory=pdir)
    assert s.GLOBAL_History == "keep"


def test_repair_alone_changes_only_the_14k7_region(tmp_path):
    d = str(tmp_path / "hut")
    write_profile(d, pid="HUTUBS-syn")
    write_repair(d)
    s = fake_sofa()
    ref = s.Data_IR.copy()
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", False, True, log=lines.append, directory=d) is True
    f = np.fft.rfftfreq(4096, 1 / FS)
    delta = db_of(s.Data_IR[7, 0])[0] - db_of(ref[7, 0])[0]
    assert np.max(np.abs(delta[(f > 500) & (f < 5000)])) < 0.1
    assert np.max(np.abs(delta[(f > 14400) & (f < 15000)])) > 1.0
    assert len(lines) == 1 and "14.7" in lines[0] and "rig correction" not in lines[0]


def test_repair_is_skipped_for_a_non_hutubs_profile(pdir):
    s = fake_sofa()
    ref = s.Data_IR.copy()
    lines = []
    assert rp.apply_rig_options(s, "x.sofa", False, True, log=lines.append, directory=pdir) is False
    assert np.array_equal(s.Data_IR, ref)
    assert lines == []                       # not applicable: silent
    assert s.GLOBAL_History == ""


# --- shipped data -----------------------------------------------------------------

SHIPPED = {"ARI-C": (78, 22, 1550, 48000.0), "ARI-B-early": (25, 22, 1550, 48000.0),
           "ARI-B-late": (152, 22, 1550, 48000.0), "HUTUBS-meas": (96, 19, 440, 44100.0),
           "FABIAN-meas": (11, 91, 11950, 44100.0)}


def test_shipped_profile_set():
    assert set(rp.profile_ids()) == set(SHIPPED)


@pytest.mark.parametrize("pid", sorted(SHIPPED))
def test_shipped_profiles_load_with_the_expected_shapes(pid):
    n_sub, n_ring, n_dir, fs = SHIPPED[pid]
    p = rp.load_profile(pid)
    assert p.profile_id == pid and p.fs_hz == fs
    assert len(p.subjects) == n_sub
    assert p.gain_db.shape == (n_ring, 2, 294) and p.freq_hz.shape == (294,)
    assert p.dir_az10.shape == p.dir_el10.shape == p.dir_ring.shape == (n_dir,)
    assert len(np.unique(rp._codes(p.dir_az10, p.dir_el10))) == n_dir
    assert p.dir_ring.min() == 0 and p.dir_ring.max() == n_ring - 1
    assert np.all((0 <= p.dir_az10) & (p.dir_az10 < 3600))
    assert np.all(np.isfinite(p.gain_db)) and np.abs(p.gain_db).max() < 15.0
    assert p.require_attrs


def test_shipped_subject_lists_are_disjoint_and_hutubs_subjects_are_in_the_model():
    sets = {pid: rp.load_profile(pid).subjects for pid in SHIPPED}
    ids = sorted(sets)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            assert not (sets[a] & sets[b]), (a, b)
    rep = rp.load_repair147()
    assert set(rep.subs) == sets["HUTUBS-meas"]
    assert rep.betas.shape == (96, 2) and rep.T.shape == (2, 201) and rep.F.shape == (201,)
    assert rep.rho.shape == (len(rep.els), 2)


def test_shipped_file_paths_avoid_the_gitignored_cache_pattern():
    for f in os.listdir(rp.PROFILE_DIR):
        assert "cache" not in f.lower()
    assert "cache" not in os.path.abspath(rp.PROFILE_DIR).lower().replace("pytest-cache", "")


# --- generate_sofa integration -------------------------------------------------------

def _run_manifest(tmp_path, sofa_common, jobs, **over):
    import core.scripts.generate_sofa as gs
    from core.subprocess_utils import write_manifest
    mp = write_manifest(str(tmp_path), sofa_common(target_radius=1.5, hrir_length=256, **over), jobs)
    return gs.run_manifest(mp)


def test_unmatched_file_is_mastered_identically_with_the_options_on(
        tmp_path, capsys, synthetic_sofa_file, sofa_common):
    """A synthetic file matches no shipped profile: output is bit-identical to the
    options-off run, one [Rig] line is printed per input (not per sample rate),
    and the [JOB OK] lines are intact."""
    import sofar as sf
    src = synthetic_sofa_file(tmp_path / "src.sofa", n_points=96, onset=40)
    jobs = [{"input": src, "output": str(tmp_path / f"o{i}.sofa"), "target_fs": fs, "dfeq": dfeq}
            for i, (fs, dfeq) in enumerate([(44100, False), (44100, True), (48000, False)])]
    assert _run_manifest(tmp_path, sofa_common, jobs,
                         rig_correction=False, hutubs_14k7_repair=False) == 0
    off_out = capsys.readouterr().out
    off = [sf.read_sofa(j["output"], verbose=False).Data_IR.copy() for j in jobs]
    assert "[Rig]" not in off_out

    assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=True, hutubs_14k7_repair=True) == 0
    on_out = capsys.readouterr().out
    assert on_out.count("[Rig]") == 1 and "nothing applied" in on_out
    assert on_out.count("[JOB OK] ") == 3 and "[JOB FAIL]" not in on_out
    for j, ref in zip(jobs, off):
        assert np.array_equal(sf.read_sofa(j["output"], verbose=False).Data_IR, ref)


def test_mastered_output_carries_marker_and_is_refused_on_remaster(
        tmp_path, capsys, monkeypatch, synthetic_sofa_file, sofa_common):
    """Round trip through the real mastering function: the output of a corrected
    file has the History marker in every variant, and feeding it back in applies
    nothing (the matcher refuses it). With the options off or an unmatched file,
    History is unchanged."""
    import sofar as sf
    from core.sofa_io import read_sofa_robust
    src = synthetic_sofa_file(tmp_path / "src.sofa", fs=48000, n_points=96, onset=40)
    s = sf.read_sofa(src, verbose=False)
    pdir = str(tmp_path / "profiles")
    write_profile(pdir, pid="SYN-A", subjects=("NH0001",), require=("Title=HRTF X",),
                  positions=np.asarray(s.SourcePosition))
    monkeypatch.setattr(rp, "PROFILE_DIR", pdir)
    rp.load_profile.cache_clear()
    real_attrs = rp.sofa_attrs
    # make the synthetic file look like a matching one, but keep the real History
    monkeypatch.setattr(rp, "sofa_attrs", lambda sofa: {**real_attrs(sofa), **ATTRS})
    base_history = str(s.GLOBAL_History)
    jobs = [{"input": src, "output": str(tmp_path / f"on{i}.sofa"), "target_fs": fs, "dfeq": dfeq}
            for i, (fs, dfeq) in enumerate([(44100, False), (48000, True)])]
    assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=True) == 0
    assert "applied rig correction (SYN-A)" in capsys.readouterr().out
    for j in jobs:
        h = str(read_sofa_robust(j["output"]).GLOBAL_History)
        assert h.endswith("SOFA Buddy rig-artefact correction: profile SYN-A")
        assert h.startswith(base_history)

    # fed back in (same file after resampling would not match by rate; use 48000 output)
    again = [{"input": jobs[1]["output"], "output": str(tmp_path / "again.sofa"),
              "target_fs": 48000, "dfeq": False}]
    assert _run_manifest(tmp_path, sofa_common, again, rig_correction=True) == 0
    out = capsys.readouterr().out
    assert "already corrected" in out and "applied" not in out
    again_sofa = read_sofa_robust(again[0]["output"])
    assert str(again_sofa.GLOBAL_History).count("rig-artefact correction") == 1
    rp.load_profile.cache_clear()

    # options off: output History is the source's, untouched
    off = [{"input": src, "output": str(tmp_path / "off.sofa"), "target_fs": 48000, "dfeq": False}]
    assert _run_manifest(tmp_path, sofa_common, off, rig_correction=False,
                         hutubs_14k7_repair=False) == 0
    assert str(read_sofa_robust(off[0]["output"]).GLOBAL_History) == base_history


def test_matching_file_is_corrected_before_mastering(tmp_path, capsys, monkeypatch,
                                                     synthetic_sofa_file, sofa_common):
    """With a profile covering the synthetic file, the corrected impulse responses
    are what gets mastered (output differs from options off) and the source file
    on disk is untouched."""
    import sofar as sf
    src = synthetic_sofa_file(tmp_path / "src.sofa", fs=48000, n_points=96, onset=40)
    s = sf.read_sofa(src, verbose=False)
    pdir = str(tmp_path / "profiles")
    write_profile(pdir, pid="SYN-A", subjects=("NH0001",), require=("Title=HRTF X",),
                  positions=np.asarray(s.SourcePosition))
    monkeypatch.setattr(rp, "PROFILE_DIR", pdir)
    rp.load_profile.cache_clear()
    monkeypatch.setattr(rp, "sofa_attrs", lambda sofa: {**ATTRS, "SourcePosition_Type": "spherical"})
    src_before = open(src, "rb").read()
    out_off, out_on = str(tmp_path / "off.sofa"), str(tmp_path / "on.sofa")
    mk = lambda out: [{"input": src, "output": out, "target_fs": 48000, "dfeq": False}]
    assert _run_manifest(tmp_path, sofa_common, mk(out_off),
                         rig_correction=False, hutubs_14k7_repair=False) == 0
    assert _run_manifest(tmp_path, sofa_common, mk(out_on), rig_correction=True) == 0
    out = capsys.readouterr().out
    assert "applied rig correction (SYN-A)" in out
    a = sf.read_sofa(out_off, verbose=False).Data_IR
    b = sf.read_sofa(out_on, verbose=False).Data_IR
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert open(src, "rb").read() == src_before
    rp.load_profile.cache_clear()
