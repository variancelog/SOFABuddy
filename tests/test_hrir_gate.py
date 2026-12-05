"""Per-HRIR reflection gate (core/hrir_gate.py): headless, synthetic impulse responses only."""

from types import SimpleNamespace

import numpy as np
import pytest

import core.hrir_gate as hg
from core.hrir_gate import HrirGateParams, apply_hrir_gate_option, gate_hrirs

FS = 48000.0
N = 300
T0 = 30                       # sample of the direct sound
PULSE = np.hanning(8)         # short click with energy from about 1 kHz to 6 kHz


def _ms(ms):
    return int(round(ms * 1e-3 * FS))


PAD = hg._pad_samples(FS, HrirGateParams())      # samples the gate adds to every impulse response (10 ms)


def _padded(x, extra=PAD):
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, extra)])


def _ir(refl=((3.5, 0.25),), t0=T0, n=N):
    h = np.zeros(n)
    h[t0:t0 + 8] += PULSE
    for ms, a in refl:
        k = t0 + _ms(ms)
        h[k:k + 8] += a * PULSE
    return h


def _set(refl=((3.5, 0.25),), az=(0.0, 90.0, 180.0, 270.0)):
    """(M, 2, N) with the same impulse at both ears of every direction, and matching positions."""
    sp = np.array([[a, 0.0, 1.0] for a in az])
    ir = np.tile(_ir(refl), (len(az), 2, 1))
    return ir, sp


def _spec_db(x, n=4096):
    return 20 * np.log10(np.abs(np.fft.rfft(x, n)) + 1e-12), np.fft.rfftfreq(n, 1 / FS)


def _ripple_std(x, lo=1000.0, hi=5000.0):
    db, f = _spec_db(x)
    m = (f >= lo) & (f <= hi)
    return float(np.std(db[m] - np.polyval(np.polyfit(f[m], db[m], 3), f[m])))


# --- parameters ---------------------------------------------------------------------

def test_defaults_are_the_winning_variant():
    p = HrirGateParams()
    assert (p.base_ms, p.far_ms) == (1.6, 2.4)
    assert p.law_hz == (640.0, 1200.0, 2000.0) and p.law_ms == (3.0, 2.2, 1.6)
    assert p.fade_in_hz == (450.0, 700.0) and p.fade_out_hz == (5000.0, 6500.0)
    assert p.guard_mults == (1.0, 1.5, 2.25) and p.guard_onset_tol == 0.5 and p.guard_max_energy == 0.10


def test_params_are_frozen():
    with pytest.raises(Exception):
        HrirGateParams().base_ms = 2.0


@pytest.mark.parametrize("kw", [
    dict(base_ms=0.0), dict(base_ms=3.0, far_ms=2.0), dict(law_ms=(3.0, 2.2)),
    dict(law_hz=(1200.0, 640.0, 2000.0)), dict(fade_in_hz=(700.0, 450.0)),
    dict(fade_out_hz=(5000.0, 0.0)), dict(fade_in_hz=(450.0, 5500.0)),
    dict(guard_mults=(1.5, 2.0)), dict(guard_mults=()), dict(guard_onset_tol=0.0),
    dict(guard_max_energy=0.0), dict(guard_max_energy=1.5), dict(upsample=0),
    dict(bank_ms=(1.6, 3.0)),      # does not reach 3.0 ms x 2.25
    dict(bank_ms=(3.0, 1.6, 7.0)),
])
def test_invalid_params_are_rejected(kw):
    with pytest.raises(ValueError):
        HrirGateParams(**kw)


def test_bad_input_shapes_are_rejected():
    ir, sp = _set()
    with pytest.raises(ValueError):
        gate_hrirs(ir[:, :1], FS, sp)
    with pytest.raises(ValueError):
        gate_hrirs(ir, FS, sp[:-1])
    with pytest.raises(ValueError):
        gate_hrirs(ir[0], FS, sp)


# --- what the gate does ---------------------------------------------------------------

def test_planted_late_reflection_ripple_is_removed():
    ir, sp = _set()
    out, rep = gate_hrirs(ir, FS, sp)
    clean = _ir(refl=())
    assert out.shape == ir.shape[:-1] + (N + PAD,)                 # longer by the pad: the whole correction is kept
    assert _ripple_std(ir[0, 0]) > 0.6                             # the ripple exists ...
    assert _ripple_std(out[0, 0]) < 0.1 * _ripple_std(ir[0, 0])    # ... and is gone
    assert np.max(np.abs(out[0, 0, :T0 + 100] - clean[:T0 + 100])) < 1e-2
    assert rep.n_hrirs == 8 and rep.n_ungated == 0 and rep.pad_samples == PAD


def test_impulse_without_late_energy_is_unchanged():
    ir, sp = _set(refl=())
    out, rep = gate_hrirs(ir, FS, sp)
    assert np.max(np.abs(out - _padded(ir))) < 1e-12              # nothing to remove: input unchanged, pad is silence
    assert (rep.n_lengthened, rep.n_ungated) == (0, 0)


def test_nothing_changes_above_the_fade_out_or_below_the_fade_in():
    ir, sp = _set()
    out, _ = gate_hrirs(ir, FS, sp)
    n = 8192
    Ri = np.fft.rfft(ir[0, 0], n)
    Ro = np.fft.rfft(out[0, 0], n)
    f = np.fft.rfftfreq(n, 1 / FS)
    peak = np.abs(Ri).max()
    # (not exactly zero: the correction is finite in time, which smears each bin a little)
    for m, tol in ((f < 300.0, 1e-2), (f > 8000.0, 1e-5)):
        assert np.max(np.abs(Ro[m] - Ri[m])) < tol * peak
    # and the in-band part really did change
    mid = (f > 1500) & (f < 4500)
    assert np.max(np.abs(Ro[mid] - Ri[mid])) > 0.05 * peak


def test_onset_and_itd_are_preserved():
    ir, sp = _set()
    ir = ir.copy()
    ir[:, 1] = np.stack([_ir(t0=T0 + 11)] * len(ir))               # right ear 11 samples later
    out, _ = gate_hrirs(ir, FS, sp)
    for a, b in ((ir, out),):
        d = np.abs(hg._onset_xc(b, 8) - hg._onset_xc(a, 8))
        assert d.max() <= 0.5
        assert np.abs(hg._onset_frac(b, 0.1, 8) - hg._onset_frac(a, 0.1, 8)).max() <= 0.5
    itd_in = hg._onset_xc(ir, 8)[:, 1] - hg._onset_xc(ir, 8)[:, 0]
    itd_out = hg._onset_xc(out, 8)[:, 1] - hg._onset_xc(out, 8)[:, 0]
    assert np.allclose(itd_in, 11, atol=0.6) and np.abs(itd_out - itd_in).max() <= 1.0


def test_guard_lengthens_the_gate_when_main_energy_is_late():
    """A first arrival and a stronger second one 2.5 ms later: a 1.6 ms gate would remove
    most of the energy, so the guard retries with a longer one."""
    h = _ir(refl=((2.5, 1.5),))
    ir = np.tile(h, (1, 2, 1))
    sp = np.array([[0.0, 0.0, 1.0]])
    out, rep = gate_hrirs(ir, FS, sp)
    assert rep.n_lengthened == 2 and rep.n_ungated == 0
    # the late peak survives (a plain 1.6 ms gate would have removed it)
    k = T0 + _ms(2.5)
    assert np.abs(out[0, 0, k:k + 8]).max() > 0.5 * np.abs(h[k:k + 8]).max()


def test_guard_leaves_an_hrir_ungated_when_no_length_is_acceptable():
    h = _ir(refl=((4.6, 1.5),), n=400)                              # main energy 4.6 ms after the onset
    out, rep = gate_hrirs(np.tile(h, (1, 2, 1)), FS, np.array([[0.0, 0.0, 1.0]]))
    assert rep.n_ungated == 2 and rep.n_lengthened == 0
    assert np.array_equal(out[0, 0], _padded(h))


def test_far_ear_gets_the_longer_gate():
    """Source at azimuth 90 is on the left: the left ear is near (1.6 ms), the right ear far (2.4 ms).
    A reflection 1.7 ms after the onset is mostly cut at the near ear and kept at the far ear."""
    ir, sp = _set(refl=((1.7, 0.25),), az=(90.0,))
    out, rep = gate_hrirs(ir, FS, sp)
    clean = _padded(_ir(refl=()))
    near = np.sum((out[0, 0] - clean) ** 2)
    far = np.sum((out[0, 1] - clean) ** 2)
    assert rep.n_ungated == 0 and far > 1.5 * near
    # on the median plane both ears are the same
    ir0, sp0 = _set(refl=((1.7, 0.25),), az=(0.0,))
    o0, _ = gate_hrirs(ir0, FS, sp0)
    assert np.allclose(o0[0, 0], o0[0, 1])


def test_input_is_not_modified_and_blocking_does_not_change_the_result():
    ir, sp = _set()
    before = ir.copy()
    out1, _ = gate_hrirs(ir, FS, sp)
    assert np.array_equal(ir, before)
    big = np.tile(ir, (400, 1, 1))                                  # 3200 HRIRs: several blocks
    out2, rep = gate_hrirs(big, FS, np.tile(sp, (400, 1)))
    assert rep.n_hrirs == 3200 and np.allclose(out2[:4], out1, atol=1e-12)


# --- the hook used by generate_sofa ---------------------------------------------------

def fake_sofa(history="", ir=None, sp=None, with_history=True):
    ir0, sp0 = _set()
    s = SimpleNamespace(Data_IR=ir0 if ir is None else ir, Data_SamplingRate=FS,
                        SourcePosition=sp0 if sp is None else sp, SourcePosition_Type="spherical")
    if with_history:
        s.GLOBAL_History = history
    return s


def test_hook_off_is_a_bit_identical_passthrough():
    s = fake_sofa()
    before = s.Data_IR
    lines = []
    assert apply_hrir_gate_option(s, False, log=lines.append) is False
    assert s.Data_IR is before and lines == [] and s.GLOBAL_History == ""


def test_hook_gates_logs_once_and_appends_a_marker():
    s = fake_sofa(history="made by hand")
    before = s.Data_IR.copy()
    lines = []
    assert apply_hrir_gate_option(s, True, log=lines.append) is True
    assert not np.array_equal(s.Data_IR, before) and s.Data_IR.shape == before.shape[:-1] + (N + PAD,)
    assert len(lines) == 1 and "8 of 8 HRIRs gated" in lines[0] and "ungated" in lines[0]
    assert s.GLOBAL_History == "made by hand; SOFA Buddy HRIR reflection gate: 1.6-3 ms"
    s2 = fake_sofa()
    apply_hrir_gate_option(s2, True, log=lambda m: None)
    assert s2.GLOBAL_History == "SOFA Buddy HRIR reflection gate: 1.6-3 ms"


def test_hook_refuses_a_second_application():
    s = fake_sofa(history="x; SOFA Buddy " + hg.HISTORY_TAG + ": 1.6-3 ms")
    before = s.Data_IR.copy()
    lines = []
    assert apply_hrir_gate_option(s, True, log=lines.append) is False
    assert np.array_equal(s.Data_IR, before) and "already gated" in lines[0]
    s = fake_sofa()
    apply_hrir_gate_option(s, True, log=lambda m: None)
    once = s.Data_IR.copy()
    assert apply_hrir_gate_option(s, True, log=lambda m: None) is False
    assert np.array_equal(s.Data_IR, once)


def test_hook_adds_history_when_the_file_has_none():
    class Strict(SimpleNamespace):          # like sofar: unknown attributes are rejected
        def __setattr__(self, name, value):
            if name == "GLOBAL_History":
                raise TypeError("GLOBAL_History is an invalid attribute")
            super().__setattr__(name, value)

        def add_attribute(self, name, value):
            super().__setattr__(name, value)

    s = Strict(**vars(fake_sofa(with_history=False)))
    assert apply_hrir_gate_option(s, True, log=lambda m: None)
    assert hg.HISTORY_TAG in s.GLOBAL_History


def test_hook_skips_files_that_are_not_binaural():
    s = fake_sofa(ir=np.zeros((4, 3, N)))
    lines = []
    assert apply_hrir_gate_option(s, True, log=lines.append) is False
    assert "nothing applied" in lines[0] and s.GLOBAL_History == ""


def test_hook_accepts_cartesian_positions():
    ir, sp = _set(az=(90.0, 270.0))
    a = np.deg2rad(sp[:, 0])
    cart = np.stack([np.cos(a), np.sin(a), np.zeros(len(a))], axis=1)
    s = fake_sofa(ir=ir, sp=cart)
    s.SourcePosition_Type = "cartesian"
    ref, _ = gate_hrirs(ir, FS, sp)
    apply_hrir_gate_option(s, True, log=lambda m: None)
    assert np.allclose(s.Data_IR, ref)


# --- generate_sofa integration --------------------------------------------------------

def _run_manifest(tmp_path, sofa_common, jobs, **over):
    import core.scripts.generate_sofa as gs
    from core.subprocess_utils import write_manifest
    mp = write_manifest(str(tmp_path), sofa_common(target_radius=1.5, hrir_length=256, **over), jobs)
    return gs.run_manifest(mp)


def test_setting_reaches_the_script_and_default_off_is_bit_identical(
        tmp_path, capsys, synthetic_sofa_file, sofa_common):
    import sofar as sf
    src = synthetic_sofa_file(tmp_path / "src.sofa", n_points=96, onset=40)
    jobs = [{"input": src, "output": str(tmp_path / f"o{i}.sofa"), "target_fs": 44100, "dfeq": dfeq}
            for i, dfeq in enumerate([False, True])]
    assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=False, hutubs_14k7_repair=False) == 0
    base_out = capsys.readouterr().out
    base = [sf.read_sofa(j["output"], verbose=False) for j in jobs]
    assert "[Gate]" not in base_out and "[JOB OK]" in base_out
    assert all(hg.HISTORY_TAG not in str(getattr(b, "GLOBAL_History", "")) for b in base)

    # explicit false (what the default setting sends) is identical to leaving the key out
    assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=False, hutubs_14k7_repair=False,
                         hrir_reflection_gate=False) == 0
    capsys.readouterr()
    for j, b in zip(jobs, base):
        assert np.array_equal(sf.read_sofa(j["output"], verbose=False).Data_IR, b.Data_IR)

    assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=False, hutubs_14k7_repair=False,
                         hrir_reflection_gate=True) == 0
    on_out = capsys.readouterr().out
    assert on_out.count("[Gate] HRIR reflection gate applied") == 1      # once per input, not per job
    assert on_out.count("[JOB OK]") == 2 and "[JOB FAIL]" not in on_out
    for j, b in zip(jobs, base):
        o = sf.read_sofa(j["output"], verbose=False)
        assert hg.HISTORY_TAG in str(o.GLOBAL_History)
        assert o.Data_IR.shape == b.Data_IR.shape


# --- band-limited: nothing outside the band, even where the file has almost no energy -----

def _steep_set(M=150, n=256, fs=FS, seed=3):
    """HRIR-like set whose top octave is about 100 dB down (Gaussian spectrum), with a rig reflection
    3.5 ms behind the direct sound. Returns (hrirs, positions)."""
    rng = np.random.default_rng(seed)
    k = np.arange(M) + 0.5
    az = (np.degrees(np.pi * (1 + 5 ** 0.5) * k)) % 360.0
    el = np.degrees(np.arcsin(1 - 2 * k / M))
    f = np.fft.rfftfreq(n, 1 / fs)
    gauss = np.exp(-(f / 5000.0) ** 2) + 1e-5                        # steep roll-off onto a -100 dB floor
    ir = np.zeros((M, 2, n))
    for m in range(M):
        for e in range(2):
            t0 = 40 + 6 * np.sin(np.radians(az[m])) * (1 if e == 0 else -1) + rng.uniform(-1, 1)
            a = 0.12 + 0.1 * rng.random()
            H = gauss * (0.5 + rng.random() * 0.1) * np.exp(-2j * np.pi * f * t0 / fs)
            H = H * (1 + a * np.exp(-2j * np.pi * f * 3.5e-3) * (1 + 0.2 * rng.standard_normal()))
            ir[m, e] = np.fft.irfft(H, n)
    return ir, np.column_stack([az, el, np.ones(M)])


def _df_db(ir, nfft=16384):
    return 10 * np.log10(np.mean(np.abs(np.fft.rfft(ir, nfft, axis=-1)) ** 2, axis=0) + 1e-300)


def test_diffuse_field_outside_the_band_is_untouched_even_where_the_file_is_empty():
    ir, sp = _steep_set()
    out, rep = gate_hrirs(ir, FS, sp)
    f = np.fft.rfftfreq(16384, 1 / FS)
    A, B = _df_db(ir), _df_db(out)
    assert A[:, f > 20000].max() < A.max() - 90                      # the premise: a nearly empty top octave
    d = np.abs(B - A)
    assert d[:, (f > 8000) | (f < 300)].max() < 0.02                 # no bin, however quiet (100 dB down), moves by more than 0.02 dB
    assert d[:, (f > 1000) & (f < 5000)].max() > 0.05                # while the gate did act in its band
    assert rep.n_ungated == 0


def test_per_hrir_change_above_8k_is_small_relative_to_the_diffuse_field_band_energy():
    """What DFEQ sees is the band energy of the whole set (its filter is built from the diffuse field), so a
    single HRIR's out-of-band change is judged against that, not against its own (possibly empty) band.
    This synthetic set is far harsher than real files (top octave 100 dB down, a 12-22% rig reflection): there the
    worst HRIR's change in the empty 16-24 kHz band is about the size of the set's own band energy (a hard cut of
    the correction gives 900-2800 times that); on real ARI files it is about 50 dB below it."""
    ir, sp = _steep_set()
    out, _ = gate_hrirs(ir, FS, sp)
    n = 512
    f = np.fft.rfftfreq(n, 1 / FS)
    X = np.abs(np.fft.rfft(ir, n, axis=-1)) ** 2
    D = np.abs(np.fft.rfft(out - _padded(ir), n, axis=-1)) ** 2
    for lo, hi, tol in ((8000, 12000, 1e-2), (12000, 16000, 1e-2), (16000, 20000, 3.0), (20000, 24001, 3.0)):
        m = (f >= lo) & (f < hi)
        assert (D[..., m].sum(-1) / X[..., m].sum((-1, -2)).mean() * 2).max() < tol


def test_the_whole_correction_fits_in_the_padded_length():
    ir, sp = _steep_set()
    out, _ = gate_hrirs(ir, FS, sp)
    delta = out - _padded(ir)
    assert out.shape[-1] == ir.shape[-1] + PAD
    assert np.abs(delta[..., -3:]).max() < 1e-4 * np.abs(ir).max()    # the correction has died away inside the pad, no hard cut
    assert np.abs(delta[..., ir.shape[-1]:]).max() > 0                  # and it really does use the pad


@pytest.mark.parametrize("fs,pad_ms", [(48000.0, 10.0), (44100.0, 10.0), (96000.0, 4.0)])
def test_output_is_longer_by_pad_ms_whatever_the_rate_and_input_length(fs, pad_ms):
    for n in (256, 300, 512):
        ir = np.tile(_ir(n=n), (2, 2, 1))
        sp = np.array([[0.0, 0.0, 1.0], [90.0, 0.0, 1.0]])
        out, rep = gate_hrirs(ir, fs, sp, HrirGateParams(pad_ms=pad_ms))
        extra = int(np.ceil(pad_ms * 1e-3 * fs))
        assert out.shape == (2, 2, n + extra) and rep.pad_samples == extra
        assert np.all(np.isfinite(out)) and np.abs(out[..., :n] - ir).max() < 0.5 * np.abs(ir).max()


def test_pad_ms_is_validated():
    for bad in (0.0, -1.0, 150.0):
        with pytest.raises(ValueError):
            HrirGateParams(pad_ms=bad)


def test_mastering_with_dfeq_adds_no_late_energy(tmp_path, synthetic_sofa_file, sofa_common):
    """The gate's own out-of-band residue used to be amplified by DFEQ (which builds its filter from the
    gated set) into a late burst near Nyquist. With the gate on, no HRIR may get more late energy than
    with it off."""
    import sofar as sf
    ir, sp = _steep_set(M=120)
    src = synthetic_sofa_file(tmp_path / "src.sofa", n_points=24, onset=40)
    s = sf.read_sofa(src, verbose=False)
    s.Data_IR = ir
    s.SourcePosition = sp
    s.Data_SamplingRate = FS
    sf.write_sofa(src, s)
    jobs = [{"input": src, "output": str(tmp_path / "o.sofa"), "target_fs": 48000, "dfeq": True}]
    outs = {}
    for gate in (False, True):
        jobs[0]["output"] = str(tmp_path / f"o{int(gate)}.sofa")
        assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=False, hutubs_14k7_repair=False,
                             lf_extend=True, hrir_reflection_gate=gate) == 0
        outs[gate] = np.asarray(sf.read_sofa(jobs[0]["output"], verbose=False).Data_IR)
    # DFEQ builds its filter from the gated set's diffuse field; if the gate had changed the (nearly empty)
    # top band, the mastered output's top band would change by orders of magnitude (it did: x0.01 here
    # with the old hard cut, and a late burst on real ARI files)
    f = np.fft.rfftfreq(outs[True].shape[-1], 1 / FS)
    hf = {g: np.sum(np.abs(np.fft.rfft(o, axis=-1))[..., f > 18000] ** 2) for g, o in outs.items()}
    assert 0.8 < hf[True] / hf[False] < 1.25
    late = {g: np.abs(o[..., 200:]).max(-1) / np.abs(o).max(-1) for g, o in outs.items()}
    for thr in (0.2, 0.5):
        assert (late[True] > thr).sum() <= (late[False] > thr).sum()
    assert late[True].max() <= late[False].max() + 0.02


def test_short_processing_length_does_not_bring_the_late_burst_back(tmp_path, capsys, synthetic_sofa_file,
                                                                    sofa_common):
    """With processing_length 512 and a 96 kHz target, mastering crops the lengthened gated responses
    back to exactly the original samples. That crop must be faded, or it is the old hard cut again."""
    import sofar as sf
    ir, sp = _steep_set(M=120)
    src = synthetic_sofa_file(tmp_path / "src.sofa", n_points=24, onset=40)
    s = sf.read_sofa(src, verbose=False)
    s.Data_IR = ir
    s.SourcePosition = sp
    s.Data_SamplingRate = FS
    sf.write_sofa(src, s)
    outs = {}
    for gate in (False, True):
        jobs = [{"input": src, "output": str(tmp_path / f"p{int(gate)}.sofa"), "target_fs": 96000, "dfeq": True}]
        assert _run_manifest(tmp_path, sofa_common, jobs, rig_correction=False, hutubs_14k7_repair=False,
                             lf_extend=False, processing_length=512, hrir_reflection_gate=gate) == 0
        outs[gate] = np.asarray(sf.read_sofa(jobs[0]["output"], verbose=False).Data_IR)
    assert "faded the cut" in capsys.readouterr().out
    assert outs[True].shape == outs[False].shape
    # an unfaded cut splashes into the nearly empty top band, and DFEQ (built from the gated set) then
    # pulls that band down (x0.25 here without the fade). Relative to 1-10 kHz, so the peak
    # normalisation of each output drops out.
    f = np.fft.rfftfreq(outs[True].shape[-1], 1 / 96000)
    P = {g: np.abs(np.fft.rfft(o, axis=-1)) ** 2 for g, o in outs.items()}
    hf = {g: p[..., f > 18000].sum() / p[..., (f > 1000) & (f <= 10000)].sum() for g, p in P.items()}
    assert 0.8 < hf[True] / hf[False] < 1.25
    late = {g: np.abs(o[..., 200:]).max(-1) / np.abs(o).max(-1) for g, o in outs.items()}
    for thr in (0.2, 0.5):
        assert (late[True] > thr).sum() <= (late[False] > thr).sum()
    assert late[True].max() <= late[False].max() + 0.02
