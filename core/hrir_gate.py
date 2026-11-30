"""Per-HRIR reflection gate for measured SOFA files (optional step of SOFA mastering).

Cuts each impulse response a short time after its own arrival, so late rig
reflections (arriving more than about 1.6 ms after the direct sound) are removed
from the individual HRIRs. Unlike the DFHRTF reflection gate (core/reflection_gate.py),
which cleans only the diffuse-field curve, this cleans the impulses themselves.

The gate is windowed per frequency: 1.6 ms from 2 kHz up, 2.2 ms at 1.2 kHz and
3.0 ms at 640 Hz and below, faded in over 450-700 Hz and out over 5.0-6.5 kHz.
The correction (gated minus original) is zero outside that band by construction. A band-limited
correction rings a little before and after the part of the impulse response it corrects, and
cutting that ringing off abruptly would leave a trace of energy in the nearly empty top band of
ARI files, which DFEQ in mastering turns into ringing near Nyquist. So the correction is never
cut off abruptly: each response is extended with silence (pad_ms, 10 ms by default) before
gating so the ringing after the response has room, and the correction is faded in smoothly around
each response's own onset (zero from 0.75 ms before it, well before the gate starts to act and
where mastering's onset alignment trims the start) and faded out smoothly over the second half of
the extra length. The returned impulse responses are therefore pad_ms longer than the input;
mastering pads or crops every file to its processing length and then crops to the requested HRIR
length, so the final file length is not affected.

The 1.6 ms part grows with how far an ear is from the source, to 2.4 ms at the far
ear (the longer of the two lengths applies). A guard lengthens the gate, or leaves
an HRIR ungated, when gating would move its onset or remove much of its energy.

It cannot tell a rig reflection from a real torso/shoulder reflection, so on
torso-accurate data it removes a few tenths of a dB of real far-ear energy at
0.6-2.5 kHz. Intended for measured files only, never for simulated ones.

The parameters are the dataclass defaults (the winning variant of the
measurement-artefact experiments); only on/off is a setting. Nothing here
imports scipy.signal at module load (it is imported on first use).
"""
from dataclasses import dataclass

import numpy as np

HISTORY_TAG = "HRIR reflection gate"


@dataclass(frozen=True)
class HrirGateParams:
    base_ms: float = 1.6                       # gate length at the near ear / median plane, from law_hz[-1] up
    far_ms: float = 2.4                        # the near-ear length grows to this at the far ear (90 deg lateral)
    law_hz: tuple = (640.0, 1200.0, 2000.0)    # frequency law T(f): knots (Hz) ...
    law_ms: tuple = (3.0, 2.2, 1.6)            # ... and lengths (ms); log-frequency interpolation, flat outside
    fade_in_hz: tuple = (450.0, 700.0)        # no gating below the first, full gating above the second
    fade_out_hz: tuple = (5000.0, 6500.0)     # full gating below the first, none above the second
    bank_ms: tuple = (1.6, 1.8, 2.05, 2.35, 2.7, 3.0, 3.45, 3.95, 4.55, 5.2, 6.0, 7.0)
    guard_mults: tuple = (1.0, 1.5, 2.25)      # lengths tried in turn (multipliers); all failing leaves the HRIR ungated
    guard_onset_tol: float = 0.5               # samples an onset may move
    guard_max_energy: float = 0.10             # fraction of an HRIR's energy the gate may remove
    pad_ms: float = 10.0                       # silence appended before gating so the whole band-limited correction fits; the output is this much longer
    ramp_before_ms: float = 0.75               # the correction is zero this long before each HRIR's own onset ...
    ramp_after_ms: float = 0.5                 # ... and reaches full size this long after it (the gate itself starts to act >= 1.2 ms after the onset)
    upsample: int = 8                          # onset detection oversampling

    def __post_init__(self):
        def bad(msg):
            raise ValueError(f"HrirGateParams: {msg}")
        if not (0 < self.base_ms <= self.far_ms):
            bad("need 0 < base_ms <= far_ms")
        if len(self.law_hz) != len(self.law_ms) or len(self.law_hz) < 2:
            bad("law_hz and law_ms must have the same length (at least 2)")
        if any(b <= a for a, b in zip(self.law_hz, self.law_hz[1:])) or self.law_hz[0] <= 0:
            bad("law_hz must be positive and increasing")
        if any(t <= 0 for t in self.law_ms):
            bad("law_ms must be positive")
        for name, pair in (("fade_in_hz", self.fade_in_hz), ("fade_out_hz", self.fade_out_hz)):
            if len(pair) != 2 or not (0 < pair[0] < pair[1]):
                bad(f"{name} must be (start, end) with 0 < start < end")
        if self.fade_in_hz[1] > self.fade_out_hz[0]:
            bad("fade-in must finish before the fade-out starts")
        if any(b <= a for a, b in zip(self.bank_ms, self.bank_ms[1:])) or self.bank_ms[0] <= 0:
            bad("bank_ms must be positive and increasing")
        if not self.guard_mults or self.guard_mults[0] != 1.0 or any(b <= a for a, b in zip(self.guard_mults, self.guard_mults[1:])):
            bad("guard_mults must start at 1.0 and increase")
        if self.guard_onset_tol <= 0 or not (0 < self.guard_max_energy <= 1):
            bad("guard_onset_tol must be > 0 and guard_max_energy in (0, 1]")
        if not (0 < self.pad_ms <= 100):
            bad("pad_ms must be in (0, 100]")
        if not (0 < self.ramp_before_ms <= 5) or not (0 <= self.ramp_after_ms <= 1.0):
            bad("ramp_before_ms must be in (0, 5] and ramp_after_ms in [0, 1]")
        if self.upsample < 1:
            bad("upsample must be >= 1")
        top = max(self.base_ms, self.far_ms, *self.law_ms) * self.guard_mults[-1]
        if top > self.bank_ms[-1] + 1e-9:
            bad(f"bank_ms must reach the longest gate ({top:.2f} ms)")


@dataclass(frozen=True)
class HrirGateReport:
    n_hrirs: int          # impulse responses processed (directions x ears)
    pad_samples: int      # samples by which the returned impulse responses are longer than the input
    n_lengthened: int     # gated, but only after the guard lengthened the gate
    n_ungated: int        # left untouched because the guard never accepted a gate


# --------------------------------------------------------------------------- onset detection
def _chunks(x, n=1500):
    for s in range(0, x.shape[0], n):
        yield s, x[s:s + n]


def _onset_frac(ir, frac, up):
    """First sample where |up-times-oversampled h| exceeds frac * its peak (fractional samples)."""
    from scipy.signal import resample_poly
    sh = ir.shape[:-1]
    x = ir.reshape(-1, ir.shape[-1])
    out = np.zeros(x.shape[0])
    for s, xb in _chunks(x):
        a = np.abs(resample_poly(xb, up, 1, axis=-1))
        out[s:s + len(xb)] = np.argmax(a > frac * a.max(-1, keepdims=True), axis=-1) / up
    return out.reshape(sh)


def _minphase(x):
    N = x.shape[-1]
    nfft = 4 * N
    H = np.fft.rfft(x, nfft, axis=-1)
    lm = np.log(np.abs(H) + 1e-9 * np.abs(H).max(-1, keepdims=True) + 1e-30)
    c = np.fft.irfft(lm, nfft, axis=-1)
    w = np.zeros(nfft)
    w[0] = 1
    w[1:nfft // 2] = 2
    w[nfft // 2] = 1
    return np.fft.irfft(np.exp(np.fft.rfft(c * w, nfft, axis=-1)), nfft, axis=-1)[..., :N]


def _onset_xc(ir, up):
    """Delay of h relative to its own minimum-phase version (cross-correlation peak with
    parabolic interpolation) plus the 10%-of-peak onset of that minimum-phase version."""
    sh = ir.shape[:-1]
    x = ir.reshape(-1, ir.shape[-1])
    N = x.shape[-1]
    L = 4 * N
    out = np.zeros(x.shape[0])
    for s, xb in _chunks(x):
        hm = _minphase(xb)
        X = np.fft.rfft(xb, L, axis=-1) * np.conj(np.fft.rfft(hm, L, axis=-1))
        r = np.fft.irfft(X, L, axis=-1)[:, :N]
        k = np.argmax(r, axis=-1)
        i = np.arange(len(k))
        k1 = np.clip(k, 1, N - 2)
        y0, y1, y2 = r[i, k1 - 1], r[i, k1], r[i, k1 + 1]
        den = y0 - 2 * y1 + y2
        d = np.where(np.abs(den) > 1e-30, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-30, den, 1.0), 0.0)
        out[s:s + len(xb)] = k + np.where((k >= 1) & (k < N - 1), d, 0.0) + _onset_frac(hm, 0.1, up)
    return out.reshape(sh)


# --------------------------------------------------------------------------- gate
def _log_fade(f, flo, fhi):
    """0 below flo, 1 above fhi, raised cosine in log-frequency between."""
    W = np.zeros_like(f)
    m = (f > flo) & (f < fhi)
    W[m] = 0.5 * (1 - np.cos(np.pi * np.log(f[m] / flo) / np.log(fhi / flo)))
    W[f >= fhi] = 1.0
    return W


def _gate_win(t0, T_ms, fs, N):
    """(K,) onsets and lengths -> (K, N) window: flat until t0+0.75T, raised cosine to 0 at t0+1.25T."""
    T = T_ms * 1e-3 * fs
    a = (t0 + 0.75 * T)[:, None]
    b = (t0 + 1.25 * T)[:, None]
    t = np.arange(N)[None, :]
    return np.where(t <= a, 1.0, np.where(t >= b, 0.0, 0.5 * (1 + np.cos(np.pi * (t - a) / (b - a)))))


def _far_u(sp):
    """(2M,) per (direction, ear), ear fastest: 0 at the near ear or on the median plane, 1 at the far ear at 90 deg lateral."""
    az = np.deg2rad(sp[:, 0])
    el = np.deg2rad(sp[:, 1])
    lat = np.arcsin(np.clip(np.sin(az) * np.cos(el), -1, 1))
    s = np.stack([lat, -lat], axis=1)
    return np.maximum(0.0, -np.sin(s)).reshape(-1)


def _smootherstep(u):
    """0 -> 1 on u in [0, 1] with zero first and second derivatives at both ends (very low spectral sidelobes)."""
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _pad_samples(fs, p):
    return int(np.ceil(p.pad_ms * 1e-3 * fs))


def _gate_bank(x, t0, Tlat, mult, fs, p, block=800):
    """Gate length T(f,u) = mult * max(Tlat(u), law(f)) per HRIR and frequency. Gating is linear in the
    window, so the correction (gated minus original) is a blend of the two neighbouring bank-length
    gated spectra (linear weights in log T) minus the original, all scaled by the band weight E(f), so it
    is zero outside the band. The correction is built explicitly and added to the untouched original.
    x is (K, N); the result is (K, N + pad) because the correction is kept whole (no wrap-around: the FFT
    is at least four times the padded length)."""
    K, N0 = x.shape
    N = N0 + _pad_samples(fs, p)
    nfft = 1 << int(np.ceil(np.log2(4 * N)))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    E = _log_fade(f, *p.fade_in_hz) * (1 - _log_fade(f, *p.fade_out_hz))
    Tl = np.interp(np.log(np.maximum(f, 1.0)), np.log(p.law_hz), p.law_ms)
    lb = np.log(p.bank_ms)
    idx = np.arange(len(lb))
    out = np.zeros((K, N))
    e0 = N0 + (N - N0) // 2                                   # the correction fades out over the second half of the pad
    tail = 1.0 - _smootherstep(np.clip((np.arange(N) - e0) / max(N - e0, 1), 0.0, 1.0))
    for s in range(0, K, block):
        xb = x[s:s + block]
        k = len(xb)
        Tb = np.maximum(Tlat[s:s + block, None], Tl[None, :]) * mult
        pos = np.interp(np.log(Tb).ravel(), lb, idx).reshape(Tb.shape)
        xp = np.zeros((k, N))
        xp[:, :N0] = xb
        H = np.fft.rfft(xp, nfft, axis=-1)
        Y = -E * H
        for i, T in enumerate(p.bank_ms):
            wi = np.clip(1 - np.abs(pos - i), 0, 1) * E
            if not wi.any():
                continue
            Y = Y + wi * np.fft.rfft(xp * _gate_win(t0[s:s + block], np.full(k, T), fs, N), nfft, axis=-1)
        d = np.fft.irfft(Y, nfft, axis=-1)[:, :N]
        a, b = p.ramp_before_ms * 1e-3 * fs, p.ramp_after_ms * 1e-3 * fs
        u = np.clip((np.arange(N)[None, :] - (t0[s:s + block, None] - a)) / (a + b), 0.0, 1.0)
        out[s:s + block] = xp + d * _smootherstep(u) * tail[None, :]
    return out


def gate_hrirs(hrirs, fs, source_positions, params=None):
    """Gate every impulse response after its own onset.

    hrirs: (M, 2, N); fs in Hz; source_positions: (M, >=2) spherical, azimuth and elevation
    in degrees (azimuth counter-clockwise, so the left ear is near for azimuth +90).
    Returns (gated (M, 2, N + pad) float64, HrirGateReport): the impulse responses come back pad_ms
    longer than they went in (see the module docstring); the extra samples hold the tail of the correction.
    """
    p = params if params is not None else HrirGateParams()
    ir = np.asarray(hrirs, dtype=np.float64)
    sp = np.asarray(source_positions, dtype=np.float64)
    if ir.ndim != 3 or ir.shape[1] != 2:
        raise ValueError(f"hrirs must have shape (M, 2, N), got {ir.shape}")
    if sp.ndim != 2 or sp.shape[0] != ir.shape[0] or sp.shape[1] < 2:
        raise ValueError("source_positions must be (M, >=2) matching hrirs")
    M, R, N = ir.shape
    x = ir.reshape(-1, N)
    K = x.shape[0]
    up = p.upsample
    P = _pad_samples(fs, p)
    on_xc = _onset_xc(ir, up).reshape(-1)             # where each gate window starts
    xr = np.pad(x, ((0, 0), (0, P)))                  # the guard compares padded output with equally padded input
    ref_p10 = _onset_frac(xr, 0.1, up)
    ref_xc = _onset_xc(xr, up)
    Tlat = p.base_ms + (p.far_ms - p.base_ms) * _far_u(sp)
    out = np.zeros((K, N + P))
    stage = np.full(K, len(p.guard_mults))
    pend = np.arange(K)
    Eraw = np.sum(x ** 2, axis=-1) + 1e-30
    for si, mult in enumerate(p.guard_mults):
        if pend.size == 0:
            break
        y = _gate_bank(x[pend], on_xc[pend], Tlat[pend], mult, fs, p)
        d_on = np.maximum(np.abs(_onset_frac(y, 0.1, up) - ref_p10[pend]), np.abs(_onset_xc(y, up) - ref_xc[pend]))
        erem = 1 - np.sum(y ** 2, axis=-1) / Eraw[pend]
        ok = ~((d_on > p.guard_onset_tol) | (erem > p.guard_max_energy))
        out[pend[ok]] = y[ok]
        stage[pend[ok]] = si
        pend = pend[~ok]
    out[pend, :N] = x[pend]
    report = HrirGateReport(n_hrirs=K, pad_samples=P, n_lengthened=int(((stage > 0) & (stage < len(p.guard_mults))).sum()),
                            n_ungated=int((stage == len(p.guard_mults)).sum()))
    return out.reshape(M, R, N + P), report


# --------------------------------------------------------------------------- hook used by generate_sofa.py
def _spherical(sofa):
    sp = np.asarray(sofa.SourcePosition, dtype=np.float64)
    if str(getattr(sofa, "SourcePosition_Type", "spherical")).lower() == "cartesian":
        x, y, z = sp[:, 0], sp[:, 1], sp[:, 2]
        sp = np.stack([np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.hypot(np.hypot(x, y), z)], axis=1)
    return sp


def apply_hrir_gate_option(sofa, enabled, log=print):
    """Gate sofa.Data_IR in memory (never the file) when enabled.

    Does nothing and prints nothing when disabled. A file whose History already carries
    HISTORY_TAG is skipped with one log line. Otherwise prints one line with the counts and
    appends a marker to sofa.GLOBAL_History so the mastered output carries it.
    Returns True if the impulse responses were changed.
    """
    if not enabled:
        return False
    history = str(getattr(sofa, "GLOBAL_History", "") or "").strip()
    if HISTORY_TAG in history:
        log(f"   [Gate] HRIR reflection gate: skipped, file is already gated ({HISTORY_TAG} in History).")
        return False
    ir = np.asarray(sofa.Data_IR)
    if ir.ndim != 3 or ir.shape[1] != 2:
        log(f"   [Gate] HRIR reflection gate: nothing applied, expected 2 receivers, got shape {ir.shape}.")
        return False
    fs = float(np.asarray(sofa.Data_SamplingRate).ravel()[0])
    try:
        gated, rep = gate_hrirs(ir, fs, _spherical(sofa))
    except Exception as e:
        raise RuntimeError(f"HRIR reflection gate failed: {e}") from e
    sofa.Data_IR = gated
    p = HrirGateParams()
    marker = f"SOFA Buddy {HISTORY_TAG}: {p.base_ms:g}-{p.law_ms[0]:g} ms"
    new_history = f"{history}; {marker}" if history else marker
    if hasattr(sofa, "GLOBAL_History") or not hasattr(sofa, "add_attribute"):
        sofa.GLOBAL_History = new_history
    else:                       # sofar objects reject unknown attributes (e.g. HUTUBS has no History)
        sofa.add_attribute("GLOBAL_History", new_history)
    log(f"   [Gate] HRIR reflection gate applied: {rep.n_hrirs - rep.n_ungated} of {rep.n_hrirs} HRIRs gated, "
        f"{rep.n_lengthened} needed a longer gate, {rep.n_ungated} left ungated; "
        f"impulse responses lengthened by {rep.pad_samples} samples (mastering sets the final length).")
    return True
