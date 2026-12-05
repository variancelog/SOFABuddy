"""
Per-direction low-frequency (LF) extension of measured HRTFs.

SOFA mastering used to extend the low end of a measured file with one fixed
curve for every direction, which erases left/right level differences and gets
interaural timing wrong there. This module replaces that, below a crossover of
roughly 250 to 600 Hz, with the low-frequency complex response (level and
phase) of a simulated head, the "donor", taken from the donor's nearest
direction and time-aligned to each direction and ear of the file:

  1. The donor response of each direction of the file is the one at the nearest
     donor direction (no interpolation), evaluated on the file's frequency grid
     with its arrival delay put back.
  2. The donor is aligned to the file per direction and ear by cross-correlation
     over fx..2fx. The sign of that correlation also gives the polarity of the
     file (HUTUBS measured files are stored inverted); the donor follows it.
  3. Level: one gain per direction and ear (power ratio file/donor over
     fx..2fx); the file gain is their median, and below fx each direction's gain
     fades to the file gain over one octave.
  4. Blend: donor only at and below fx, file only from fx*2^0.5, raised cosine
     in log frequency; log magnitude and unwrapped phase blended separately.

The donor ships as data/lf_donor.npz (built by tools/build_lf_donor.py): its
response up to 3 kHz at the donor's own frequency spacing, with the arrival
delay stored separately. extend() does the arithmetic only on the bins up to
2*fx (nothing above fx*2^0.5 changes) and works through the directions in
chunks.

Also here: resolve_crossover(), which picks the crossover when the user leaves
it on Auto (simulated files and datasets whose authors already extended the low
end are skipped; known datasets use data/lf_datasets.json; anything else gets a
fallback).

numpy only (the backend scripts import this without loading netCDF4 or scipy).
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass

import numpy as np

from core.rig_profiles import attr_failures

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
DONOR_FILE = "lf_donor.npz"
DATASETS_FILE = "lf_datasets.json"

PER_DIRECTION = "Per-direction"
SINGLE_CURVE = "Single curve"
LF_MODES = (PER_DIRECTION, SINGLE_CURVE)

LF_ANCHOR_HZ = 1000.0       # level the DFEQ target is read at in Per-direction mode
MAX_CROSSOVER_HZ = 600.0    # above about 500 Hz the method is untested; donor phase is unreliable at 800
BLEND_OCT = 0.5             # width of the donor -> file blend, octaves
SEARCH_S = 0.6e-3           # alignment search half-width around the onset difference
SEARCH_N = 97               # alignment candidates across it
# Where a direction's arrival may lie, relative to the file's global onset (the
# generate_sofa step that puts it at onset_buffer). Real HRIR sets measured at
# -0.2 to +1.7 ms (ITD up to about 1 ms, plus onset-threshold effects); a late
# reflection (room responses: up to 7.7 ms) can never be chosen. Margin on both sides.
ONSET_WINDOW_S = (-0.5e-3, 2.5e-3)
FLOOR_HZ = 250.0            # defaults used when data/lf_datasets.json cannot be read
FALLBACK_HZ = 300.0
SIMULATED_RULES = ("History~simulated", "Origin~simulated", "ApplicationName~Mesh2HRTF")
CHUNK = 500                 # directions processed at a time


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def spherical_positions(source_position, type_hint=""):
    """(M, 3) azimuth deg, elevation deg, radius from a SOFA SourcePosition
    (spherical already, or cartesian)."""
    pos = np.asarray(source_position, dtype=np.float64)
    if "cart" in str(type_hint).lower():
        x, y, z = pos.T
        r = np.sqrt(x * x + y * y + z * z)
        pos = np.stack([np.degrees(np.arctan2(y, x)) % 360.0,
                        np.degrees(np.arcsin(z / r)), r], axis=1)
    return pos


def _unit(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)


# --------------------------------------------------------------------------- #
# Onset (arrival time) of an impulse response
# --------------------------------------------------------------------------- #
_UP = 8
_HALF = 10 * _UP


@functools.lru_cache(maxsize=None)
def _upsample_matrix(n_in):
    """(n_in, n_in*8) matrix equal to scipy.signal.resample_poly(x, 8, 1) for a
    length n_in input (kaiser-windowed sinc, beta 5, zero padding at the edges),
    so the onset search needs no scipy.signal import."""
    n = np.arange(2 * _HALF + 1) - _HALF
    h = np.sinc(n / _UP) / _UP * np.kaiser(2 * _HALF + 1, 5.0)
    h *= _UP / h.sum()
    m = np.arange(n_in * _UP)[None, :] - _UP * np.arange(n_in)[:, None] + _HALF
    ok = (m >= 0) & (m < len(h))
    return np.where(ok, h[np.clip(m, 0, len(h) - 1)], 0.0)


def onsets(H, N, fs, thr=0.12):
    """Broadband onset in fractional samples, per (M, R): the first 8x upsampled
    sample at or above thr * the local peak. H is the (M, R, N/2+1) spectrum."""
    ir = np.fft.irfft(H, n=N, axis=-1)
    pk = np.abs(ir).argmax(-1)
    pre = int(round(1.5e-3 * fs))
    post = 8
    idx = np.clip(pk[..., None] + np.arange(-pre, post)[None, None, :], 0, N - 1)
    seg = np.take_along_axis(ir, idx, -1)
    a = np.abs(seg @ _upsample_matrix(pre + post))
    k = (a >= thr * a.max(-1, keepdims=True)).argmax(-1)
    return pk - pre + k / _UP


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def _align_scores(HR, HD, on_r, on_d, fs, fr, lo, hi, window=None):
    """Correlation score of the donor against the recipient over lo..hi for
    candidate delays around the onset difference. window = (lo_s, hi_s) limits
    the arrival time the aligned donor may have (the file's onset is moved into
    it first, so the search is centred inside it). Returns (d0 seconds (M,R),
    candidate delays (nt,), scores (M,R,nt), allowed candidates or None)."""
    if window is not None:
        on_r = np.clip(on_r, window[0] * fs, window[1] * fs)
    d0 = (on_r - on_d) / fs
    b = (fr >= lo) & (fr <= hi)
    fb = fr[b]
    X = HR[..., b] * np.conj(HD[..., b]) * np.exp(2j * np.pi * fb[None, None, :] * d0[..., None])
    taus = np.linspace(-SEARCH_S, SEARCH_S, SEARCH_N)
    E = np.exp(2j * np.pi * fb[:, None] * taus[None, :])
    sc = np.einsum("mrb,bt->mrt", X, E).real
    valid = None
    if window is not None:
        arrival = on_d[..., None] / fs + d0[..., None] + taus
        valid = (arrival >= window[0]) & (arrival <= window[1])
    return d0, taus, sc, valid


def _refine_tau(d0, taus, sc, valid=None):
    """Peak of the scores (among the allowed candidates) with a parabolic
    refinement; also flags peaks on the edge of the search range."""
    k = (sc if valid is None else np.where(valid, sc, -np.inf)).argmax(-1)
    edge = (k == 0) | (k == len(taus) - 1)
    kk = np.clip(k, 1, len(taus) - 2)
    y0, y1, y2 = (np.take_along_axis(sc, (kk + o)[..., None], -1)[..., 0] for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    off = np.clip(np.where(np.abs(den) > 1e-30, 0.5 * (y0 - y2) / den, 0.0), -1, 1)
    return d0 + taus[kk] + off * (taus[1] - taus[0]), edge


# --------------------------------------------------------------------------- #
# Donor asset
# --------------------------------------------------------------------------- #
class Donor:
    """The donor on its own directions. on_grid() evaluates its response on a
    file's frequency grid."""

    def __init__(self, z):
        self.freq = np.asarray(z["freq_hz"], dtype=np.float64)
        self.az = np.asarray(z["az_deg"], dtype=np.float64)
        self.el = np.asarray(z["el_deg"], dtype=np.float64)
        self.unit = _unit(self.az, self.el)
        self.delay = np.asarray(z["delay_s"], dtype=np.float64)           # (D, 2) s removed down to the pre-roll
        self.onset = self.delay + float(z["preroll_s"])                   # (D, 2) s
        self.fs = float(z["fs_hz"])
        self.n = int(z["n_samples"])
        self.source = str(z["source"])
        self.distance_m = float(z["distance_m"])
        spec = np.asarray(z["spec"], dtype=np.complex128)                 # (D, 2, F0)
        pad = np.zeros(spec.shape[:2] + (self.n // 2 + 1,), dtype=np.complex128)
        pad[..., :spec.shape[-1]] = spec
        self._h = np.fft.irfft(pad, n=self.n, axis=-1)                    # band-limited periodic impulse
        self._cache = {}

    def on_grid(self, fs, fk):
        """Donor response (D, 2, len(fk)) at the frequencies fk (Hz, up to 3 kHz)
        with the arrival delay restored, and its onsets in seconds (D, 2). The
        impulse is band-limited and periodic, so its transform is evaluated
        directly at fk."""
        key = (float(fs), fk.tobytes())
        if key not in self._cache:
            W = np.exp(-2j * np.pi * fk[:, None] * np.arange(self.n)[None, :] / self.fs)
            Hk = np.einsum("drn,fn->drf", self._h, W)
            Hk *= np.exp(-2j * np.pi * fk[None, None, :] * self.delay[..., None])
            self._cache = {key: Hk}
        return self._cache[key], self.onset

    def nearest(self, positions):
        """Index of the nearest donor direction for each row of positions
        (az deg, el deg, ...)."""
        pos = np.asarray(positions, dtype=np.float64)
        j = np.empty(len(pos), dtype=np.int64)
        for s in range(0, len(pos), 2000):
            j[s:s + 2000] = (_unit(pos[s:s + 2000, 0], pos[s:s + 2000, 1]) @ self.unit.T).argmax(1)
        return j


@functools.lru_cache(maxsize=None)
def load_donor(directory=None):
    """The shipped donor (cached). Raises FileNotFoundError if data/lf_donor.npz is missing."""
    d = directory or DATA_DIR
    with np.load(os.path.join(d, DONOR_FILE), allow_pickle=False) as z:
        return Donor(z)


# --------------------------------------------------------------------------- #
# The extension
# --------------------------------------------------------------------------- #
def _blend_weight(fk, fx):
    """0 at and below fx, 1 from fx*2^BLEND_OCT, raised cosine in log frequency."""
    w = np.zeros_like(fk)
    mid = (fk > fx) & (fk < fx * 2 ** BLEND_OCT)
    w[mid] = 0.5 * (1 - np.cos(np.pi * np.log2(fk[mid] / fx) / BLEND_OCT))
    w[fk >= fx * 2 ** BLEND_OCT] = 1.0
    return w


def _taper(fk, fx):
    """1 at and above fx, 0 at and below fx/2, raised cosine in log frequency in between."""
    t = np.ones_like(fk)
    lo = fk < fx
    t[lo] = np.where(fk[lo] <= fx / 2, 0.0,
                     0.5 * (1 - np.cos(np.pi * np.log2(np.maximum(fk[lo], 1e-9) / (fx / 2)))))
    return t


def _unwrapped_dphi(d, w):
    """Phase difference d made continuous along frequency, unwrapped upward from
    the first bin with a non-zero blend weight."""
    i0 = int(np.argmax(w[0, 0] > 0))
    out = np.zeros_like(d)
    out[..., i0:] = np.unwrap(np.angle(np.exp(1j * d[..., i0:])), axis=-1)
    return out


def _splice(HR, HDg, fk, fx):
    """Log-magnitude / unwrapped-phase blend of the (already gained) donor HDg
    into the file's response HR, both (c, 2, K) on the frequencies fk."""
    w = _blend_weight(fk, fx)[None, None, :]
    lm = (1 - w) * np.log(np.abs(HDg) + 1e-30) + w * np.log(np.abs(HR) + 1e-30)
    pd = np.angle(HDg)
    ph = pd + w * _unwrapped_dphi(np.angle(HR) - pd, w)
    return np.exp(lm) * np.exp(1j * ph)


def extend(H, freqs, positions, fs, fx, donor=None, chunk=CHUNK, onset_ref_s=None):
    """Replace the response of H below fx*2^0.5 with the aligned donor.

    H: (M, 2, F) complex spectra on rfft frequencies freqs (the file after
    resampling and global alignment); positions: (M, >=2) az, el in degrees.
    onset_ref_s: where the file's global onset sits (seconds); when given, the
    donor's arrival is kept within ONSET_WINDOW_S of it. Returns (H_new, diag);
    H is not modified. diag holds the donor index per direction, polarity, per
    direction/ear delay (s) and gain, the file gain per ear in dB and the share
    of alignment peaks that sat on the edge of the search range.
    """
    donor = donor or load_donor()
    M, R, F = H.shape
    if R != 2:
        raise ValueError(f"expected 2 receivers, got {R}")
    fr = np.asarray(freqs, dtype=np.float64)
    N = 2 * (F - 1)
    fx = float(fx)
    if 2 * fx > donor.freq[-1]:
        raise ValueError(f"crossover {fx:g} Hz is too high for the donor ({donor.freq[-1]:g} Hz)")
    K = int(np.searchsorted(fr, 2 * fx, side="right"))      # bins up to 2 fx: the only ones that change or are read
    fk = fr[:K]
    HD, on_d = donor.on_grid(fs, fk)
    j = donor.nearest(positions)
    band = (fk >= fx) & (fk <= 2 * fx)
    window = None if onset_ref_s is None else (onset_ref_s + ONSET_WINDOW_S[0], onset_ref_s + ONSET_WINDOW_S[1])

    # polarity of the file: 240 directions, best score of each sign
    sub = np.unique(np.linspace(0, M - 1, min(M, 240)).astype(int))
    d0, taus, sc, valid = _align_scores(H[sub, :, :K], HD[j[sub]], onsets(H[sub], N, fs),
                                        on_d[j[sub]] * fs, fs, fk, fx, 2 * fx, window)
    pos_sc, neg_sc = (sc, -sc) if valid is None else (np.where(valid, sc, -np.inf), np.where(valid, -sc, -np.inf))
    pol = 1.0 if pos_sc.max(-1).sum() >= neg_sc.max(-1).sum() else -1.0

    def aligned(sl, tau=None):
        HRc = pol * H[sl, :, :K]
        HDc = HD[j[sl]]
        edge = None
        if tau is None:
            d0, taus, sc, valid = _align_scores(HRc, HDc, onsets(H[sl], N, fs), on_d[j[sl]] * fs, fs, fk, fx,
                                                2 * fx, window)
            tau, edge = _refine_tau(d0, taus, sc, valid)
        return HRc, HDc * np.exp(-2j * np.pi * fk[None, None, :] * tau[..., None]), tau, edge

    # pass 1: delays and per-direction gains
    tau = np.empty((M, R))
    gdir = np.empty((M, R))
    n_edge = 0
    for s in range(0, M, chunk):
        sl = slice(s, min(M, s + chunk))
        HRc, HDa, tau[sl], edge = aligned(sl)
        n_edge += int(edge.sum())
        gdir[sl] = np.sqrt((np.abs(HRc[..., band]) ** 2).sum(-1) / ((np.abs(HDa[..., band]) ** 2).sum(-1) + 1e-30))
    # One file gain per ear, so each ear's low end stays level-continuous with that ear's own
    # data (a file with an ear-level imbalance keeps it; the Single curve mode scales per ear too).
    gglob = np.median(gdir, axis=0)                         # (R,)

    # pass 2: tapered gain and blend
    t = _taper(fk, fx)
    lg = np.log(gglob)[None, :, None]
    out = H.copy()
    for s in range(0, M, chunk):
        sl = slice(s, min(M, s + chunk))
        HRc, HDa, _, _ = aligned(sl, tau[sl])
        g = np.exp(lg + (np.log(gdir[sl] + 1e-30)[..., None] - lg) * t[None, None, :])
        Hk = pol * _splice(HRc, HDa * g, fk, fx)
        Hk[..., 0] = Hk[..., 0].real
        if K == F:
            Hk[..., -1] = Hk[..., -1].real
        out[sl, :, :K] = Hk
    diag = dict(donor_index=j, pol=pol, tau_s=tau, gain=gdir, gain_file_db=20 * np.log10(gglob),
                edge_frac=n_edge / (M * R))
    return out, diag


# --------------------------------------------------------------------------- #
# Crossover choice
# --------------------------------------------------------------------------- #
ATTR_NAMES = ("Title", "Origin", "DatabaseName", "History", "ApplicationName", "SOFAConventions", "RoomType")


def file_attrs(sofa):
    """Global attributes of a sofar Sofa object used to recognise the dataset."""
    return {n: getattr(sofa, "GLOBAL_" + n, "") for n in ATTR_NAMES}


@functools.lru_cache(maxsize=None)
def load_datasets(directory=None):
    d = directory or DATA_DIR
    with open(os.path.join(d, DATASETS_FILE), "r", encoding="utf-8") as f:
        return json.load(f)


def _check_table(tbl):
    """Raise (KeyError/TypeError/ValueError) unless the table has everything resolve_crossover reads."""
    float(tbl["floor_hz"])
    float(tbl["fallback_hz"])
    for req in tbl["simulated"]:
        attr_failures([req], {})
    for e in tbl["datasets"]:
        e["id"]
        attr_failures(e["match"], {})
        if e["crossover_hz"] == "skip":
            e["reason"]
        else:
            float(e["crossover_hz"])


@dataclass(frozen=True)
class CrossoverChoice:
    apply: bool                 # False: master the file without the extension
    hz: float | None            # crossover to use (None when skipped)
    rule: str                   # manual / not_free_field / simulated / dataset / fallback
    why: str                    # one clause for the log

    def describe(self):
        if self.apply:
            return f"crossover {self.hz:g} Hz ({self.why})"
        return f"skipped, mastering without it ({self.why})"


def not_free_field(attrs):
    """Why a file is not a free-field HRIR set, or None. Room responses (e.g. SADIE II BRIRs:
    SOFAConventions SingleRoomSRIR, RoomType reverberant) have reflections the donor
    cannot be aligned to. read_sofa_robust rewrites RoomType to its canonical
    spelling ('free field'), so it is compared after normalising separators."""
    conv = str(attrs.get("SOFAConventions", "") or "").strip()
    if any(w in conv.casefold() for w in ("room", "brir", "srir", "drir")):
        return f"SOFAConventions is {conv}"
    room = " ".join(str(attrs.get("RoomType", "") or "").replace("-", " ").replace("_", " ").casefold().split())
    if room and room != "free field":
        return f"RoomType is {room}"
    return None


def resolve_crossover(attrs, auto, manual_hz, directory=None):
    """Crossover to use for one file.

    Auto off: manual_hz, limited to the allowed range. Auto on, in this order:
    a file that is not a free-field HRIR set is skipped; a simulated file
    (metadata) is skipped; a dataset listed in
    data/lf_datasets.json gives its value (or a skip); anything else gets the
    fallback. Every Auto value is at least the table's floor. The result says
    which rule fired.
    """
    try:
        tbl = load_datasets(directory)
        _check_table(tbl)
        floor = float(tbl["floor_hz"])
        tbl_err = None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:     # missing or unreadable table
        tbl, floor, tbl_err = None, FLOOR_HZ, f"{DATASETS_FILE} unreadable ({type(e).__name__})"

    def limited(hz, rule, why):
        v = float(np.clip(hz, floor, MAX_CROSSOVER_HZ))
        return CrossoverChoice(True, v, rule, why + ("" if v == float(hz) else f", limited from {float(hz):g} Hz"))

    if not auto:
        return limited(manual_hz, "manual", "manual")
    why = not_free_field(attrs)
    if why:
        return CrossoverChoice(False, None, "not_free_field", f"Auto: not a free-field HRIR set, {why}")
    for req in (SIMULATED_RULES if tbl is None else tbl["simulated"]):
        if not attr_failures([req], attrs):
            name, _, word = req.partition("~")
            return CrossoverChoice(False, None, "simulated",
                                   f"Auto: simulated file, {name} mentions '{word}'")
    if tbl is None:
        return limited(FALLBACK_HZ, "fallback", f"Auto: {tbl_err}, fallback")
    hits = [e for e in tbl["datasets"] if not attr_failures(e["match"], attrs)]
    values = {str(e["crossover_hz"]) for e in hits}
    if len(values) == 1:
        e = hits[0]
        if e["crossover_hz"] == "skip":
            return CrossoverChoice(False, None, "dataset", f"Auto: dataset {e['id']}, {e['reason']}")
        return limited(e["crossover_hz"], "dataset", f"Auto: dataset {e['id']}")
    why = ("Auto: ambiguous dataset (" + ", ".join(e["id"] for e in hits) + "), fallback" if hits
           else "Auto: dataset not recognised, fallback")
    return limited(tbl["fallback_hz"], "fallback", why)
