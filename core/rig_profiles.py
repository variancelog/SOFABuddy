"""
Measurement-rig correction profiles for SOFA mastering.

Some measured HRTF datasets carry ripple from reflections inside the
measurement rig (arriving more than about 1.6 ms after the direct sound). The
ripple is common to every subject of a dataset and depends on the loudspeaker,
so it can be estimated once per dataset and removed from each file. A "rig
profile" is that estimate: a gain in dB to subtract, per loudspeaker (one
elevation ring) and ear, over roughly 0.5-5 kHz. Applying it filters every
impulse response with a magnitude-only, minimum-phase FIR, so onsets and ITDs
do not move.

A second, independent repair removes a narrow defect near 14.7 kHz that is
present in every HUTUBS-measured file (strength per subject, from a model).

Profiles are shipped as data/rig_profiles/<id>.npz (built by
tools/build_rig_profiles.py) and applied only when a file matches exactly one
of them (see find_profile): same sampling rate, every direction of the file
present in the profile, subject code listed in the profile, and the dataset's
metadata fingerprint (e.g. the ARI Title). Anything else is left untouched.

numpy only (the backend scripts import this without loading netCDF4).
"""

from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass

import numpy as np

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "rig_profiles")
H147_FILE = "HUTUBS_14k7.npz"

OUT_LEN = 512           # corrected impulse responses are this long (filter adds a tail)
NFFT_DESIGN = 8192      # grid the gain is interpolated onto before the cepstral fold
END_FADE = 32           # samples of cosine fade at the end of the output
MIN_COVERAGE = 0.95     # a file must contain at least this share of the profile's directions
APPLIED_TAG = "rig-artefact correction"   # History marker of files already corrected
MARKER_PREFIX = "SOFA Buddy " + APPLIED_TAG


def marker_text(profile_id, repair_applied):
    """The note appended to a corrected file's History, e.g.
    'SOFA Buddy rig-artefact correction: profile ARI-C; 14.7 kHz repair'."""
    parts = ([f"profile {profile_id}"] if profile_id else []) + \
            (["14.7 kHz repair"] if repair_applied else [])
    return f"{MARKER_PREFIX}: {'; '.join(parts)}"

_CODE_RE = re.compile(r"NH\d{4}|pp\d{3}|HATO\d{3}")

# Global attributes read from the SOFA file for matching.
ATTR_NAMES = ("Title", "Origin", "DatabaseName", "ListenerShortName", "History")


@dataclass(frozen=True)
class RigProfile:
    profile_id: str
    fs_hz: float
    freq_hz: np.ndarray          # (F,)
    dir_az10: np.ndarray         # (M,) azimuth in tenths of a degree, mod 3600
    dir_el10: np.ndarray         # (M,) elevation in tenths of a degree
    dir_ring: np.ndarray         # (M,) index into ring_el10 / gain_db
    ring_el10: np.ndarray        # (K,)
    gain_db: np.ndarray          # (K, 2, F) dB to subtract
    subjects: frozenset
    require_attrs: tuple         # ("Title=HRTF C", "Origin~acoustically measured", ...)

    def direction_lookup(self):
        """(sorted direction codes, ring index per sorted code)."""
        codes = _codes(self.dir_az10, self.dir_el10)
        order = np.argsort(codes, kind="stable")
        return codes[order], self.dir_ring[order]


@dataclass(frozen=True)
class Repair147:
    subs: tuple
    betas: np.ndarray            # (S, 2)
    T: np.ndarray                # (2, Fh)
    rho: np.ndarray              # (E, 2)
    els: np.ndarray              # (E,)
    F: np.ndarray                # (Fh,)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def profile_ids(directory=None):
    """Ids of the shipped profiles (sorted)."""
    d = directory or PROFILE_DIR
    if not os.path.isdir(d):
        return []
    return sorted(f[:-4] for f in os.listdir(d)
                  if f.endswith(".npz") and f != H147_FILE)


@functools.lru_cache(maxsize=None)
def load_profile(profile_id, directory=None):
    d = directory or PROFILE_DIR
    with np.load(os.path.join(d, profile_id + ".npz"), allow_pickle=False) as z:
        return RigProfile(
            profile_id=str(z["profile_id"]),
            fs_hz=float(z["fs_hz"]),
            freq_hz=np.asarray(z["freq_hz"], dtype=np.float64),
            dir_az10=np.asarray(z["dir_az10"]).astype(np.int64),
            dir_el10=np.asarray(z["dir_el10"]).astype(np.int64),
            dir_ring=np.asarray(z["dir_ring"]).astype(np.int64),
            ring_el10=np.asarray(z["ring_el10"]).astype(np.int64),
            gain_db=np.asarray(z["gain_db"], dtype=np.float64),
            subjects=frozenset(str(s) for s in z["subjects"]),
            require_attrs=tuple(str(s) for s in z["require_attrs"]),
        )


@functools.lru_cache(maxsize=None)
def load_repair147(directory=None):
    d = directory or PROFILE_DIR
    with np.load(os.path.join(d, H147_FILE), allow_pickle=False) as z:
        return Repair147(
            subs=tuple(str(s) for s in z["subs"]),
            betas=np.asarray(z["betas"], dtype=np.float64),
            T=np.asarray(z["T"], dtype=np.float64),
            rho=np.asarray(z["rho"], dtype=np.float64),
            els=np.asarray(z["els"], dtype=np.float64),
            F=np.asarray(z["F"], dtype=np.float64),
        )


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def _codes(az10, el10):
    return np.asarray(az10, dtype=np.int64) * 8192 + (np.asarray(el10, dtype=np.int64) + 4096)


def direction_keys(source_position):
    """(az10, el10) integer tenths of a degree for each row of an (M, >=2)
    spherical SourcePosition; az is taken mod 360."""
    sp = np.asarray(source_position, dtype=np.float64)
    az10 = np.round(np.mod(sp[:, 0], 360.0) * 10.0).astype(np.int64) % 3600
    el10 = np.round(sp[:, 1] * 10.0).astype(np.int64)
    return az10, el10


def subject_code(attrs, filename=None):
    """Subject code (NH####, pp###, HATO###) of a file.

    Taken from the file's own metadata when it carries one (ListenerShortName
    'nh214' / 'pp1', or the FABIAN Title '... (HATO) = 10 degree') and from the
    file name otherwise, so renaming a file does not change the answer. If both
    exist and disagree the file is not trusted: returns (None, reason).
    """
    meta = None
    short = str(attrs.get("ListenerShortName", "") or "").strip()
    m = re.fullmatch(r"(?i)(nh|pp)(\d+)", short)
    if m:
        meta = f"NH{int(m.group(2)):04d}" if m.group(1).lower() == "nh" else f"pp{int(m.group(2)):03d}"
    else:
        m = re.search(r"\(HATO\)\s*=\s*(\d+)\s*degree", str(attrs.get("Title", "") or ""))
        if m:
            meta = f"HATO{int(m.group(1)):03d}"
    from_name = None
    if filename:
        m = _CODE_RE.search(os.path.basename(str(filename)))
        from_name = m.group(0) if m else None
    if meta and from_name and meta != from_name:
        return None, f"file name says {from_name} but metadata says {meta}"
    code = meta or from_name
    return (code, "") if code else (None, "no subject code in metadata or file name")


def attr_failures(require_attrs, attrs):
    """Requirements ("Name=exact" or "Name~substring", case-insensitive) that the
    global attributes *attrs* do not meet, as readable reasons (empty = all met)."""
    out = []
    for req in require_attrs:
        name, op, want = re.match(r"(\w+)([=~])(.*)", req).groups()
        have = str(attrs.get(name, "") or "").strip().casefold()
        want = want.casefold()
        if not (have == want if op == "=" else want in have):
            out.append(f"{name} is not {'' if op == '=' else 'like '}'{want}'")
    return out


def _attr_failures(profile, attrs):
    return attr_failures(profile.require_attrs, attrs)


def match_failures(profile, fs, source_position, n_receivers, attrs, code):
    """Reasons why *profile* does not fit this file (empty list = it fits)."""
    fails = []
    if abs(float(fs) - profile.fs_hz) > 1.0:
        fails.append(f"sampling rate {float(fs):g} Hz, profile is {profile.fs_hz:g} Hz")
    if n_receivers != 2:
        fails.append(f"{n_receivers} receivers, profile has 2 ears")
    if code is None:
        fails.append("no usable subject code")
    elif code not in profile.subjects:
        fails.append(f"subject {code} is not listed")
    fails += _attr_failures(profile, attrs)
    ptype = str(attrs.get("SourcePosition_Type", "spherical") or "spherical").strip().lower()
    sp = np.asarray(source_position, dtype=np.float64)
    if ptype != "spherical" or sp.ndim != 2 or sp.shape[1] < 2:
        fails.append("SourcePosition is not spherical")
    else:
        codes = _codes(*direction_keys(sp))
        sorted_codes, _ = profile.direction_lookup()
        pos = np.clip(np.searchsorted(sorted_codes, codes), 0, len(sorted_codes) - 1)
        missing = int(np.count_nonzero(sorted_codes[pos] != codes))
        if missing:
            fails.append(f"{missing} of {len(codes)} directions are not in the profile")
        elif len(np.unique(codes)) < MIN_COVERAGE * len(sorted_codes):
            fails.append(f"only {len(np.unique(codes))} of the profile's {len(sorted_codes)} directions present")
    return fails


def find_profile(fs, source_position, n_receivers, attrs=None, filename=None, directory=None):
    """The one profile that fits this file, or None.

    Returns (profile_or_None, message). A profile fits only if ALL of these hold:
    same sampling rate; two receivers; the subject code is in its subject list;
    its metadata fingerprint (RigProfile.require_attrs) is present; the
    SourcePosition is spherical and every direction of the file (az mod 360,
    el, both rounded to 0.1 degree) is in the profile, covering at least 95% of
    the profile's directions. Directions are matched by value, never by row.
    Zero or several fitting profiles -> None and a message saying why.
    """
    attrs = attrs or {}
    code, code_msg = subject_code(attrs, filename)
    fits, near = [], []
    for pid in profile_ids(directory):
        prof = load_profile(pid, directory)
        fails = match_failures(prof, fs, source_position, n_receivers, attrs, code)
        (fits if not fails else near).append((prof, fails))
    if len(fits) == 1:
        return fits[0][0], f"profile {fits[0][0].profile_id}"
    if len(fits) > 1:
        return None, "ambiguous, fits " + ", ".join(p.profile_id for p, _ in fits)
    if not near:
        return None, "no rig profiles installed"
    prof, fails = min(near, key=lambda t: len(t[1]))
    extra = f" ({code_msg})" if code is None else ""
    return None, f"no profile matches; closest is {prof.profile_id}: {'; '.join(fails)}{extra}"


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def _minphase(logmag_lin, length):
    """log-magnitude (natural log, rfft grid of nfft/2+1 points) -> minimum-phase
    FIR of *length* taps, last length//8 taps tapered."""
    nfft = 2 * (len(logmag_lin) - 1)
    c = np.fft.irfft(logmag_lin, nfft)
    fold = np.zeros_like(c)
    fold[0] = c[0]
    fold[1:nfft // 2] = 2 * c[1:nfft // 2]
    fold[nfft // 2] = c[nfft // 2]
    h = np.fft.irfft(np.exp(np.fft.rfft(fold)), nfft)[:length]
    tail = length // 8
    h[-tail:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, tail)))
    return h


def correct_ir(ir, fs, source_position, profile, repair147=None, subject=None,
               wobble=True, out_len=OUT_LEN, nfft=NFFT_DESIGN):
    """Filter impulse responses ir (M, 2, N) and return float64 (M, 2, out_len).

    wobble: apply the profile's per-ring gain. repair147: a Repair147 to add the
    HUTUBS 14.7 kHz repair (needs *subject*). Either part can be used alone;
    *profile* is always needed to map directions to rings. Raises ValueError if
    a direction is not in the profile or the sampling rate differs.
    """
    ir = np.asarray(ir, dtype=np.float64)
    M, R, N = ir.shape
    if abs(float(fs) - profile.fs_hz) > 1.0:
        raise ValueError(f"profile is for {profile.fs_hz:g} Hz, file is {float(fs):g} Hz")
    if R != 2:
        raise ValueError(f"expected 2 receivers, got {R}")
    codes = _codes(*direction_keys(source_position))
    sorted_codes, sorted_ring = profile.direction_lookup()
    pos = np.clip(np.searchsorted(sorted_codes, codes), 0, len(sorted_codes) - 1)
    if np.any(sorted_codes[pos] != codes):
        raise ValueError("a direction of the file is not in the profile")
    ring_of = sorted_ring[pos]

    beta = None
    if repair147 is not None:
        if subject not in repair147.subs:
            raise ValueError(f"subject {subject!r} is not in the 14.7 kHz model")
        beta = repair147.betas[repair147.subs.index(subject)]

    ff = np.fft.rfftfreq(nfft, 1.0 / fs)
    nf = 1 << int(np.ceil(np.log2(N + out_len - 1)))
    fade = 0.5 * (1 + np.cos(np.linspace(0, np.pi, END_FADE)))
    out = np.zeros((M, R, out_len))
    for r in np.unique(ring_of):
        idx = np.nonzero(ring_of == r)[0]
        el = profile.ring_el10[r] / 10.0
        h = np.zeros((R, out_len))
        for e in range(R):
            g = np.zeros_like(ff)
            if wobble:
                g = g + np.interp(ff, profile.freq_hz, profile.gain_db[r, e], left=0.0, right=0.0)
            if beta is not None:
                k = int(np.argmin(np.abs(repair147.els - el)))
                g = g + np.interp(ff, repair147.F, beta[e] * repair147.rho[k, e] * repair147.T[e],
                                  left=0.0, right=0.0)
            h[e] = _minphase(-g * (np.log(10) / 20), out_len)
        Hf = np.fft.rfft(h, nf, axis=-1)                              # (R, nf/2+1)
        y = np.fft.irfft(np.fft.rfft(ir[idx], nf, axis=-1) * Hf[None], nf, axis=-1)
        out[idx] = y[..., :out_len]
    out[..., -END_FADE:] *= fade
    return out


# --------------------------------------------------------------------------- #
# Hook used by generate_sofa.py
# --------------------------------------------------------------------------- #
def sofa_attrs(sofa):
    """Matching-relevant global attributes of a sofar Sofa object, as a dict."""
    attrs = {n: getattr(sofa, "GLOBAL_" + n, "") for n in ATTR_NAMES}
    attrs["SourcePosition_Type"] = getattr(sofa, "SourcePosition_Type", "spherical")
    return attrs


def apply_rig_options(sofa, filename, rig_correction, hutubs_14k7_repair, log=print, directory=None):
    """Apply the enabled rig options to sofa.Data_IR in memory (never to the file).

    Does nothing (and prints nothing) when both options are off. A file whose
    History already carries APPLIED_TAG (SOFA Buddy's own marker, or the research
    tool's) gets nothing applied. Otherwise prints at most one line saying what
    was applied or why nothing was; the 14.7 kHz repair simply not applying to a
    non-HUTUBS file is silent. When the impulse responses change, a marker
    (marker_text) is appended to sofa.GLOBAL_History so the mastered output
    carries it. Returns True if the impulse responses were changed.
    """
    if not (rig_correction or hutubs_14k7_repair):
        return False
    want = " + ".join(n for n, on in (("rig correction", rig_correction),
                                       ("14.7 kHz repair", hutubs_14k7_repair)) if on)
    try:
        attrs = sofa_attrs(sofa)
        if APPLIED_TAG in str(attrs.get("History", "")):
            log(f"   [Rig] {want}: skipped, file is already corrected ({APPLIED_TAG} in History).")
            return False
        ir = np.asarray(sofa.Data_IR)
        fs = float(np.asarray(sofa.Data_SamplingRate).ravel()[0])
        sp = np.asarray(sofa.SourcePosition, dtype=np.float64)
        prof, msg = find_profile(fs, sp, ir.shape[1], attrs, filename, directory)
        if prof is None:
            log(f"   [Rig] {want}: nothing applied, {msg}.")
            return False
        repair = None
        subject = None
        note = ""
        if hutubs_14k7_repair and prof.profile_id.startswith("HUTUBS"):
            subject, _ = subject_code(attrs, filename)
            repair = load_repair147(directory)
            if subject not in repair.subs:
                note = f"; 14.7 kHz repair skipped, subject {subject} is not in the model"
                repair = None
        if not rig_correction and repair is None:
            if note:
                log(f"   [Rig] 14.7 kHz repair: nothing applied{note[1:]}.")
            return False
        sofa.Data_IR = correct_ir(ir, fs, sp, prof, repair, subject, wobble=bool(rig_correction))
        parts = ([f"rig correction ({prof.profile_id})"] if rig_correction else []) + \
                (["14.7 kHz repair"] if repair is not None else [])
        old = str(attrs.get("History", "") or "").strip()
        marker = marker_text(prof.profile_id if rig_correction else None, repair is not None)
        new_history = f"{old}; {marker}" if old else marker
        if hasattr(sofa, "GLOBAL_History") or not hasattr(sofa, "add_attribute"):
            sofa.GLOBAL_History = new_history
        else:                       # sofar objects reject unknown attributes (e.g. HUTUBS has no History)
            sofa.add_attribute("GLOBAL_History", new_history)
        log(f"   [Rig] applied {' + '.join(parts)}; impulse responses now {sofa.Data_IR.shape[-1]} samples{note}.")
        return True
    except Exception as e:  # a broken profile must not silently half-apply
        raise RuntimeError(f"rig correction failed: {e}") from e
