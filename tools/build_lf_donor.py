"""
Build data/lf_donor.npz, the low-frequency donor of the per-direction LF
extension (read by core/lf_donor.py), from the donor's simulated SOFA file.

    python tools/build_lf_donor.py SOURCE.sofa [--out data/lf_donor.npz]

SOURCE.sofa is the user's personal simulation (SimpleFreeFieldHRIR, 440
directions on the HUTUBS grid, 48 kHz, 512 samples). The asset keeps, per
direction and ear, the complex response from 0 to 3 kHz at the file's own
frequency spacing (93.75 Hz), with the arrival delay removed down to a fixed 3 ms
pre-roll (removing all of it would wrap the ringing before the onset round to the
end of the 512-sample window) and the removed amount stored separately in
seconds. Only the response below 3 kHz is published, not the full HRTF. The
output is deterministic.

Maintainer tool, not part of the shipped app.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from core.lf_donor import onsets, spherical_positions  # noqa: E402
from core.sofa_io import read_sofa_robust  # noqa: E402

FMAX_HZ = 3000.0
PREROLL_S = 3.0e-3
EXPECTED = dict(directions=440, receivers=2, samples=512, fs=48000.0)
SOURCE_TEXT = "personal simulation, with shoulders, 100 Hz step, HUTUBS grid"


def nfft_for(fs, nmin=4096):
    """Transform length the onsets are measured at (about 11 Hz per bin or finer)."""
    n = nmin
    while fs / n > 11.0:
        n *= 2
    return n


def build(path):
    sofa = read_sofa_robust(path)
    ir = np.asarray(sofa.Data_IR, dtype=np.float64)
    fs = float(np.ravel(sofa.Data_SamplingRate)[0])
    pos = spherical_positions(sofa.SourcePosition, getattr(sofa, "SourcePosition_Type", ""))
    got = dict(directions=ir.shape[0], receivers=ir.shape[1], samples=ir.shape[2], fs=fs)
    if got != EXPECTED:
        sys.exit(f"unexpected donor file: {got}, expected {EXPECTED}")

    H = np.fft.rfft(ir, axis=-1)
    freqs = np.fft.rfftfreq(ir.shape[-1], 1.0 / fs)
    N = nfft_for(fs)
    onset_s = onsets(np.fft.rfft(ir, n=N, axis=-1), N, fs) / fs         # (440, 2)

    # ear order: the left ear (receiver 0) must be the louder one for a source at +90 degrees
    j = int(np.argmax(_unit_dot(pos, 90.0, 0.0)))
    lo = (freqs >= 890) & (freqs <= 1120)
    left_db, right_db = (10 * np.log10((np.abs(H[j, e][lo]) ** 2).mean()) for e in (0, 1))
    if left_db <= right_db:
        sys.exit("receiver 0 is not the louder ear for a source at +90 degrees: ear order is not left, right")

    keep = freqs <= FMAX_HZ + 1e-6
    delay = onset_s - PREROLL_S                                          # shift that puts the onset at the pre-roll
    spec = H[..., keep] * np.exp(2j * np.pi * freqs[keep][None, None, :] * delay[..., None])
    return dict(
        freq_hz=freqs[keep].astype(np.float64),
        az_deg=pos[:, 0].astype(np.float64), el_deg=pos[:, 1].astype(np.float64),
        spec=spec.astype(np.complex64), delay_s=delay.astype(np.float32),
        preroll_s=np.array(PREROLL_S), fs_hz=np.array(fs), n_samples=np.array(ir.shape[-1]),
        source=np.array(SOURCE_TEXT), distance_m=np.array(float(np.median(pos[:, 2]))),
    )


def _unit_dot(pos, az, el):
    a, e = np.radians(pos[:, 0]), np.radians(pos[:, 1])
    a0, e0 = np.radians(az), np.radians(el)
    return np.cos(e) * np.cos(e0) * np.cos(a - a0) + np.sin(e) * np.sin(e0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_sofa")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "data", "lf_donor.npz"))
    a = ap.parse_args()
    d = build(a.source_sofa)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **d)          # uncompressed: byte-identical on every run
    print(f"{a.out}: {os.path.getsize(a.out) / 1024:.1f} KB, {len(d['az_deg'])} directions, "
          f"{len(d['freq_hz'])} bins to {d['freq_hz'][-1]:g} Hz, "
          f"delay {float(d['delay_s'].min()) * 1e3:.2f} to {float(d['delay_s'].max()) * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
