"""
Convert the measurement-rig profile files into the compact data shipped in
data/rig_profiles/ (read by core/rig_profiles.py).

    python tools/build_rig_profiles.py SOURCE_DIR [--out data/rig_profiles]

SOURCE_DIR must hold ARI-C_rig_profile.npz, ARI-B-early_rig_profile.npz,
ARI-B-late_rig_profile.npz, HUTUBS_rig_profile.npz, FABIAN-meas_rig_profile.npz
and HUTUBS_14k7_model_v4.npz. The source profiles store one correction per
direction, but it is constant within an elevation ring per ear; this script
checks that (and prints the largest spread, in dB) and stores one curve per
ring plus the direction list.

Maintainer tool, not part of the shipped app.
"""

import argparse
import os
import re
import sys

import numpy as np

# profile id -> (source file, extra metadata requirements). Requirements are
# "Attribute=exact" or "Attribute~substring" (case-insensitive) on the SOFA
# global attributes; see core/rig_profiles.find_profile.
PROFILES = {
    "ARI-C":       ("ARI-C_rig_profile.npz",       ["Title=HRTF C"]),
    "ARI-B-early": ("ARI-B-early_rig_profile.npz", ["Title=HRTF B"]),
    "ARI-B-late":  ("ARI-B-late_rig_profile.npz",  ["Title=HRTF B"]),
    "HUTUBS-meas": ("HUTUBS_rig_profile.npz",      ["DatabaseName=HUTUBS"]),
    "FABIAN-meas": ("FABIAN-meas_rig_profile.npz", ["DatabaseName~FABIAN",
                                                    "Origin~acoustically measured"]),
}
H147_SRC = "HUTUBS_14k7_model_v4.npz"
H147_DST = "HUTUBS_14k7.npz"
# Tolerance for "constant within a ring" (dB). The sources agree to ~4e-6.
MAX_RING_SPREAD_DB = 1e-4

_CODE_RE = re.compile(r"NH\d{4}|pp\d{3}|HATO\d{3}")


def build_one(pid, src_path, reqs):
    z = np.load(src_path, allow_pickle=False)
    G = np.asarray(z["gain_db_to_subtract"], dtype=np.float64)          # (M, 2, F)
    sp = np.asarray(z["source_position"], dtype=np.float64)
    az10 = np.round(np.mod(sp[:, 0], 360.0) * 10).astype(np.int64) % 3600
    el10 = np.round(sp[:, 1] * 10).astype(np.int64)
    rings = np.unique(el10)
    ring_idx = np.searchsorted(rings, el10)
    gain = np.zeros((len(rings), 2, G.shape[-1]))
    spread = 0.0
    for k in range(len(rings)):
        g = G[ring_idx == k]
        gain[k] = g.mean(axis=0)
        spread = max(spread, float(np.abs(g - gain[k]).max()))
    codes = sorted({_CODE_RE.search(str(s)).group(0) for s in z["subjects"]})
    if "title_match" in z.files and str(z["title_match"]) not in ("None", ""):
        assert f"Title={z['title_match']}" in reqs, (pid, str(z["title_match"]))
    # direction keys must be unique, or matching by direction would be ambiguous
    assert len(np.unique(az10 * 8192 + el10 + 4096)) == len(az10), f"{pid}: duplicate directions"
    return dict(
        profile_id=np.array(pid), fs_hz=np.array(float(z["fs_hz"])),
        freq_hz=np.asarray(z["freq_hz"], dtype=np.float64),
        dir_az10=az10.astype(np.int16), dir_el10=el10.astype(np.int16),
        dir_ring=ring_idx.astype(np.int16), ring_el10=rings.astype(np.int16),
        gain_db=gain.astype(np.float32),
        subjects=np.array(codes), require_attrs=np.array(reqs),
    ), spread, G.shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_dir")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "data", "rig_profiles"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total = 0
    worst = 0.0
    for pid, (fname, reqs) in PROFILES.items():
        d, spread, m = build_one(pid, os.path.join(a.source_dir, fname), reqs)
        worst = max(worst, spread)
        if spread > MAX_RING_SPREAD_DB:
            sys.exit(f"{pid}: gain is not constant within a ring (spread {spread:.3g} dB); "
                     "store per direction instead")
        dst = os.path.join(a.out, pid + ".npz")
        np.savez_compressed(dst, **d)
        total += os.path.getsize(dst)
        print(f"{pid:12s} {m:6d} directions, {len(d['ring_el10']):3d} rings, "
              f"{len(d['subjects']):3d} subjects, ring spread {spread:.2e} dB, "
              f"{os.path.getsize(dst) / 1024:.1f} KB")
    z = np.load(os.path.join(a.source_dir, H147_SRC), allow_pickle=False)
    dst = os.path.join(a.out, H147_DST)
    np.savez_compressed(dst, **{k: z[k] for k in ("T", "rho", "F", "els", "betas", "subs")})
    total += os.path.getsize(dst)
    print(f"{H147_DST}: {os.path.getsize(dst) / 1024:.1f} KB")
    print(f"max ring spread over all profiles: {worst:.2e} dB; total {total / 1024:.1f} KB")


if __name__ == "__main__":
    main()
