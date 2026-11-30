import argparse
import json
import os
import sys
import warnings
# Silence requests' RequestsDependencyWarning (chardet 6.x > its supported ceiling).
# Must precede `import sofar`, which eagerly imports requests and would otherwise
# emit the warning before any later filter is registered.
warnings.filterwarnings("ignore", message=r".*doesn't match a supported version.*")
import numpy as np  # noqa: E402
import sofar as sf  # noqa: E402

# Bootstrap project root onto sys.path so core.* imports work when this script
# is launched as a subprocess (no cwd / PYTHONPATH guarantees from the caller).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from core.geometry_weights import (  # noqa: E402
    spherical_to_cartesian,
    get_dominant_radius,
    calculate_geometric_weights,
)
from core.sofa_io import read_sofa_robust  # noqa: E402
from core.grid_info import grid_coverage  # noqa: E402
from core.grid_plot import FIGSIZE, plot_weighted_grid  # noqa: E402
from core.smoothing import (  # noqa: E402
    BAND_LIMIT_HZ, SmoothingParams, fixed_smooth, generate_fractional_octave_frequencies,
    parse_profile, variable_smooth,
)
from core.hybrid_smoothing import HybridParams, hybrid_smooth  # noqa: E402
from core.plotting import format_hybrid_s, graph_subtitle  # noqa: E402
from core.reflection_gate import ReflectionGateParams, reflection_gate_db  # noqa: E402


# ================= HELPER FUNCTIONS =================


def _get_pyplot():
    """Import pyplot on first use (it is slow to import and many jobs draw no graph).

    The non-interactive Agg backend is forced before pyplot is imported. With
    PySide6 installed, matplotlib would otherwise auto-select QtAgg and spin up
    Qt machinery in every manifest-mode child process.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# Upper bound on the complex FFT block materialised while accumulating the
# diffuse-field power (bytes); keeps big grids (10k+ measurements) in bounded memory.
_FFT_BLOCK_BYTES = 64 * 1024 * 1024


def diffuse_field_db_direct(hrirs, weights, n_fft):
    """Weighted power-average of all measurements, in dB. Shape (receivers, n_fft//2+1).

    Reference implementation: sums |rfft(hrirs, n_fft)|^2 * weight over axis 0,
    processed in bounded blocks and skipping zero-weight rows. Rows are
    accumulated in order, which reproduces the single-pass reduction bit for bit.
    """
    n_rec = hrirs.shape[1]
    n_bins = n_fft // 2 + 1
    acc = np.zeros((n_rec, n_bins))
    active = np.flatnonzero(weights != 0)
    block = max(1, _FFT_BLOCK_BYTES // (n_rec * n_bins * 16))
    for start in range(0, active.size, block):
        rows = active[start:start + block]
        power = np.abs(np.fft.rfft(hrirs[rows], n=n_fft, axis=2)) ** 2
        power *= weights[rows][:, np.newaxis, np.newaxis]
        # Fold the running total into the first row, then reduce over axis 0:
        # numpy adds rows sequentially there, so this is acc + p0 + p1 + ... in
        # the same order as the single-pass sum.
        power[0] += acc
        acc = power.sum(axis=0)
    return 20 * np.log10(np.sqrt(acc) + 1e-12)


def _next_fast_len(n):
    from scipy.fft import next_fast_len
    return next_fast_len(n, real=True)


def fast_path_length(n_samples, n_fft):
    """FFT length L for the autocorrelation method, or None if it is not a clear win.

    Needs the full autocorrelation (2N-1 lags) to fit in n_fft without aliasing,
    and a transform at most half of n_fft so the saving is real.
    """
    n = min(n_samples, n_fft)
    if n < 2 or 2 * n - 1 > n_fft:
        return None
    length = _next_fast_len(2 * n - 1)
    return length if length <= n_fft // 2 else None


def diffuse_field_db_fast(hrirs, weights, n_fft, length=None):
    """Same quantity as diffuse_field_db_direct, via the autocorrelation identity.

    sum_m w_m |FFT_n(x_m)|^2 = FFT_n(sum_m w_m autocorr(x_m)). The weighted power
    is accumulated on a short grid of L >= 2N-1 points (L/2+1 bins instead of
    n_fft/2+1), turned into the average autocorrelation with one irfft, then
    zero-padded to n_fft and transformed once. Mathematically identical, but not
    bit-identical (relative error about 1e-13 of the peak power).
    """
    n_rec, n = hrirs.shape[1], min(hrirs.shape[2], n_fft)
    if length is None:
        length = fast_path_length(hrirs.shape[2], n_fft)
        if length is None:
            raise ValueError("fast diffuse-field path not valid for this size")
    half = length // 2 + 1
    acc = np.zeros((n_rec, half))
    active = np.flatnonzero(weights != 0)
    block = max(1, _FFT_BLOCK_BYTES // (n_rec * half * 16))
    for start in range(0, active.size, block):
        rows = active[start:start + block]
        power = np.abs(np.fft.rfft(hrirs[rows][:, :, :n], n=length, axis=2)) ** 2
        power *= weights[rows][:, np.newaxis, np.newaxis]
        power[0] += acc
        acc = power.sum(axis=0)
    r = np.fft.irfft(acc, n=length, axis=1)            # lags 0..N-1, then wrapped negatives
    r_pad = np.zeros((n_rec, n_fft))
    r_pad[:, :n] = r[:, :n]
    r_pad[:, n_fft - (n - 1):] = r[:, length - (n - 1):]
    power = np.maximum(np.fft.rfft(r_pad, axis=1).real, 0.0)
    return 20 * np.log10(np.sqrt(power) + 1e-12)


def diffuse_field_db(hrirs, weights, n_fft, method="auto"):
    """Weighted power-average of all measurements, in dB. Shape (receivers, n_fft//2+1).

    method: "auto" uses the fast autocorrelation path when it is a clear win
    (short IRs relative to n_fft) and the exact direct path otherwise;
    "direct" / "fast" force one of them.
    """
    if method != "direct":
        length = fast_path_length(hrirs.shape[2], n_fft)
        if length is not None:
            return diffuse_field_db_fast(hrirs, weights, n_fft, length)
        if method == "fast":
            raise ValueError("fast diffuse-field path not valid for this size")
    return diffuse_field_db_direct(hrirs, weights, n_fft)


def find_closest_grid_point(source_pos, target_az, target_el):
    """Finds index of closest grid point using Cartesian Euclidean distance."""
    # target_cart will be shape (1, 3)
    target_cart = spherical_to_cartesian(1.0, np.array([target_az]), np.array([target_el]))
    
    az = source_pos[:, 0]
    el = source_pos[:, 1]
    source_cart = spherical_to_cartesian(1.0, az, el)
    
    # Calculate distances from each source to the single target
    distances = np.linalg.norm(source_cart - target_cart, axis=1)
    return np.argmin(distances)

def apply_spectral_tilt(freqs, magnitude_db, slope_per_octave, ref_freq=1000.0):
    """Applies a dB/octave tilt pivoting at ref_freq."""
    if slope_per_octave == 0:
        return magnitude_db
    num_octaves = np.log2(freqs / ref_freq)
    tilt_curve = num_octaves * slope_per_octave
    return magnitude_db + tilt_curve

def hybrid_params_from_args(args):
    """HybridParams from the --hybrid-* args (raises ValueError if out of range)."""
    return HybridParams(
        xover_hz=args.hybrid_xover_hz,
        xover_width_oct=args.hybrid_xover_width_oct,
        tv_weight=args.hybrid_tv_weight,
        s_factor=args.hybrid_s_factor,
        s_min=args.hybrid_s_min,
        s_max=args.hybrid_s_max,
        huber_window=args.hybrid_huber_window,
        huber_delta=args.hybrid_huber_delta,
        huber_iter=args.hybrid_huber_iter,
        low_mode=args.hybrid_low_mode,
        top_smoothing=args.hybrid_top_smoothing,
        top_start_hz=args.hybrid_top_start_hz,
        top_end_hz=args.hybrid_top_end_hz,
        top_n=args.hybrid_top_n,
    )

def reflection_gate_params_from_args(args):
    """ReflectionGateParams from the --reflection-gate* args (raises ValueError if
    out of range). Attributes missing from a hand-built Namespace mean "gate off"."""
    return ReflectionGateParams(
        enabled=bool(getattr(args, "reflection_gate", False)),
        gate_ms=getattr(args, "reflection_gate_ms", 1.6),
        fade_in_start_hz=getattr(args, "reflection_gate_fade_in_start_hz", 400.0),
        fade_in_end_hz=getattr(args, "reflection_gate_fade_in_end_hz", 600.0),
        fade_out_start_hz=getattr(args, "reflection_gate_fade_out_start_hz", 16000.0),
        fade_out_end_hz=getattr(args, "reflection_gate_fade_out_end_hz", 18000.0),
    )


def make_smoother(args):
    """Return (smooth_fn(freqs, mags_db, out_freqs), label) for --smoothing.

    Both modes go through core.smoothing.smooth_spectrum (--smoothing-window
    shaped log-frequency window, band-limited to the output grid, averaged in
    --smoothing-mean-mode): 'variable' uses the frequency-dependent width from
    --var-smooth-profile; an integer string N uses a fixed 1/N-octave width;
    'hybrid' is core.hybrid_smoothing (--hybrid-* parameters; --smoothing-window
    and --smoothing-mean-mode shape its first, 1/48-octave stage).
    smooth_fn evaluates the smoothed spectrum directly at out_freqs. The Hybrid
    smoother picks its spline smoothness s per curve; smooth_fn.last_s holds the
    s of its most recent call (absent on the other modes; None when
    --hybrid-low-mode is not 'spline', since there is no spline).
    """
    mean_mode = args.smoothing_mean_mode
    window = args.smoothing_window
    if str(args.smoothing).lower() == "hybrid":
        # Built here (not only in main()) so a bad value in manifest mode, which
        # bypasses argparse, fails that job with a [JOB FAIL] line.
        hparams = hybrid_params_from_args(args)
        def smooth_hybrid(freqs, mags, out_freqs):
            out, smooth_hybrid.last_s = hybrid_smooth(
                freqs, mags, hparams, out_freqs, mean_mode=mean_mode, window=window, return_s=True)
            return out
        smooth_hybrid.last_s = None
        return smooth_hybrid, "Hybrid Smoothing"
    if str(args.smoothing).lower() == "variable":
        params = SmoothingParams(
            points=parse_profile(args.var_smooth_profile),
            mean_mode=mean_mode,
            window=window,
        )
        return (lambda freqs, mags, out_freqs: variable_smooth(freqs, mags, params, out_freqs),
                "Variable Smoothing")

    fraction = int(args.smoothing)
    return (lambda freqs, mags, out_freqs: fixed_smooth(freqs, mags, fraction, out_freqs,
                                                        mean_mode=mean_mode, window=window),
            f"1/{fraction} Octave Smoothing")

def save_text_data(filename, freqs, mag, delimiter="\t"):
    """Saves magnitude data with custom delimiter. Includes header for CSVs."""
    try:
        is_csv = filename.lower().endswith(".csv")
        with open(filename, 'w', newline='') as ffile:
            if is_csv:
                ffile.write(f"Frequency (Hz){delimiter}Magnitude (dB)\n")
            
            for f, m in zip(freqs, mag):
                ffile.write(f"{f:.6f}{delimiter}{m:.3f}\n")
        print(f"   [+] Saved: {os.path.basename(filename)}")
    except IOError as e:
        print(f"[ERROR] Saving file {filename}: {e}")

def load_lf_reference(file_path):
    """Loads LF reference magnitude from a tab-delimited TXT file."""
    try:
        data = np.loadtxt(file_path)
        return data[:, 0], data[:, 1]
    except Exception as e:
        print(f"[ERROR] Loading LF reference '{file_path}': {e}")
        return None, None

def apply_lf_extension(target_freqs, val_db, ref_freqs, ref_db, xover_freq,
                       blend_low_oct=0.50, blend_high_oct=1.0):
    """Applies LF extension with a cosine crossfade."""
    # Interpolate reference to match target frequencies
    interp_ref_db = np.interp(target_freqs, ref_freqs, ref_db)

    # Level match at crossover
    xover_idx = (np.abs(target_freqs - xover_freq)).argmin()
    offset = val_db[xover_idx] - interp_ref_db[xover_idx]
    matched_ref_db = interp_ref_db + offset

    # Convert to linear amplitude
    val_lin = 10**(val_db / 20.0)
    ref_lin = 10**(matched_ref_db / 20.0)

    # Crossfade weights (configurable octave widths)
    f_low = xover_freq / (2**blend_low_oct)
    f_high = xover_freq * (2**blend_high_oct)
    
    weights_ref = np.zeros_like(target_freqs)
    mask_low = target_freqs <= f_low
    mask_high = target_freqs >= f_high
    mask_mid = (target_freqs > f_low) & (target_freqs < f_high)
    
    weights_ref[mask_low] = 1.0
    weights_ref[mask_high] = 0.0
    
    # Logarithmic transition
    if np.any(mask_mid):
        log_f = np.log2(target_freqs[mask_mid])
        log_low = np.log2(f_low)
        log_high = np.log2(f_high)
        phase = np.pi * (log_f - log_low) / (log_high - log_low)
        weights_ref[mask_mid] = (1.0 + np.cos(phase)) / 2.0
        
    weights_val = 1.0 - weights_ref
    
    # Blend and convert back to dB
    combined_lin = (ref_lin * weights_ref) + (val_lin * weights_val)
    return 20 * np.log10(combined_lin + 1e-12)


# Per-job override keys: any absent from a manifest job dict simply stays
# unset (None on the built Namespace), which run_dfhrtf() treats as "skip
# this output" for every one of these (all are `if args.X:`-guarded).
_MANIFEST_JOB_OVERRIDE_KEYS = (
    "input", "text_out_l", "text_out_r", "text_out_avg",
    "graph_out", "graph_stereo_out", "graph_weighted_out",
)


def run_manifest(manifest_path):
    """
    Batch-process multiple DFHRTF extraction jobs from one JSON manifest:
      {"common": {...shared flags, same dest names as the CLI...},
       "jobs": [{"input": ..., "text_out_l": ..., "text_out_r": ...,
                 "text_out_avg": ..., "graph_out": ..., "graph_stereo_out": ...,
                 "graph_weighted_out": ...}, ...]}

    `common` must supply every attribute run_dfhrtf() reads off `args`
    *unconditionally* (e.g. avg_algo, which the original CLI defaulted via
    argparse even when --avg-algo wasn't passed) — there is no argparse
    default fallback here, since manifest mode builds the Namespace directly
    from the dict rather than re-parsing. Per-job keys (see
    _MANIFEST_JOB_OVERRIDE_KEYS) overlay on top of common for each job.

    Each job is wrapped in try/except (including SystemExit, since
    run_dfhrtf() calls sys.exit(1) on a missing input file — that must not
    abort the whole manifest) so one failure doesn't stop its siblings;
    prints a `[JOB OK]`/`[JOB FAIL]` sentinel line per job. Returns a process
    exit code (nonzero if any job failed).
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    common = manifest.get("common", {})
    exit_code = 0

    for job in manifest.get("jobs", []):
        job_dict = dict(common)
        for key in _MANIFEST_JOB_OVERRIDE_KEYS:
            job_dict[key] = job.get(key)
        ns = argparse.Namespace(**job_dict)
        input_path = job_dict.get("input")
        try:
            run_dfhrtf(ns)
            print(f"[JOB OK] {input_path}")
        except SystemExit as e:
            exit_code = 1
            print(f"[JOB FAIL] {input_path}: exit code {e.code}")
        except Exception as e:
            exit_code = 1
            print(f"[JOB FAIL] {input_path}: {e}")

    return exit_code


def build_parser():
    """Construct the CLI argument parser.

    Module-level (rather than inline in main()) so tests can derive a complete
    default Namespace via `vars(build_parser().parse_args([]))` instead of
    hand-copying defaults. `--input` is deliberately not argparse-`required`;
    main() enforces it with parser.error() after parsing, so parse_args([])
    yields a full default namespace.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=None,
                        help="Path to a JSON manifest for chunked/parallel batch processing "
                             "(runs multiple jobs in this one process; skips --input)")
    parser.add_argument("--input", required=False, help="Path to input SOFA file")

    # Explicit Outputs (UI-driven)
    parser.add_argument("--text-out-l", help="Explicit path for Left ear text output")
    parser.add_argument("--text-out-r", help="Explicit path for Right ear text output")
    parser.add_argument("--text-out-avg", help="Explicit path for Average text output")
    parser.add_argument("--avg-algo", default="Arithmetic Mean", help="L/R averaging algorithm: 'Arithmetic Mean', 'Geo-Arc-Length', or 'Soft-DTW'")
    parser.add_argument("--graph-out", help="Explicit path for Graph plot output")
    parser.add_argument("--graph-stereo-out", help="Explicit path for Stereo graph plot output")
    parser.add_argument("--graph-weighted-out", help="Explicit path for Weighted Grid plot output")
    parser.add_argument("--delimiter", default="\t", help="Delimiter for text outputs")
    
    # Refinement Parameters
    parser.add_argument("--smoothing", type=str, default="variable",
                        help="'variable' for frequency-dependent smoothing, 'hybrid' for the adaptive Hybrid "
                             "smoother, or an integer N for fixed 1/N-octave smoothing")
    parser.add_argument("--tilt", type=float, default=0.0, help="Spectral Tilt (dB/oct)")
    parser.add_argument("--lr-avg-gamma", type=float, default=0.01, help="Soft-DTW gamma for per-SOFA L/R average")
    parser.add_argument("--lf_ext_dfhrtf", action="store_true", help="Enable Low Frequency extension using reference file")
    parser.add_argument("--lf_ext_dfhrtf_xover", type=float, default=1000.0, help="Crossover frequency for LF extension")

    # Advanced tunable parameters (forwarded from dfhrtf.advanced config section)
    parser.add_argument("--n-fft",                  type=int,   default=16384,
                        help="FFT size for diffuse-field computation")
    parser.add_argument("--output-octave-fraction",  type=int,   default=48,
                        help="Resolution of output frequency grid (1/N octave)")
    parser.add_argument("--norm-freq-hz",            type=float, default=1000.0,
                        help="0 dB reference frequency for normalization (Hz)")
    parser.add_argument("--lf-blend-low-oct",        type=float, default=0.50,
                        help="Octaves below crossover for LF extension crossfade start")
    parser.add_argument("--lf-blend-high-oct",       type=float, default=1.0,
                        help="Octaves above crossover for LF extension crossfade end")
    parser.add_argument("--stereo-angle",            type=float, default=30.0,
                        help="Azimuth angle (degrees) for stereo graph L/R measurement")

    parser.add_argument("--smoothing-mean-mode", choices=["power", "db", "cubic"], default="power",
                        help="Window average for every smoothing mode: 'power' (mean of 10^(dB/10)), "
                             "'db' (mean of dB, favors nulls) or 'cubic' REW-style (favors peaks)")

    parser.add_argument("--smoothing-window", choices=["gaussian", "flat"], default="gaussian",
                        help="Window shape for every smoothing mode: 'gaussian' (default) or 'flat' "
                             "(rectangular; reproduces output from before the Gaussian was added)")

    # Variable smoothing profile (used when --smoothing variable)
    parser.add_argument("--var-smooth-profile", default="350:2,6000:12:0.88,14000:12,17500:4:1.6",
                        help="Variable smoothing width profile as comma-separated freq:n[:gamma] "
                             "points (freq Hz strictly increasing; window is 1/n octave; gamma warps "
                             "the ramp arriving at that point, 1.0 = linear in log-frequency)")

    # Hybrid smoothing (used when --smoothing hybrid); see core/hybrid_smoothing.py
    parser.add_argument("--hybrid-xover-hz", type=float, default=6000.0,
                        help="Hybrid: crossover between the low/mid spline and the HF robust fit (Hz)")
    parser.add_argument("--hybrid-xover-width-oct", type=float, default=0.20,
                        help="Hybrid: logistic crossfade width (octaves)")
    parser.add_argument("--hybrid-tv-weight", type=float, default=0.60,
                        help="Hybrid: total-variation denoising weight for the low/mid ripple detector")
    parser.add_argument("--hybrid-s-factor", type=float, default=3.0,
                        help="Hybrid: spline smoothness s = factor * N * sigma^2, from each curve's own "
                             "noise sigma below the crossover (N = 479 grid points)")
    parser.add_argument("--hybrid-s-min", type=float, default=2.5,
                        help="Hybrid: lower bound of the per-curve spline smoothness s")
    parser.add_argument("--hybrid-s-max", type=float, default=12.0,
                        help="Hybrid: upper bound of the per-curve spline smoothness s")
    parser.add_argument("--hybrid-huber-window", type=int, default=9,
                        help="Hybrid: odd window (1/48-octave bins) of the HF local cubic fit")
    parser.add_argument("--hybrid-huber-delta", type=float, default=0.12,
                        help="Hybrid: minimum Huber outlier threshold (dB)")
    parser.add_argument("--hybrid-huber-iter", type=int, default=6,
                        help="Hybrid: IRLS iterations of the HF fit")
    parser.add_argument("--hybrid-low-mode", default="huber", choices=["spline", "none", "huber"],
                        help="Hybrid: what happens below the crossover: 'spline' (TV-weighted smoothing "
                             "spline), 'none' (the 1/48-octave curve unchanged) or 'huber' (the robust "
                             "HF fit across the whole spectrum; the crossover then has no effect)")
    parser.add_argument("--hybrid-top-smoothing", action=argparse.BooleanOptionalAction, default=True,
                        help="Hybrid: crossfade into wide 1/n-octave smoothing of the raw spectrum at the "
                             "top end (default on; --no-hybrid-top-smoothing disables)")
    parser.add_argument("--hybrid-top-start-hz", type=float, default=14000.0,
                        help="Hybrid top end: the crossfade into the wide smoothing starts here (Hz)")
    parser.add_argument("--hybrid-top-end-hz", type=float, default=17500.0,
                        help="Hybrid top end: from here up the output is the wide smoothing (Hz)")
    parser.add_argument("--hybrid-top-n", type=float, default=4.0,
                        help="Hybrid top end: the wide smoothing is 1/N octave")

    # Reflection gate (applied to the diffuse-field spectrum before smoothing);
    # see core/reflection_gate.py
    parser.add_argument("--reflection-gate", action=argparse.BooleanOptionalAction, default=True,
                        help="Remove rig-reflection ripple from the diffuse-field spectrum "
                             "(default on; --no-reflection-gate disables)")
    parser.add_argument("--reflection-gate-ms", type=float, default=1.6,
                        help="Reflection gate length in ms (0.5-10)")
    parser.add_argument("--reflection-gate-fade-in-start-hz", type=float, default=400.0,
                        help="Gate has no effect below this frequency")
    parser.add_argument("--reflection-gate-fade-in-end-hz", type=float, default=600.0,
                        help="Gate reaches full effect at this frequency")
    parser.add_argument("--reflection-gate-fade-out-start-hz", type=float, default=16000.0,
                        help="Gate starts fading out above this frequency")
    parser.add_argument("--reflection-gate-fade-out-end-hz", type=float, default=18000.0,
                        help="Gate has no effect above this frequency")

    parser.add_argument("--weighting-mode", default="auto", choices=["auto", "geometric", "uniform"],
                        help="Grid weighting mode: auto (detect balanced grids), geometric, or uniform 1/N")

    parser.add_argument("--grid-scale-mode", default="manual", choices=["auto", "manual"],
                        help="Weighted-grid color range: manual fixed low/high or auto (1st-99th pct)")
    parser.add_argument("--grid-scale-low",  type=float, default=0.0,
                        help="Manual color-range minimum, relative weight (1 = mean; default 0.0)")
    parser.add_argument("--grid-scale-high", type=float, default=2.0,
                        help="Manual color-range maximum, relative weight (1 = mean; default 2.0)")
    parser.add_argument("--preserve-lr-balance", action="store_true",
                        help="Normalize L and R with a single shared 1 kHz reference "
                             "(mean of L/R) to preserve the real inter-aural level offset")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.manifest:
        sys.exit(run_manifest(args.manifest))

    try:
        parse_profile(args.var_smooth_profile)
    except ValueError as exc:
        parser.error(f"--var-smooth-profile: {exc}")

    if str(args.smoothing).lower() == "hybrid":
        try:
            hybrid_params_from_args(args)
        except ValueError as exc:
            parser.error(f"--hybrid-*: {exc}")

    try:
        reflection_gate_params_from_args(args)
    except ValueError as exc:
        parser.error(f"--reflection-gate*: {exc}")

    if not args.input:
        parser.error("--input is required unless --manifest is given")

    run_dfhrtf(args)


def run_dfhrtf(args):
    """
    Full DFHRTF extraction pipeline for one SOFA file, reading every parameter
    off `args` (an argparse.Namespace — either the CLI-parsed one from main(),
    or a per-job Namespace built by run_manifest() from a manifest's common
    dict overlaid with that job's per-file overrides). No behavior change from
    the original inline main() body; only the wrapping changed, so this can be
    called once per job when batching multiple files through one process.
    """
    if not os.path.exists(args.input):
        print(f"[ERROR] Input file missing: {args.input}")
        sys.exit(1)

    # 1. Load Data
    sofa = read_sofa_robust(args.input)
    hrirs = sofa.Data_IR
    fs = float(sofa.Data_SamplingRate)

    # Resolve advanced params from args
    n_fft            = args.n_fft
    norm_freq_hz     = args.norm_freq_hz
    lf_blend_low_oct = args.lf_blend_low_oct
    lf_blend_high_oct= args.lf_blend_high_oct
    stereo_angle     = args.stereo_angle

    # Decide up front which outputs this job needs, so work nobody asked for
    # (FFT of every measurement, smoothing, the L/R average, ...) is skipped.
    need_df = bool(args.text_out_l or args.text_out_r or args.text_out_avg
                   or args.graph_out)
    need_spectrum = need_df or bool(args.graph_stereo_out)

    # 2. Compute Diffuse Field Response
    weights = None
    if need_df or args.graph_weighted_out:
        weights = calculate_geometric_weights(
            sofa.SourcePosition,
            weighting_mode=args.weighting_mode,
        )

    if need_spectrum:
        fft_freqs = np.fft.rfftfreq(n_fft, d=1/fs)

        # 3. Interpolate & Smooth
        target_freqs = generate_fractional_octave_frequencies(20, BAND_LIMIT_HZ,
                                                              fraction=args.output_octave_fraction)
        idx_norm = (np.abs(target_freqs - norm_freq_hz)).argmin()

        smooth_fn, smoothing_label = make_smoother(args)
        # Hybrid without a spline (low/mid regime 'none' or 'huber'): no s to report
        hybrid_low_mode = (args.hybrid_low_mode if str(args.smoothing).lower() == "hybrid"
                           and args.hybrid_low_mode != "spline" else None)
        print(f"   -> Applying {smoothing_label}...")

    if need_df:
        # FFT (Measurements, Receivers, Freqs) -> weighted power average, in dB
        avg_db = diffuse_field_db(hrirs, weights, n_fft)

        # Remove rig-reflection ripple before smoothing (diffuse-field path only)
        gate_params = reflection_gate_params_from_args(args)
        if gate_params.enabled:
            avg_db = reflection_gate_db(avg_db, fs, n_fft, gate_params)
            print(f"   -> Reflection gate: {gate_params.gate_ms:g} ms")

        val_l = smooth_fn(fft_freqs, avg_db[0], target_freqs)
        s_l = getattr(smooth_fn, "last_s", None)
        val_r = smooth_fn(fft_freqs, avg_db[1], target_freqs)
        df_hybrid_s = (s_l, smooth_fn.last_s) if s_l is not None else None
        gate_ms = gate_params.gate_ms if gate_params.enabled else None
        if df_hybrid_s:
            print(f"   -> Hybrid s: {format_hybrid_s(df_hybrid_s)}")
        elif hybrid_low_mode:
            print(f"   -> Hybrid low/mid: {hybrid_low_mode} (no spline s)")

        # 4. Normalize (0 dB at norm_freq_hz)
        # preserve_lr_balance: use a single shared mean reference so the real
        # inter-aural level difference (ILD) is preserved across L and R.
        if args.preserve_lr_balance:
            ref = (val_l[idx_norm] + val_r[idx_norm]) / 2.0   # shared → preserves ILD
            val_l -= ref
            val_r -= ref
        else:
            val_l -= val_l[idx_norm]
            val_r -= val_r[idx_norm]

        # 4.5 LF Extension
        if args.lf_ext_dfhrtf:
            print(f"   -> Applying LF Extension (xover: {args.lf_ext_dfhrtf_xover}Hz)...")
            ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lf_ref_mag.txt")
            ref_freqs, ref_db = load_lf_reference(ref_path)
            if ref_freqs is not None:
                val_l = apply_lf_extension(target_freqs, val_l, ref_freqs, ref_db,
                                           args.lf_ext_dfhrtf_xover,
                                           blend_low_oct=lf_blend_low_oct,
                                           blend_high_oct=lf_blend_high_oct)
                val_r = apply_lf_extension(target_freqs, val_r, ref_freqs, ref_db,
                                           args.lf_ext_dfhrtf_xover,
                                           blend_low_oct=lf_blend_low_oct,
                                           blend_high_oct=lf_blend_high_oct)

        # 5. Apply Tilt
        if args.tilt != 0:
            print(f"   -> Applying {args.tilt} dB/oct tilt...")
            val_l = apply_spectral_tilt(target_freqs, val_l, args.tilt, norm_freq_hz)
            val_r = apply_spectral_tilt(target_freqs, val_r, args.tilt, norm_freq_hz)

    # 6. Calculate Average (only when the average text file is requested)
    val_avg = None
    if args.text_out_avg:
        if args.avg_algo == "Arithmetic Mean":
            val_avg = (val_l + val_r) / 2.0
        else:
            from core.averaging import CurveAverager, CommonAxisInterpolator
            mags_2d = np.vstack([val_l, val_r])
            mag_min, mag_max = float(mags_2d.min()), float(mags_2d.max())
            if mag_max > mag_min:
                norm = (mags_2d - mag_min) / (mag_max - mag_min)
            else:
                norm = np.zeros_like(mags_2d)
            if args.avg_algo == "Geo-Arc-Length":
                log_f = np.log10(target_freqs)
                norm_freqs = (log_f - log_f.min()) / (log_f.max() - log_f.min())
                avg_norm = CurveAverager.geometric_arc_length_blend(norm_freqs, norm * 0.01) / 0.01
            elif args.avg_algo == "Soft-DTW":
                print("   -> Running Soft-DTW L/R average...")
                # n_workers=1: this runs inside a chunk subprocess; the parallel
                # chunk pool already provides the concurrency (no BLAS/thread fan-out).
                avg_norm = CurveAverager.soft_dtw_barycenter(norm, gamma=args.lr_avg_gamma, n_workers=1)
            else:
                avg_norm = CurveAverager.arithmetic_mean(norm)
            val_avg = CommonAxisInterpolator.unnormalize_magnitude(avg_norm, mag_min, mag_max)

    # 7. Generate Plot
    if args.graph_out:
        plt = _get_pyplot()
        plt.figure(figsize=(12, 7.2))
        plt.semilogx(target_freqs, val_l, label='Left Ear', linewidth=2, alpha=0.8)
        plt.semilogx(target_freqs, val_r, label='Right Ear', linewidth=2, alpha=0.8)

        title_str = f"Diffuse Field HRTF (Normalized)\n{graph_subtitle(args.tilt, args.smoothing, args.smoothing_window, df_hybrid_s, gate_ms, hybrid_low_mode)}"
        plt.title(title_str)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude (dB)")
        plt.ylim(-25, 25)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.xlim(20, 20000)

        plt.savefig(args.graph_out, dpi=150)
        print(f"   [+] Saved Plot: {os.path.basename(args.graph_out)}")
        plt.close()

    # 7.5 Stereo Graph (+/- stereo_angle degrees)
    # To be added to an HRTF or Graph-specific Tab later
    if args.graph_stereo_out:
        az_left  = stereo_angle
        az_right = 360.0 - stereo_angle  # e.g. 330° for 30°
        print(f"   -> Calculating +/-{stereo_angle:.0f}° Stereo Response...")
        # Find closest grid points: Left (+az), Right (-az / mirror)
        idx_30L = find_closest_grid_point(sofa.SourcePosition, az_left, 0.0)
        idx_30R = find_closest_grid_point(sofa.SourcePosition, az_right, 0.0)

        # Log what we found
        az_L, el_L = sofa.SourcePosition[idx_30L, 0], sofa.SourcePosition[idx_30L, 1]
        az_R, el_R = sofa.SourcePosition[idx_30R, 0], sofa.SourcePosition[idx_30R, 1]
        print(f"      Closest to L(+{az_left:.0f},0): az={az_L:.1f}, el={el_L:.1f}")
        print(f"      Closest to R(-{stereo_angle:.0f},0): az={az_R:.1f}, el={el_R:.1f}")

        # Process L Ear
        mag_30L = 20 * np.log10(np.abs(np.fft.rfft(hrirs[idx_30L, 0, :], n=n_fft)) + 1e-12)
        val_30L = smooth_fn(fft_freqs, mag_30L, target_freqs)
        s_30l = getattr(smooth_fn, "last_s", None)

        # Process R Ear
        mag_30R = 20 * np.log10(np.abs(np.fft.rfft(hrirs[idx_30R, 1, :], n=n_fft)) + 1e-12)
        val_30R = smooth_fn(fft_freqs, mag_30R, target_freqs)
        stereo_hybrid_s = (s_30l, smooth_fn.last_s) if s_30l is not None else None
        if stereo_hybrid_s:
            print(f"   -> Hybrid s (stereo): {format_hybrid_s(stereo_hybrid_s)}")
        elif hybrid_low_mode:
            print(f"   -> Hybrid low/mid (stereo): {hybrid_low_mode} (no spline s)")

        # Normalize — shared reference preserves the stereo pair's ILD
        if args.preserve_lr_balance:
            ref_s = (val_30L[idx_norm] + val_30R[idx_norm]) / 2.0
            val_30L -= ref_s
            val_30R -= ref_s
        else:
            val_30L -= val_30L[idx_norm]
            val_30R -= val_30R[idx_norm]

        # Apply LF extension and tilt identically
        if args.lf_ext_dfhrtf:
            ref_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lf_ref_mag.txt")
            ref_freqs, ref_db = load_lf_reference(ref_path)
            if ref_freqs is not None:
                val_30L = apply_lf_extension(target_freqs, val_30L, ref_freqs, ref_db,
                                             args.lf_ext_dfhrtf_xover,
                                             blend_low_oct=lf_blend_low_oct,
                                             blend_high_oct=lf_blend_high_oct)
                val_30R = apply_lf_extension(target_freqs, val_30R, ref_freqs, ref_db,
                                             args.lf_ext_dfhrtf_xover,
                                             blend_low_oct=lf_blend_low_oct,
                                             blend_high_oct=lf_blend_high_oct)

        if args.tilt != 0:
            val_30L = apply_spectral_tilt(target_freqs, val_30L, args.tilt, norm_freq_hz)
            val_30R = apply_spectral_tilt(target_freqs, val_30R, args.tilt, norm_freq_hz)
            
        # Plot
        plt = _get_pyplot()
        plt.figure(figsize=(12, 7.2))
        plt.semilogx(target_freqs, val_30L, label='Left Ear (+30°)', linewidth=2, alpha=0.8)
        plt.semilogx(target_freqs, val_30R, label='Right Ear (-30°)', linewidth=2, alpha=0.8)
        
        title_str = f"Stereo Response (+/-30°)\n{graph_subtitle(args.tilt, args.smoothing, args.smoothing_window, stereo_hybrid_s, hybrid_low_mode=hybrid_low_mode)}"
        plt.title(title_str)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude (dB)")
        plt.ylim(-25, 25)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.xlim(20, 20000)
        
        plt.savefig(args.graph_stereo_out, dpi=150)
        print(f"   [+] Saved Stereo Plot: {os.path.basename(args.graph_stereo_out)}")
        plt.close()

    # 7.6 Weighted Grid Plot (all nodes; zero-weight ones grey, rest coloured by relative weight)
    if args.graph_weighted_out:
        print("   -> Plotting Weighted Grid...")
        src = sofa.SourcePosition
        radius = float(get_dominant_radius(src))
        cart = spherical_to_cartesian(radius, src[:, 0], src[:, 1])
        mask = weights > 0                      # surviving (cleaned) points only
        cov = grid_coverage(src[mask, 0], src[mask, 1])

        plt = _get_pyplot()
        fig = plt.figure(figsize=FIGSIZE)
        plot_weighted_grid(
            fig, cart, weights,
            name=os.path.splitext(os.path.basename(args.input))[0],
            radius=radius, coverage=cov,
            vmin=args.grid_scale_low, vmax=args.grid_scale_high,
            auto_scale=(args.grid_scale_mode == "auto"),
            weighting_mode=args.weighting_mode,
        )
        fig.savefig(args.graph_weighted_out, dpi=150)
        print(f"   [+] Saved Weighted Grid: {os.path.basename(args.graph_weighted_out)}")
        plt.close(fig)

    # 8. Save Text Files
    if args.text_out_l:
        save_text_data(args.text_out_l, target_freqs, val_l, args.delimiter)
    if args.text_out_r:
        save_text_data(args.text_out_r, target_freqs, val_r, args.delimiter)
    if args.text_out_avg:
        save_text_data(args.text_out_avg, target_freqs, val_avg, args.delimiter)

if __name__ == "__main__":
    import traceback
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        # Ensure a full traceback is always captured by the parent process
        input_hint = ""
        try:
            import sys as _sys
            for _i, _a in enumerate(_sys.argv):
                if _a == "--input" and _i + 1 < len(_sys.argv):
                    input_hint = f"\n  Input: {_sys.argv[_i + 1]}"
                    break
        except Exception:
            pass
        print(f"\n[UNCAUGHT EXCEPTION]{input_hint}", flush=True)
        traceback.print_exc()
        sys.exit(1)
