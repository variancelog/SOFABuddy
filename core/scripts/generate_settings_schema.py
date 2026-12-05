"""
core/scripts/generate_settings_schema.py

Generates  core/default_settings.schema.json  from the SCHEMA validation dict
in core/config.py.  Run this after adding or changing any SCHEMA entry:

    python -m core.scripts.generate_settings_schema

build_schema() is also importable by the pytest drift-guard test so CI can
detect any desync between SCHEMA and the committed schema file without writing
to disk.
"""

import json
import sys
from pathlib import Path

# Make `core` importable whether we're run as a module (-m) or a plain script.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.config import SCHEMA, SCHEMA_VERSION
from core.smoothing import PROFILE_FREQ_RANGE, PROFILE_GAMMA_RANGE, PROFILE_N_RANGE

_SCHEMA_OUT = Path(__file__).parent.parent / "default_settings.schema.json"

# ── Descriptions ──────────────────────────────────────────────────────────────
# Human-readable descriptions for every SCHEMA key.  These are the only part
# of the schema that can't be derived mechanically; everything else (types,
# bounds, enums) is generated from config.py SCHEMA.

DESCRIPTIONS: dict[str, str] = {
    # output
    "output.default": (
        "Use per-source-folder output locations. When true, each SOFA file is "
        "written alongside its source folder; when false the single custom "
        "'folder' path is used as the shared root."
    ),
    "output.folder": (
        "Custom output root folder path.  Only used when 'default' is false."
    ),

    # sofa — surfaced settings
    "sofa.enabled": (
        "Enable the SOFA mastering stage. Input SOFA files are resampled, "
        "globally aligned, and optionally radius-normalised and DF-equalised "
        "before DFHRTF analysis."
    ),
    "sofa.samplerates": (
        "Target samplerates (Hz) to export. Each selected samplerate produces "
        "a separate mastered SOFA file."
    ),
    "sofa.phase_mode": (
        "Phase treatment for the HRIR output. 'Original Phase' preserves the "
        "measured phase response unmodified."
    ),
    "sofa.lf_extension": (
        "Extend the HRIR below the measurement's reliable low-frequency limit "
        "by blending in a synthetic min-phase signal derived from the reference "
        "LF curve (data/lf_ref_mag.txt)."
    ),
    "sofa.xover": (
        "Crossover frequency (Hz) for the Single curve LF extension. The synthetic "
        "LF signal is spliced in below this frequency; blend width is controlled "
        "by advanced.blend_low_oct / blend_high_oct. Not used by the Per-direction "
        "mode (see xover_per_direction)."
    ),
    "sofa.lf_mode": (
        "LF extension method (used when lf_extension is on). 'Per-direction' "
        "replaces the low end of each direction with the low-frequency response "
        "of a simulated head, time-aligned to that direction and joined at the "
        "crossover, so left/right level differences and interaural timing "
        "survive. 'Single curve' blends one fixed reference curve into every "
        "direction (the original method; crossover in xover)."
    ),
    "sofa.xover_auto": (
        "Per-direction mode: choose the crossover per file. Simulated files and "
        "datasets whose authors already extended the low end are skipped (no "
        "extension); known datasets use the value in data/lf_datasets.json; any "
        "other file uses 300 Hz."
    ),
    "sofa.xover_per_direction": (
        "Per-direction mode: crossover frequency (Hz) used when xover_auto is "
        "off. The donor response is used at and below this frequency and the "
        "file's own response from half an octave above it."
    ),
    "sofa.uneq": (
        "Output an un-equalized (raw diffuse-field) SOFA file in addition to "
        "the DF-equalized variant."
    ),
    "sofa.dfeq": (
        "Apply diffuse-field equalization — each HRIR is divided by the "
        "geometry-weighted DF average response so the net speaker-to-ear "
        "transfer is flat on average."
    ),
    "sofa.normalize_distance": (
        "Harmonize all HRIRs to a common listening radius by applying an "
        "inverse-distance gain and rewriting the SourcePosition radius metadata "
        "to the target. No propagation delay is encoded in the impulse response "
        "(distance is declared via metadata), so the frequency response is "
        "unchanged at any output length."
    ),
    "sofa.distance_m": (
        "Target listening radius in metres for distance normalization. "
        "Typical values are 1.0 – 2.0 m."
    ),
    "sofa.hrir_length_mode": (
        "How the output HRIR length is chosen. Auto keeps the response about 10.7 ms "
        "long at every output sample rate (512 samples at 44.1 and 48 kHz, 1024 at "
        "96 kHz); Manual uses sofa.hrir_length for every rate. A longer output has no "
        "latency cost because the arrival stays at the same sample. Default Auto."
    ),
    "sofa.hrir_length": (
        "Output HRIR length in samples after processing and windowing, used when "
        "hrir_length_mode is Manual. Lengths under about 8 ms (384 samples at 44.1 "
        "and 48 kHz, 768 at 96 kHz) measurably change the response."
    ),
    "sofa.ild_fix": (
        "Balance inter-aural level differences (ILD) in mastered SOFA files. "
        "Applies a split-level broadband scalar correction when the estimated "
        "diffuse-field ILD exceeds ild_threshold."
    ),
    "sofa.ild_threshold": (
        "ILD correction threshold in dB. Files whose estimated diffuse-field "
        "ILD (300–6000 Hz mean) exceeds this value are corrected. Calibration "
        "offsets are typically ≥ 1.5 dB; acoustic ILD is usually < 0.5 dB."
    ),
    "sofa.naming": (
        "Output filename template for mastered SOFA files. "
        "Supported variables: {folder}, {filename}, {samplerate}, {eq}."
    ),

    # sofa — advanced tunables
    "sofa.advanced.processing_length": (
        "Internal FFT processing length in samples. Must be ≥ hrir_length; "
        "larger values reduce time-domain aliasing during convolution steps."
    ),
    "sofa.advanced.norm_target_db": (
        "Peak normalization target level in dBFS applied to each output SOFA "
        "file after all processing."
    ),
    "sofa.advanced.onset_buffer": (
        "Extra samples prepended before the detected HRIR onset when aligning "
        "impulse responses. Provides headroom for pre-ringing."
    ),
    "sofa.advanced.onset_threshold_ratio": (
        "Fraction of the HRIR's peak amplitude used to detect the onset sample "
        "(first sample that exceeds peak × threshold)."
    ),
    "sofa.advanced.blend_low_oct": (
        "Lower fade width in octaves below sofa.xover. The synthetic LF signal "
        "starts blending in at xover / 2^blend_low_oct."
    ),
    "sofa.advanced.blend_high_oct": (
        "Upper fade width in octaves above sofa.xover. The original signal is "
        "fully restored at xover × 2^blend_high_oct."
    ),
    "sofa.advanced.ild_low_freq": (
        "Lower edge (Hz) of the frequency band used to estimate the "
        "diffuse-field ILD for correction. Default 300 Hz."
    ),
    "sofa.advanced.ild_high_freq": (
        "Upper edge (Hz) of the frequency band used to estimate the "
        "diffuse-field ILD for correction. Default 6000 Hz."
    ),
    "sofa.advanced.rig_correction": (
        "Remove measurement-rig reflection ripple (about 0.5-5 kHz) from the "
        "impulse responses before mastering, using the shipped correction "
        "profile of the file's dataset (ARI-B, ARI-C, HUTUBS measured, FABIAN "
        "measured). The profile is applied only if the file's sampling rate, "
        "directions, subject code and dataset metadata all match exactly one "
        "profile; any other file is left untouched. Applied in memory at the "
        "file's own sampling rate; source files are never modified. The "
        "corrected responses are 512 samples long, so sofa.hrir_length of 512 "
        "keeps the full correction below about 1 kHz (256 undoes part of it). "
        "Default true."
    ),
    "sofa.advanced.hutubs_14k7_repair": (
        "Repair the narrow defect near 14.7 kHz that is present in every "
        "HUTUBS-measured file (per-subject strength from a shipped model). "
        "Independent of rig_correction; only HUTUBS-measured files that match "
        "the shipped profile are touched. Default true."
    ),

    "sofa.advanced.hrir_reflection_gate": (
        "Per-impulse reflection gate for MEASURED files: each HRIR is cut a "
        "short time after its own arrival (1.6 ms from 2 kHz up, longer at "
        "lower frequencies and at the far ear), faded in above about 450 Hz and "
        "out at 5-6.5 kHz, to remove late measurement-rig reflections from the "
        "individual impulses; the gate itself changes almost nothing below "
        "450 Hz or above 6.5 kHz (with LF extension on, the bass is rebuilt "
        "from the 450-1000 Hz band, which it does change). Applied in memory "
        "after rig_correction and before any other mastering step. The "
        "impulses are made 10 ms longer in memory so the correction is never "
        "cut off abruptly; the mastered file still has exactly the length "
        "the settings ask for. The output History gets a marker (a file "
        "carrying it is never gated twice). It cannot tell a rig reflection "
        "from a real torso/shoulder reflection, so on torso-accurate data it "
        "removes a few tenths of a dB of real far-ear energy at 0.6-2.5 kHz. "
        "Do not use on simulated files. Default false."
    ),

    # dfhrtf — surfaced settings
    "dfhrtf.enabled": (
        "Enable the DFHRTF extraction stage. Computes geometry-weighted "
        "spectral averages from SOFA files, applies smoothing and tilt, and "
        "writes text and/or graph outputs."
    ),
    "dfhrtf.per_sofa_lr": (
        "Write separate per-channel (L and R) DFHRTF text files for each "
        "SOFA file."
    ),
    "dfhrtf.per_sofa_avg": (
        "Write a single averaged DFHRTF text file per SOFA file, combining L "
        "and R via the algorithm selected in per_sofa_avg_algo."
    ),
    "dfhrtf.per_sofa_avg_algo": (
        "Algorithm used to average the L and R DFHRTF curves when writing "
        "per-SOFA average outputs."
    ),
    "dfhrtf.text_filename": (
        "Text output filename template. "
        "Supported variables: {folder}, {filename}, {samplerate}, {tilt}, {smoothing}, {LR}."
    ),
    "dfhrtf.text_delimiter": (
        "Column delimiter written in DFHRTF text output files."
    ),
    "dfhrtf.text_extension": (
        "File extension for DFHRTF text output files."
    ),
    "dfhrtf.dfhrtf_graphs": (
        "Generate a DFHRTF magnitude plot for each processed SOFA file."
    ),
    "dfhrtf.weighted_grid": (
        "Generate a geometry-weighted measurement grid visualization plot."
    ),
    "dfhrtf.weighted_grid_scope": (
        "Whether the weighted grid plot is computed per source folder or once "
        "across all input files."
    ),
    "dfhrtf.advanced.weighted_grid_scale_mode": (
        "Colour range of the weighted-grid plot. 'manual' uses the fixed "
        "weighted_grid_rel_low/high range; 'auto' uses the 1st-99th percentile "
        "of the relative weights."
    ),
    "dfhrtf.advanced.weighted_grid_rel_low": (
        "Lower end of the manual weighted-grid colour range, in relative "
        "solid-angle weight (weight x node count; 1 = mean)."
    ),
    "dfhrtf.advanced.weighted_grid_rel_high": (
        "Upper end of the manual weighted-grid colour range, in relative "
        "solid-angle weight (weight x node count; 1 = mean)."
    ),
    "dfhrtf.graph_filename": (
        "Graph output filename template. "
        "Supported variables: {folder}, {filename}, {samplerate}, {tilt}, "
        "{smoothing}, {graphtype}."
    ),
    "dfhrtf.graph_extension": (
        "Image format for graph output files."
    ),
    "dfhrtf.avg_graph_filename": (
        "Average DFHRTF graph filename template. Supported variables: "
        "{folder}, {tilt}, {smoothing}, {graphtype}."
    ),
    "dfhrtf.smoothing": (
        "Smoothing applied to the DFHRTF magnitude curve, using a window on a "
        "log-frequency axis (shape set by advanced.smoothing_window). 'Variable' "
        "uses a frequency-dependent window width, tunable via "
        "advanced.variable_smoothing_profile; 'Hybrid' is an adaptive smoother "
        "that bridges narrow measurement ripple below a crossover and keeps real "
        "narrow pinna peaks and notches above it (tuned by the advanced.hybrid_* "
        "settings); '1/N' uses a fixed 1/N-octave window. Data above 20 kHz is "
        "excluded from every window. The averaging domain is set by "
        "advanced.smoothing_mean_mode. Tilt and LF extension are applied after "
        "smoothing in every mode."
    ),
    "dfhrtf.tilt": (
        "Spectral tilt applied to the DFHRTF output in dB/octave. Negative "
        "values roll off the high frequencies; 0.0 means no tilt."
    ),
    "dfhrtf.extend_lf": (
        "Extend the DFHRTF below its reliable LF limit by blending in the "
        "reference LF curve (data/lf_ref_mag.txt)."
    ),
    "dfhrtf.xover": (
        "Crossover frequency (Hz) for DFHRTF LF extension blending."
    ),
    "dfhrtf.avg_all": (
        "Compute a global average DFHRTF across all processed SOFA files after "
        "per-file extraction completes."
    ),
    "dfhrtf.algo": (
        "Algorithm used for global multi-file averaging."
    ),
    "dfhrtf.exclude_outliers": (
        "Remove curves whose pairwise Soft-DTW distance from the median exceeds "
        "averaging.outlier_threshold_std standard deviations before global "
        "averaging."
    ),

    # dfhrtf — advanced tunables
    "dfhrtf.advanced.n_fft": (
        "FFT size for DFHRTF spectral computation. Larger values give finer "
        "frequency resolution but increase processing time."
    ),
    "dfhrtf.advanced.output_octave_fraction": (
        "Output frequency grid resolution in fractional octaves for DFHRTF text "
        "files (e.g. 48 = 1/48-octave spacing)."
    ),
    "dfhrtf.advanced.norm_freq_hz": (
        "Reference frequency (Hz) at which the DFHRTF magnitude is normalized "
        "to 0 dB before writing outputs."
    ),
    "dfhrtf.advanced.lf_blend_low_oct": (
        "Lower fade width in octaves below dfhrtf.xover for DFHRTF LF "
        "extension blending."
    ),
    "dfhrtf.advanced.lf_blend_high_oct": (
        "Upper fade width in octaves above dfhrtf.xover for DFHRTF LF "
        "extension blending."
    ),
    "dfhrtf.advanced.stereo_angle_deg": (
        "Azimuth angle (degrees) used when extracting L/R off-axis curves for "
        "stereo graph outputs."
    ),
    "dfhrtf.advanced.variable_smoothing_profile": (
        "Variable smoothing width profile: a list of points {freq, n, gamma?}. "
        "The smoothing window is 1/n octave wide. Below the first point the width "
        "is held at the first point's 1/n, above the last point at the last "
        "point's. Between two points the width is interpolated over log-frequency, "
        "warped by t^gamma (1.0 = linear; <1 moves the transition toward the "
        "earlier point, >1 toward the later one). 'gamma' belongs to the point a "
        "ramp arrives at and is not allowed on the first point. Two neighbouring "
        "points with the same n make a hold. One point is fixed 1/n smoothing. "
        "Frequencies must strictly increase (20-20000 Hz), n is 1-48, gamma is "
        "0.1-10."
    ),
    "dfhrtf.advanced.smoothing_window": (
        "Window shape used by all smoothing (fixed 1/N and variable). 'gaussian' "
        "(default) has the same variance as 'flat', so 1/N means the same amount "
        "of smoothing, but never inverts a ripple's peaks and dips. 'flat' is a "
        "rectangular window; it reproduces output from before the Gaussian "
        "window was added."
    ),
    "dfhrtf.advanced.smoothing_mean_mode": (
        "Window average used by all smoothing (fixed 1/N and variable). 'power' "
        "averages 10^(dB/10) (energy mean, the default); 'db' averages in dB "
        "(geometric mean of linear magnitude, favors nulls); 'cubic' uses REW's "
        "psychoacoustic cubic mean (favors peaks)."
    ),
    "dfhrtf.advanced.hybrid_xover_hz": (
        "Hybrid smoothing: crossover frequency (Hz) between the low/mid regime "
        "(ripple bridged by a weighted spline) and the high-frequency regime "
        "(robust local cubic fit that keeps narrow pinna peaks and notches). "
        "Unrelated to dfhrtf.xover, the LF-extension crossover. 5500-9000."
    ),
    "dfhrtf.advanced.hybrid_xover_width_oct": (
        "Hybrid smoothing: width in octaves of the logistic crossfade around "
        "hybrid_xover_hz. 0.01-0.5."
    ),
    "dfhrtf.advanced.hybrid_tv_weight": (
        "Hybrid smoothing: total-variation denoising weight used to find narrow "
        "low/mid ripple, which the spline then down-weights. 0.05-5."
    ),
    "dfhrtf.advanced.hybrid_s_factor": (
        "Hybrid smoothing: how hard the low/mid spline smooths relative to a "
        "curve's own noise. The spline's smoothness s is chosen per curve (each "
        "ear separately) as s_factor x 479 x sigma^2, where sigma is the RMS "
        "ripple the TV filter removes below hybrid_xover_hz, then limited to "
        "hybrid_s_min..hybrid_s_max. Higher smooths more. 0.5-10."
    ),
    "dfhrtf.advanced.hybrid_s_min": (
        "Hybrid smoothing: lower limit of the per-curve spline smoothness s "
        "(used for clean curves). Must not exceed hybrid_s_max. 0.5-30."
    ),
    "dfhrtf.advanced.hybrid_s_max": (
        "Hybrid smoothing: upper limit of the per-curve spline smoothness s "
        "(used for noisy curves). Must not be below hybrid_s_min. 0.5-30."
    ),
    "dfhrtf.advanced.hybrid_huber_window": (
        "Hybrid smoothing: odd window length, in 1/48-octave bins, of the "
        "high-frequency local cubic fit. 9 is about 0.19 octave; larger tames "
        "peaks above 15 kHz. 5-15."
    ),
    "dfhrtf.advanced.hybrid_huber_delta": (
        "Hybrid smoothing: minimum residual (dB) the high-frequency fit "
        "tolerates before treating a bin as an outlier. Lower rejects spikes "
        "harder; higher approaches plain Savitzky-Golay smoothing. 0.05-0.30."
    ),
    "dfhrtf.advanced.hybrid_huber_iter": (
        "Hybrid smoothing: reweighting iterations of the high-frequency robust "
        "fit. 1-20."
    ),
    "dfhrtf.advanced.hybrid_low_mode": (
        "Hybrid smoothing: what happens below hybrid_xover_hz. 'spline' (the "
        "previous default) is the TV-weighted smoothing spline that bridges narrow "
        "ripple. 'none' leaves the 1/48-octave curve unchanged there. 'huber' "
        "applies the robust high-frequency local cubic fit across the whole "
        "spectrum, so hybrid_xover_hz and its width have no effect. With 'none' "
        "or 'huber' there is no spline, so the s settings are ignored. 'huber' (the "
        "default) suits the reflection gate, which has already removed the rig "
        "ripple the spline exists to bridge. hybrid_xover_hz, its width, "
        "hybrid_tv_weight and the s settings only matter in the other modes."
    ),
    "dfhrtf.advanced.hybrid_top_smoothing": (
        "Hybrid smoothing: top-end regime. Above hybrid_top_start_hz the Hybrid "
        "curve is crossfaded (raised cosine over log-frequency) into the app's "
        "wide 1/hybrid_top_n-octave smoothing of the raw spectrum, and above "
        "hybrid_top_end_hz it is that wide curve. With the defaults this matches "
        "Variable smoothing above 17.5 kHz, where measurements are unreliable and "
        "the Hybrid fit is spiky (worst on steep roll-offs such as ARI and SS2). "
        "Set false for the previous Hybrid output."
    ),
    "dfhrtf.advanced.hybrid_top_start_hz": (
        "Hybrid smoothing: frequency (Hz) where the crossfade into the wide "
        "top-end smoothing starts; below it Hybrid is unchanged. Must be below "
        "hybrid_top_end_hz. 5000-20000."
    ),
    "dfhrtf.advanced.hybrid_top_end_hz": (
        "Hybrid smoothing: frequency (Hz) from which the output is exactly the "
        "wide top-end smoothing. Must be above hybrid_top_start_hz. 5000-20000."
    ),
    "dfhrtf.advanced.hybrid_top_n": (
        "Hybrid smoothing: width of the wide top-end smoothing as an octave "
        "fraction (4 = 1/4 octave, the Variable default above 17.5 kHz). Higher "
        "is lighter. 1-48."
    ),
    "dfhrtf.advanced.reflection_gate": (
        "Reflection gate: remove rig-reflection ripple from the diffuse-field "
        "spectrum before smoothing (per-SOFA diffuse-field outputs only). "
        "Reflections arriving later than reflection_gate_ms show as ripple of "
        "constant period in Hz; the gate removes it by cutting the direction-"
        "averaged autocorrelation beyond that lag. Harmless on simulated data."
    ),
    "dfhrtf.advanced.reflection_gate_ms": (
        "Reflection gate: lag in milliseconds beyond which the autocorrelation "
        "is cut (full pass up to 0.75x, raised-cosine taper to 0 at 1.25x). "
        "Shorter removes more, but starts to touch the head's own response. "
        "0.5-10."
    ),
    "dfhrtf.advanced.reflection_gate_fade_in_start_hz": (
        "Reflection gate: below this frequency (Hz) the gate has no effect; "
        "it fades in over log-frequency up to reflection_gate_fade_in_end_hz. "
        "Must be below fade_in_end_hz. 20-48000."
    ),
    "dfhrtf.advanced.reflection_gate_fade_in_end_hz": (
        "Reflection gate: frequency (Hz) at which the gate reaches full effect. "
        "Must be above fade_in_start_hz and not above fade_out_start_hz. "
        "20-48000."
    ),
    "dfhrtf.advanced.reflection_gate_fade_out_start_hz": (
        "Reflection gate: frequency (Hz) above which the gate fades out again "
        "(band-limited datasets). Must be below fade_out_end_hz and not below "
        "fade_in_end_hz. Values above the Nyquist frequency are allowed. "
        "20-48000."
    ),
    "dfhrtf.advanced.reflection_gate_fade_out_end_hz": (
        "Reflection gate: frequency (Hz) above which the gate has no effect. "
        "Must be above fade_out_start_hz. 20-48000."
    ),

    # averaging
    "averaging.num_points": (
        "Number of log-spaced frequency points onto which all DFHRTF curves "
        "are resampled before averaging."
    ),
    "averaging.outlier_threshold_std": (
        "Outlier rejection threshold in standard deviations above the median "
        "pairwise distance. Curves exceeding median + N×std are removed."
    ),
    "averaging.softdtw_gamma_persofa": (
        "Soft-DTW gamma parameter for per-SOFA L+R barycenter averaging. "
        "Smaller values approach hard-DTW; larger values approach Euclidean "
        "mean."
    ),
    "averaging.softdtw_gamma_global": (
        "Soft-DTW gamma parameter for global multi-file barycenter averaging."
    ),
    "averaging.softdtw_max_iter": (
        "Maximum L-BFGS-B iterations for the Soft-DTW barycenter optimizer."
    ),
    "averaging.softdtw_tol": (
        "Convergence tolerance for the Soft-DTW barycenter optimizer. "
        "Iteration stops when the gradient norm falls below this value."
    ),
    "averaging.geo_arc_y_scale": (
        "Y-axis scale factor applied before arc-length parameterization in the "
        "geometric arc-length blend algorithm. Balances frequency vs. magnitude "
        "contribution to curve distance."
    ),

    # processing
    "processing.max_workers": (
        "Number of chunk subprocesses to run concurrently during SOFA/DFHRTF "
        "batch processing. 0 = auto (half of the machine's CPU cores)."
    ),
    "processing.chunk_size": (
        "Maximum number of files batched into a single subprocess invocation "
        "(via a JSON manifest) to amortize interpreter/import startup cost. "
        "The effective chunk size is clamped down further so at least "
        "max_workers chunks exist whenever there are enough files to fill them."
    ),
}

# Descriptions for intermediate object nodes (groups of settings)
_OBJECT_DESCRIPTIONS: dict[str, str] = {
    "output": "Output path configuration.",
    "sofa": "SOFA mastering stage settings.",
    "sofa.advanced": (
        "Advanced SOFA mastering tunables. Not surfaced in the UI — "
        "edit this file directly."
    ),
    "dfhrtf": "DFHRTF extraction stage settings.",
    "dfhrtf.advanced": (
        "Advanced DFHRTF extraction tunables. Not surfaced in the UI — "
        "edit this file directly."
    ),
    "averaging": (
        "Global averaging pipeline settings. Not surfaced in the UI — "
        "edit this file directly."
    ),
    "processing": (
        "Parallel/chunked batch execution settings. Not surfaced in the UI — "
        "edit this file directly."
    ),
}


# ── Schema builder ────────────────────────────────────────────────────────────

def _profile_schema() -> dict:
    """Hand-written fragment for dfhrtf.advanced.variable_smoothing_profile: a
    list of {freq, n, gamma?} objects (the generic SCHEMA machinery only covers
    lists of scalars). Cross-point rules (strictly increasing freq, no gamma on
    the first point) can't be expressed in draft-07 and are enforced by
    core.config's custom validator."""
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["freq", "n"],
            "properties": {
                "freq": {"type": "number", "minimum": PROFILE_FREQ_RANGE[0],
                         "maximum": PROFILE_FREQ_RANGE[1]},
                "n": {"type": "number", "minimum": PROFILE_N_RANGE[0],
                      "maximum": PROFILE_N_RANGE[1]},
                "gamma": {"type": "number", "minimum": PROFILE_GAMMA_RANGE[0],
                          "maximum": PROFILE_GAMMA_RANGE[1]},
            },
        },
    }


def _spec_to_prop(spec: dict) -> dict:
    """Convert a single SCHEMA spec dict to a JSON Schema property object."""
    if spec.get("custom") == "smoothing_profile":
        return _profile_schema()
    t = spec.get("type")
    choices = spec.get("choices")
    item_type = spec.get("item_type")
    min_val = spec.get("min")
    max_val = spec.get("max")

    prop: dict = {}

    if t is list:
        # Array field (e.g. samplerates)
        prop["type"] = "array"
        if choices is not None:
            prop["items"] = {"enum": choices}
        elif item_type is not None:
            _item_type_map = {int: "integer", float: "number", str: "string", bool: "boolean"}
            prop["items"] = {"type": _item_type_map.get(item_type, "string")}
        prop["uniqueItems"] = True
        prop["minItems"] = 1
    elif t is bool:
        prop["type"] = "boolean"
    elif t is int:
        if choices is not None:
            prop["enum"] = choices
        else:
            prop["type"] = "integer"
            if min_val is not None:
                prop["minimum"] = min_val
            if max_val is not None:
                prop["maximum"] = max_val
    elif t is float:
        if choices is not None:
            prop["enum"] = choices
        else:
            prop["type"] = "number"
            if min_val is not None:
                prop["minimum"] = min_val
            if max_val is not None:
                prop["maximum"] = max_val
    elif t is str:
        if choices is not None:
            prop["enum"] = choices
        else:
            prop["type"] = "string"
    elif isinstance(t, tuple):
        # e.g. (int, float) for hrir_length — use "number" to avoid false
        # positives on values like 512.0 that Python will happily coerce
        prop["type"] = "number"
        if min_val is not None:
            prop["minimum"] = min_val
        if max_val is not None:
            prop["maximum"] = max_val

    return prop


def _ensure_object(props: dict, key: str, obj_path: str) -> dict:
    """Return props[key], creating it as an object node if absent."""
    if key not in props:
        node: dict = {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        }
        desc = _OBJECT_DESCRIPTIONS.get(obj_path)
        if desc:
            node["description"] = desc
        props[key] = node
    return props[key]


def build_schema() -> dict:
    """Build and return the full JSON Schema dict from config.py SCHEMA."""
    root_props: dict = {
        "$schema": {"type": "string"},
        "schema_version": {
            "type": "integer",
            "const": SCHEMA_VERSION,
            "description": (
                "Internal version identifier used by the migration path in "
                "config.py. Do not change manually."
            ),
        },
    }

    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "SOFA Buddy Settings",
        "description": (
            "Factory defaults for SOFA Buddy.  Surfaced settings are managed "
            "by the UI; advanced.* and averaging.* keys must be edited here."
        ),
        "type": "object",
        "additionalProperties": False,
        "properties": root_props,
    }

    for dotted_path, spec in SCHEMA.items():
        segments = dotted_path.split(".")

        # Walk / create intermediate object nodes
        current_props = root_props
        for i, seg in enumerate(segments[:-1]):
            parent_path = ".".join(segments[: i + 1])
            obj = _ensure_object(current_props, seg, parent_path)
            current_props = obj["properties"]

        # Build the leaf property
        leaf_key = segments[-1]
        prop = _spec_to_prop(spec)
        desc = DESCRIPTIONS.get(dotted_path)
        if desc:
            prop["description"] = desc
        current_props[leaf_key] = prop

    return schema


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    schema = build_schema()
    with open(_SCHEMA_OUT, "w", encoding="utf-8") as fh:
        json.dump(schema, fh, indent=2)
        fh.write("\n")  # trailing newline
    print(f"Written: {_SCHEMA_OUT}")


if __name__ == "__main__":
    main()
