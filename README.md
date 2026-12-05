# SOFA Buddy

A desktop GUI for mastering SOFA HRTF files and extracting diffuse-field HRTF (DFHRTF) responses.

**SOFA** (Spatially Oriented Format for Acoustics) is the standard file format for head-related transfer functions (HRTFs) — the acoustic fingerprint of how sound reaches your ears from different directions. A **diffuse-field HRTF (DFHRTF)** is the average spectral response across all measurement directions, solid-angle-weighted to account for uneven spatial sampling; it characterizes the coloration introduced by the head and ears independent of sound direction, and is used for headphone equalization, quality analysis, and comparing HRTFs across measurement labs.

## Screenshots

![Files Tab](SOFABuddy_Tab1_Files_v1.0.0.png)
![SOFA Tab](SOFABuddy_Tab2_SOFA_v1.0.0.png)
![DFHRTF Tab](SOFABuddy_Tab3_DFHRTF_v1.0.0.png)

## Features

- **Two-stage processing pipeline**: SOFA mastering (resample, LF extension, DF equalization, radius normalization, crop/window to target length) → DFHRTF extraction (smoothed magnitude curves and plots)
- **Parallel batch processing**: jobs are grouped into chunks and run concurrently through a bounded worker pool (default: half of CPU cores), with per-file progress and failure reporting; worker subprocesses run at reduced priority so the GUI stays responsive during full-core runs
- **Multiple samplerates** in one run: 44.1 kHz, 48 kHz, 96 kHz
- **Geometry-weighted diffuse-field calculation** using convex-hull solid-angle weights (accounts for hemispherical measurement grids missing lower elevations)
- **Variable smoothing** (default): frequency-dependent smoothing with a Gaussian window (or a flat one, by setting) on a log-frequency axis, defined by an editable list of points: by default 1/2 octave at low frequencies narrowing to 1/12 octave by 6 kHz, held to 14 kHz, then widening to 1/4 octave by 17.5 kHz; fixed 1/3–1/48-octave smoothing uses the same smoother, so wherever the Variable profile is held at 1/12 it is identical to fixed 1/12. Averaging is in power by default, and data above 20 kHz (the measurement's anti-alias roll-off) is left out of every window
- **Hybrid smoothing** (optional): an adaptive smoother that bridges narrow measurement ripple below about 7 kHz while keeping the narrow peaks and notches above it that come from the pinna, and rejects single-bin glitches (see below)
- **Three averaging algorithms** for global and per-SOFA averages: Arithmetic Mean, Geo-Arc-Length, and Soft-DTW barycenter
- **Outlier exclusion** filters anomalous curves before averaging
- **Grid visualization**: inspect measurement grids as 3D scatter plots; export solid-angle weight maps
- **Flexible filename templates** with `{filename}`, `{folder}`, `{samplerate}`, `{eq}`, `{tilt}`, `{smoothing}`, `{LR}`, `{graphtype}`, and `{algo}` variables
- **Config persistence**: all settings auto-save and restore across sessions; Reset Settings returns to factory defaults
- **Default and Custom output folder modes**

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

UI tests additionally require `pytest-qt` (not in `requirements.txt`):

```bash
pip install pytest-qt
```

## Quick Start

1. Launch the app:
   ```bash
   python main.pyw
   ```
2. On the **Files** tab, click **Add Files** or **Add Folder** to load `.sofa` files.
3. Enable **SOFA Outputs** on the SOFA tab and/or **DFHRTF Outputs** on the DFHRTF tab.
4. Choose an Output Folder mode (Default or Custom) at the bottom of the Files tab.
5. Click **Start Processing**.

## The Three Tabs

### Files Tab

The Files tab manages your input files and output destination.

- **File list**: User can drag and drop .sofa files anywhere on the app window, add `.sofa` files individually (**Add Files**) or scan a whole folder (**Add Folder**). Select a file to view its metadata — samplerate, impulse-response length, measurement point count, elevation range, and optionally Max ITD and Grid Radius (computed on demand via their **Calculate** buttons).
- **View Grid**: Opens a 3D scatter plot of the selected file's measurement grid. The window is titled with the source filename so multiple plots stay identifiable. The plot title also shows the grid's elevation range, and dashed rings mark the lowest and highest elevation at open ends of partial grids (full-sphere grids are labelled as such), and the axes are fixed so grids can be compared at a glance.
- **Remove Selected / Clear All**: Remove individual files with the button or by right-clicking the list; **Clear All** empties everything.
- **Output Folder**:
  - **Default** — each source file's outputs land in `sofa_mastered/` and `DFHRTF/` subfolders next to that file. Files spanning multiple folders each get their own per-folder average.
  - **Custom** — all outputs go under a single chosen root folder. Global averaging produces one combined average across all files.

### SOFA Tab

Controls the SOFA mastering stage. Toggle **SOFA Outputs** on to enable.

| Setting | Description |
|---|---|
| Samplerates | Which output samplerates to produce: 44.1k / 48k / 96k |
| Extend LF | Replace the low end of the file's responses (below the crossover) with an ideal or simulated one |
| LF Method | `sofa.lf_mode`: **Per-direction** (default) or **Single curve** (see below) |
| Auto Crossover | `sofa.xover_auto` (default on): Per-direction only; pick the crossover for each file from its dataset |
| Crossover Hz | Per-direction (when Auto is off): `sofa.xover_per_direction`, default 300 Hz, range 250–600 Hz. Single curve: `sofa.xover`, default 1000 Hz, range 500–1200 Hz |
| Un-EQ'd | Include unequalized SOFA output variants |
| DF-EQ'd | Include diffuse-field-equalized output variants. The equalisation stops at 20 kHz (or 0.9 x the source's Nyquist frequency if lower), fades out above it, and never boosts by more than 18 dB, so the nearly empty top band of band-limited measurements (ARI, SS2) is not filled with noise |
| Normalize Grid Radius | Harmonize all HRIRs to a target measurement distance |
| Distance (m) | Target radius in metres (default 1.5 m) |
| Balance ILDs | Estimate diffuse-field inter-aural level difference and correct it with a symmetric split-level gain when it exceeds the threshold |
| ILD Threshold (dB) | Correction trigger threshold (default 1.2 dB) |
| HRIR Length | Output impulse-response length in samples. **Auto** (default) keeps the response about 10.7 ms long: 512 samples at 44.1/48 kHz, 1024 at 96 kHz; the slider is greyed and shows the length for each ticked samplerate. **Manual** uses the slider (128-1024, default 256) for every samplerate; lengths under about 8 ms (384 samples at 44.1/48 kHz, 768 at 96 kHz) measurably change the response. A longer output has no latency cost, because the arrival stays at the same sample. |
| SOFA Naming | Filename template for output `.sofa` files |

**LF extension methods.** `Single curve` is the original method: one fixed reference curve is blended into every direction below `sofa.xover`, and the file's data is altered up to twice that frequency (2 kHz at the default). `Per-direction` gives each direction and ear the low-frequency response of a simulated head and torso for that direction (the nearest of 440 simulated directions), time-aligned to the file and level-matched to it separately for each ear. This keeps the left/right level differences and the arrival-time differences between the ears that the single curve flattens. The file's own data is untouched from about 1.4 times the crossover upward. The simulated responses ship in `data/lf_donor.npz` (low-frequency response only, below 3 kHz) and are rebuilt with `tools/build_lf_donor.py`.

With **Auto Crossover** on, Per-direction picks the crossover for each file: a stored value for known measured datasets (`data/lf_datasets.json`), or 300 Hz for any other file. HUTUBS, FABIAN (measured) and RIEC, whose authors already extended or compensated the low end, and simulated files, and files that are not free-field HRIR sets (for example room responses), are left alone, with a line in the log saying so. With Auto off, the Crossover Hz slider is used. The mastering log states which rule chose the crossover.

| Dataset | Auto crossover |
|---|---|
| ARI-A, ARI-B, ARI-C | 400 Hz |
| BILI | 350 Hz |
| SONICOM, COAT, LISTEN, SS2 | 250 Hz |
| HUTUBS, FABIAN (measured), RIEC | skipped |
| Simulated files | skipped |
| Any other file | 300 Hz |

### DFHRTF Tab

Controls DFHRTF extraction and averaging. Toggle **DFHRTF Outputs** on to enable. When SOFA Outputs are also enabled the mastered SOFAs are used as the source (files whose mastering failed are skipped, never silently analyzed raw); otherwise the raw imported files are used. DFHRTF uses the mastered files this batch wrote: the un-EQ'd output at the lowest ticked samplerate (the DF-EQ'd one only if no un-EQ'd output was made).

**Text Outputs**

| Setting | Description |
|---|---|
| Per SOFA L/R DFHRTFs | Separate left-ear and right-ear DFHRTF magnitude text files per source SOFA |
| Per SOFA Avg DFHRTFs | Averaged L+R DFHRTF magnitude text file per source SOFA |
| Avg Algo | Algorithm for the per-SOFA L+R average |
| Text filename | Filename template for text output files |
| Delimiter | Tab, Comma, Semicolon, or Space |
| Extension | `txt` or `csv` |

**Graph Outputs**

| Setting | Description |
|---|---|
| DFHRTF Graphs | Diffuse-field response plots (L and R overlayed) |
| Stereo Graphs | ±30° frontal-plane plots (left-ear left channel, right-ear right channel) |
| Weighted Grid | Solid-angle weight map of the measurement grid |
| Scope | **Per Folder**: one representative plot per source folder; **All Files**: one plot per SOFA file |
| Graph filename | Filename template for graph output files |
| Extension | `png` or `jpg` |

**Refinement**

| Setting | Description |
|---|---|
| Smoothing | **Variable** (default): frequency-dependent smoothing — a window 1/2 octave wide at low frequencies easing to 1/12 octave in the mids, then heavier again to 1/4 octave in the top octave (see below); **Hybrid**: adaptive smoothing that keeps real narrow pinna peaks and notches above about 7 kHz (see below); or a fixed 1/N-octave window: 1/3, 1/6, 1/12, 1/24, or 1/48. Variable and fixed smoothing use the same method (see below) |
| Tilt dB/Oct | Spectral tilt centered at 1 kHz (range −2 to +1 dB/oct) |
| Extend LF | Linearize sub-crossover frequency response |
| Crossover Hz | Transition frequency for LF extension (default 1000 Hz) |

Every smoothing mode (including the ±30° stereo graph) uses one smoother: a window of nominal width 1/N octave on a log-frequency axis, integrated exactly between FFT bins, so each octave inside the window counts equally. `dfhrtf.advanced.smoothing_window` picks the window shape: `gaussian` (default) or `flat` (rectangular). Both have the same variance, so 1/N means the same amount of smoothing in either; the Gaussian never inverts the peaks and dips of a ripple (a flat window does for ripple periods between half and one window width). Set `flat` to reproduce output from before the Gaussian was added. Only data up to 20 kHz is used; a window that reaches 20 kHz is cut there and renormalised, so the roll-off above 20 kHz never bleeds into the top of the band.

Variable smoothing's width is a list of points in `user_settings.json`, `dfhrtf.advanced.variable_smoothing_profile`. Each point is `{"freq": Hz, "n": N}` (window 1/N octave wide) with an optional `"gamma"`. Below the first point the width is held at the first point's, above the last point at the last point's; between two points the width is interpolated over log-frequency, warped by t^gamma (1.0 = linear, below 1 moves the transition toward the earlier point, above 1 toward the later one). `gamma` belongs to the point a ramp arrives at, so it is not allowed on the first point. Two neighbouring points with the same `n` make a hold, and a single point is fixed 1/N. Frequencies must strictly increase (20–20000 Hz), `n` is 1–48, `gamma` 0.1–10. The default is a starting point:

```json
"variable_smoothing_profile": [
  {"freq": 350,   "n": 2},
  {"freq": 6000,  "n": 12, "gamma": 0.88},
  {"freq": 14000, "n": 12},
  {"freq": 17500, "n": 4,  "gamma": 1.6}
]
```

That is 1/2 octave at/below 350 Hz easing to 1/12 octave by 6 kHz, held until 14 kHz, then heavier smoothing up to 1/4 octave at 17.5 kHz and above, which tames the unreliable top-octave detail. Settings from older versions are converted automatically on first launch (you get a one-time message). `dfhrtf.advanced.smoothing_mean_mode` sets how values inside a window are averaged for all modes: `power` (default, mean of 10^(dB/10)), `db` (mean of dB, favours nulls) or `cubic` (REW-style, favours peaks).

**Hybrid smoothing** is meant for 1/48-octave DFHRTF curves. The raw spectrum is first smoothed to the 1/48-octave grid (using `smoothing_window` and `smoothing_mean_mode` as above), then two regimes are applied and joined by a logistic crossfade in log-frequency:

- below the crossover (6000 Hz by default), narrow dips are treated as measurement artefacts (rig reflections, concha jitter): a smoothing spline bridges them, with weights reduced wherever a total-variation denoiser sees ripple;
- above it, narrow peaks and deep notches are real pinna cues: a Huber-reweighted local cubic fit (9 bins, about 0.19 octave) throws out 1-2 bin spikes such as the 14.69 kHz glitch in some HUTUBS files, while multi-bin notches and peaks keep their depth. A notch narrower than about 3 bins is treated as a glitch.

Nine JSON-only settings tune it, all under `dfhrtf.advanced`: `hybrid_xover_hz` (6000, range 5500–9000; unrelated to the LF-extension crossover `dfhrtf.xover`), `hybrid_xover_width_oct` (0.20), `hybrid_tv_weight` (0.60), `hybrid_s_factor` (3.0, range 0.5–10), `hybrid_s_min` (2.5) and `hybrid_s_max` (12.0) (both 0.5–30, min must not exceed max; see below), `hybrid_huber_window` (9; odd, 5–15), `hybrid_huber_delta` (0.12 dB, range 0.05–0.30: lower rejects spikes harder, higher approaches plain Savitzky-Golay smoothing) and `hybrid_huber_iter` (6). Notes: spectral tilt and LF extension are applied after smoothing, as in every mode; and the spline weight boost above the crossover follows `hybrid_xover_hz` (the original algorithm hard-coded 7500 Hz, so with the default 6000 Hz the boost starts earlier than in the version it was first validated on (7500 Hz); because the spline's budget is shared across the curve, this moves the result by up to about 0.3 dB in places).

**Low/mid regime mode.** A tenth JSON-only setting, `dfhrtf.advanced.hybrid_low_mode`, chooses what happens below the crossover: `"huber"` (the default), `"spline"` (the previous default, described above) or `"none"`. The spline exists to bridge rig-reflection ripple, but the reflection gate (on by default) already removes that ripple before smoothing; with nothing left to bridge, the spline can spend its whole-curve budget on real structure instead and deform the concha peak around 4-5 kHz, which is why `"huber"` is the default. Set `"spline"` to get the previous behaviour:

- `"spline"`: the behaviour described above. Pick it with the gate off, or when you want ripple bridged on a measurement the gate did not fully clean.
- `"none"`: below the crossover the curve is just the 1/48-octave smoothed spectrum, untouched (the crossfade still blends into the robust fit above). Pick it to see exactly what the measurement says in the low and mid range, and still get the HF glitch rejection.
- `"huber"`: the robust local cubic fit is used across the whole spectrum, so broad peaks keep their height (within about 0.03 dB on the files tried) while 1-2 bin glitches are rejected at every frequency; `hybrid_xover_hz` and `hybrid_xover_width_oct` then have no effect. Pick it when you want one consistent smoother with no whole-curve budget.

`hybrid_xover_hz`, `hybrid_xover_width_oct`, `hybrid_tv_weight` and the `hybrid_s_*` settings only matter in the other modes (in `"huber"` the crossover has no effect; with `"none"` or `"huber"` there is no spline, so the TV weight and `s` settings are ignored), no `s` is chosen or printed (the log says `-> Hybrid low/mid: huber (no spline s)`), and the graph subtitle reads `Hybrid (HF only)` or `Hybrid (robust, full range)`. Filenames and `{smoothing}` still say `Hybrid`. CLI: `--hybrid-low-mode`.

**Top-end smoothing.** Above about 17.5 kHz the measurements are unreliable, and the light Hybrid fit is spiky there, worst on datasets with a steep roll-off (ARI, SS2). So Hybrid crossfades into heavy smoothing at the top: from `hybrid_top_start_hz` (14000) up to `hybrid_top_end_hz` (17500) the curve moves, with a raised-cosine weight over log-frequency, from the Hybrid result to the 1/`hybrid_top_n`-octave smoothing of the raw spectrum (`hybrid_top_n` 4, so 1/4 octave; same window and averaging as the first stage), and above the end frequency it is exactly that smoothing. With the defaults this is the same curve Variable smoothing gives above 17.5 kHz. Everything below the start frequency is unchanged. Four JSON-only settings under `dfhrtf.advanced`: `hybrid_top_smoothing` (true; set false to get the previous Hybrid output), `hybrid_top_start_hz` and `hybrid_top_end_hz` (14000 and 17500, each 5000–20000, start must be below end), `hybrid_top_n` (4, range 1–48). CLI: `--hybrid-top-smoothing` / `--no-hybrid-top-smoothing`, `--hybrid-top-start-hz`, `--hybrid-top-end-hz`, `--hybrid-top-n`. Note that wide power-mean smoothing lifts the top of a steep roll-off (on ARI and SS2 files the curve at 20 kHz ends up 15-25 dB above the raw data, exactly as in Variable mode); with `smoothing_mean_mode` set to `"db"` the wide curve follows the roll-off much more closely.

How hard the low/mid spline smooths (its smoothness `s`) is chosen separately for every curve, so the left and right ears, which on measured datasets can differ a lot, each get their own value. The spline's `s` is a budget for the whole curve: a noisy measurement (the ARI datasets, for example) spends a fixed budget on broad noise and keeps its narrow ripple, while a budget big enough for those over-smooths clean curves (HUTUBS, COAT) and erases real detail such as small shoulders. So the app measures each curve's noise (the RMS of the ripple the total-variation denoiser removes below the crossover, `sigma`) and sets `s = hybrid_s_factor x 479 x sigma^2`, limited to between `hybrid_s_min` and `hybrid_s_max`: clean curves get about 2.5, noisy ones up to 12. Raise `hybrid_s_factor` to smooth more everywhere, or set `hybrid_s_min` equal to `hybrid_s_max` to force one fixed `s`. The values used are printed in the job log (`-> Hybrid s: L 9.4, R 9.0`) and shown in the graph subtitle (`Smoothing: Hybrid (s L 9.4, R 9.0)`) of the diffuse-field and ±30° stereo graphs; averaged graphs, built from many already-smoothed curves, just say `Hybrid`.

**Reflection gate** runs on the per-SOFA diffuse-field curve before any smoothing, and is on by default. Measured HRTF datasets contain reflections off the measurement rig that arrive more than about 1.6 ms after the direct sound. Averaged over all directions they show up as a regular ripple in the diffuse-field spectrum, with the same spacing in Hz all the way up. The gate removes that ripple while leaving the smooth head and pinna response alone: on simulated data with no rig it changes the curve by only about 0.01-0.02 dB with fixed or Variable smoothing, far less than smoothing does, so leaving it on is harmless there; with Hybrid smoothing the difference can reach about 0.1 dB RMS, because the gate changes the noise estimate Hybrid uses to pick each curve's smoothness. It does not touch the ±30° stereo graph or the weighted-grid graph. Six JSON-only settings under `dfhrtf.advanced`: `reflection_gate` (true; set false to turn it off, e.g. to reproduce output from older versions), `reflection_gate_ms` (1.6, range 0.5–10: the gate length; shorter removes more but starts to touch the head's own response), and four fade frequencies, `reflection_gate_fade_in_start_hz` (400) and `reflection_gate_fade_in_end_hz` (600), `reflection_gate_fade_out_start_hz` (16000) and `reflection_gate_fade_out_end_hz` (18000). The gate has no effect below the first and above the last, and fades in and out smoothly over log-frequency between each pair, because it misbehaves below about 500 Hz on some datasets and above about 16 kHz on band-limited ones. Each start must be below its end, and the fade-in must finish before the fade-out starts; otherwise the app warns and reverts all four to the defaults. The CLI equivalents are `--reflection-gate` / `--no-reflection-gate`, `--reflection-gate-ms` and `--reflection-gate-fade-in-start-hz` and so on. The diffuse-field graph subtitle ends with `Gate 1.6 ms`; the script also prints `-> Reflection gate: 1.6 ms`, but the app runs its chunks quietly, so you only see that line when running `generate_dfhrtf.py` directly or in the on-disk log of a chunk that failed.

**Measurement-rig correction profiles** (SOFA mastering, both on by default; they only ever act on files that match a shipped profile, and any other file is left untouched. Set either key to false in the settings file to turn it off, or pass `--no-rig-correction` / `--no-hutubs-14k7-repair` to `generate_sofa.py`) remove ripple that the measurement rig itself put into some measured datasets, before anything else in mastering happens. Two JSON-only settings under `sofa.advanced`:
- `rig_correction` (true): applies the shipped correction profile of the file's dataset. Covered datasets are ARI measured (both the "HRTF B" and "HRTF C" databases; B has an early and a late measurement era, each with its own profile), HUTUBS measured and FABIAN measured. A profile is a small per-loudspeaker, per-ear gain curve (roughly 0.5-5 kHz; HUTUBS from about 1.1 kHz) that is removed with a minimum-phase filter, so timing and ITDs do not move. It takes out ripple common to the whole dataset; leftover per-subject ripple is for the Hybrid smoother and the reflection gate.
- `hutubs_14k7_repair` (true): repairs the narrow defect near 14.7 kHz that every HUTUBS-measured file has, with a per-subject strength from a shipped model. It works with or without `rig_correction` and only touches HUTUBS-measured files.

A profile is applied only when the file matches exactly one profile on everything at once: the same sampling rate, every direction of the file (azimuth and elevation to 0.1 degree, in any row order) present in the profile, the subject code (`NH0214`, `pp094`, `HATO010`) in the profile's subject list, and the dataset's own metadata (for example the ARI Title, or "acoustically measured" for FABIAN). The subject code is read from the file's metadata, so renaming a file does not matter; if the file name carries a different code, the file is not trusted. Simulated sets (HUTUBS-sim, FABIAN-sim), other datasets and subjects not in the lists are left untouched, and the script prints one line saying so (`[Rig] ... nothing applied, <reason>`; the app runs its chunks quietly, so you only see it when running `generate_sofa.py` directly or in the on-disk log of a chunk that failed). A file whose History already says "rig-artefact correction" is not corrected again: nothing at all is applied to it. Corrections are done in memory on the impulse responses at the file's own sampling rate, before resampling, alignment or LF extension; source files are never modified, and every mastered file whose impulse responses were corrected gets a note appended to its History attribute (existing History is kept), for example `SOFA Buddy rig-artefact correction: profile HUTUBS-meas; 14.7 kHz repair`, which is what stops a re-mastered output from being corrected a second time. Files that were not corrected, or mastered with both options off, carry no note. Corrected impulse responses are 512 samples long. The extra cost is about 0.05-0.7 s per input file (3-5% of a typical mastering run).

Mind the output length (`sofa.hrir_length_mode` "Auto" by default, which gives 512 samples at 44.1/48 kHz and 1024 at 96 kHz; "Manual" uses `sofa.hrir_length`, default 256): mastering cuts the output to it. With the default LF extension on, the correction below the LF crossover (about 1 kHz) is replaced by the extension anyway and the cut changes the 1.1-5 kHz correction by only about 0.03 dB RMS on ARI-C and 0.01 dB on HUTUBS, so 256 would be fine for that alone. With LF extension off, a 256 cut undoes roughly a quarter of the ARI correction at 600-1100 Hz and half of it at 200-600 Hz; Auto avoids this. The HUTUBS and 1.1-5 kHz corrections are not affected.

**HRIR reflection gate** (SOFA mastering, optional, **off by default**, for **measured files only**). One JSON-only setting under `sofa.advanced`: `hrir_reflection_gate` (false; set true to turn it on, or pass `--hrir-reflection-gate` to `generate_sofa.py`). Measured sets contain reflections off the measurement rig that arrive well after the direct sound; the DFHRTF reflection gate cleans their effect on the diffuse-field curve only, while this step cleans the individual impulse responses in the mastered SOFA. Each impulse response is cut a short time after its own first arrival (1.6 ms from 2 kHz up, 2.2 ms at 1.2 kHz, 3.0 ms at 640 Hz and below), faded in above about 450 Hz and out between 5 and 6.5 kHz, so the gate only acts between about 450 Hz and 6.5 kHz; the far ear gets a longer gate (up to 2.4 ms). The correction the gate makes is never cut off abruptly: each impulse response is extended with 10 ms of silence while it is gated so the correction's own ringing has room, and the correction is faded in smoothly around the impulse response's own arrival and faded out smoothly over the second half of the extra 10 ms. On the real files tried (ARI-A/B/C/D, SS2, HUTUBS- and FABIAN-measured) this keeps the diffuse-field curve of the gated file within about 0.002 dB of the original above 8 kHz, even in the nearly empty top octave of ARI and SS2 files, and within about 0.04 dB below 300 Hz. The mastered file has exactly the length your settings ask for (the HRIR length setting, Auto by default), with or without rig correction: only the in-memory step in between is 10 ms longer, and mastering pads or crops every file to its processing length and then to the HRIR length. If the processing length is set so short that this crop lands inside the gate's correction (for example `processing_length` 512 with a 96 kHz output), the last millisecond before the crop is faded and the script says so; raise `processing_length` to get the gate's full effect. Each ear's arrival time is held to within half a sample by a safety check, which lengthens the gate, or leaves an impulse response alone, if cutting it would shift its onset by more than that or remove more than 10% of its energy; the script prints how many that happened to (`[Gate] ...`). It runs on the measured impulses after rig correction (if on) and before resampling, LF extension and ILD balancing. It takes roughly 7 s for an ARI file (3,100 impulse responses), 2 s for a HUTUBS file and about a minute for a FABIAN file; very long impulse responses (SADIE-II, 16,384 samples) are much slower, around 10 s per 100.

Two things the gate does not guarantee. First, later mastering steps still react to what it changed in the 450 Hz-6.5 kHz band: with LF extension on (the default), the bass is rebuilt from the 450-1000 Hz band, which the gate does change, so the bass of the mastered file changes too (a median of about 0.1 dB on an ARI file), and with DFEQ on the equalising filter follows the gated diffuse field. Second, because of that, in the mastered file the weak far-ear impulse responses, whose two largest peaks are often nearly equal, can change which peak is the largest or where the 10% onset sits (with LF extension on, the few straight-down directions of HUTUBS-measured files, at elevation -80 and -90 degrees, change the most: the extension amplifies the gate's change at 450-1000 Hz there), and in a handful of directions per file (1 to 7 of 1,550 on ARI files) the ITD estimated from the interaural cross-correlation jumps, because that cross-correlation has two almost equal peaks there. With LF extension and DFEQ both off, and at the file's own sampling rate, the 10% onsets stay within half a sample.

The catch, in plain words: the gate cannot tell a rig reflection from a real reflection off the listener's own shoulders and torso. On measurements that include a torso it therefore also removes a little real energy at the far ear, a few tenths of a dB at 0.6-2.5 kHz (worst single points up to about 2.5 dB on FABIAN-like data). Do not use it on simulated files (HUTUBS-sim, FABIAN-sim and the like): they have no rig reflections to remove, and for them it only does harm. A mastered file gets a note appended to its History attribute (`SOFA Buddy HRIR reflection gate: ...`), and a file that already has it is not gated again.

**Post Processing — global averaging**

| Setting | Description |
|---|---|
| Average All Ls/Rs | Compute a global average across all Per SOFA L/R outputs (requires Per SOFA L/R to be on) |
| Algo | Averaging algorithm (see below) |
| Exclude Outliers | Filter curves more than 1 std deviation above the median pairwise distance |

## Output Layout

With **Default** output mode and the default naming templates:

```
<source folder>/
├── sofa_mastered/
│   └── <name> <samplerate> <eq>.sofa
└── DFHRTF/
    ├── <name> L.txt
    ├── <name> R.txt
    ├── df <name>.png
    ├── stereo <name>.png
    ├── weighted <name>.png
    └── <folder> avg L.txt / <folder> avg R.txt    ← global average for this folder
```

With **Custom** output mode the same structure lands under the chosen root and one global average spans all files.

## Filename Template Variables

All filename fields support substitution variables enclosed in `{` `}`:

| Variable | Expands to | Available in |
|---|---|---|
| `{filename}` | Source SOFA filename (no extension) | SOFA naming, DFHRTF text, DFHRTF graphs, per-SOFA average |
| `{folder}` | Source file's parent folder name | SOFA naming, DFHRTF text, DFHRTF graphs, per-SOFA average, global average |
| `{samplerate}` | Output samplerate (e.g. `48000`) | SOFA naming, DFHRTF text, per-SOFA average (global average: `all`) |
| `{eq}` | EQ variant: `uneq` or `dfeq` | SOFA naming only |
| `{tilt}` | Spectral tilt value in dB/oct (e.g. `0.0`, `-0.5`) | DFHRTF text, DFHRTF graphs (not the weighted grid plot), per-SOFA average, global average |
| `{smoothing}` | Smoothing setting with `/` replaced by `-`: `Variable`, `Hybrid`, `1-3`, `1-6`, `1-12`, `1-24` or `1-48` | DFHRTF text, DFHRTF graphs (not the weighted grid plot), per-SOFA average, global average |
| `{LR}` | Channel: `L` or `R`; `Avg` for the per-SOFA average | DFHRTF text, per-SOFA average, global-average text |
| `{graphtype}` | Plot type: `df`, `stereo`, or `weighted` | DFHRTF graphs, global-average graph |
| `{algo}` | Short algorithm name: `arithmean`, `geoarc`, `softdtw` | Global-average text files only |

`{smoothing}` and `{tilt}` are dropped (with one adjacent separator) from the weighted grid plot name, since neither applies to grid weighting; the default template gives `weighted <filename>.png`.

The average outputs have their own templates, set only in `user_settings.json` for now (no field in the app yet): `dfhrtf.per_sofa_avg_filename` (default `{filename} avg LR`; `{algo}` is dropped), `dfhrtf.avg_filename` (default `{folder} avg {LR}`, one file per ear) and `dfhrtf.avg_graph_filename` (default `{folder} avg`).

`{folder}` is especially useful in multi-folder batches: each output file is stamped with the name of its source folder, keeping files from different subjects or sessions distinct even when collected into a shared output directory.

## Averaging Algorithms

Three algorithms are available for both **global averages** (Post Processing) and **per-SOFA L+R averages**:

**Arithmetic Mean** — Point-by-point mean on the normalized log-frequency grid. Fast and straightforward; works well when curves are closely clustered.

**Geo-Arc-Length** — Iterative parametric blend that minimizes geometric arc-length error between the candidate average and each input curve. Better at preserving peaks and dips than a straight mean when curves vary in shape.

**Soft-DTW Barycenter** — L-BFGS-B optimization minimizing soft dynamic-time-warping loss (via `tslearn`). Most robust when curves differ in spectral shape or magnitude; slowest of the three.

**Outlier Exclusion** — Before averaging, curves beyond `median + N × std` of pairwise distances are discarded. The threshold `N`, DTW gamma, and other averaging tunables can be adjusted in `user_settings.json` under the `averaging` key.

## Grid Visualization

**View Grid** (Files tab) opens a 3D scatter plot of the measurement grid for the selected SOFA file, with the window title set to the source filename. The plot title shows the grid's elevation range (tagged "full sphere" when both poles are covered), dashed rings mark the open ends of partial grids, and the axes are fixed so grids can be compared at a glance.

![Grid viewer](GridViewer_V3.png)

**Weighted Grid** (DFHRTF tab) saves a plot of the solid-angle-weighted grid used in the DFHRTF calculation — node color encodes each node's relative solid-angle weight (weight x node count, so 1 = the mean) on a fixed 0 to 2 color range, so grids can be compared side by side. The colorbar marks the grid's lowest and highest weight (or "all = 1" for a uniform grid). Nodes left out of the DFHRTF calculation (off-radius or duplicate positions) are drawn grey. The title gives the radius, node count, elevation range and Full/Partial Sphere, with a second line summarising the weights; dashed boundary rings mark the open ends of partial grids. Use **Per Folder** scope for one representative plot per source folder, or **All Files** for a plot per SOFA file.

![Measurement grid (raw)](plot_grid_raw_v2.png)
![Measurement grid (weighted)](plot_grid_weighted_v2.png)

## Settings and Persistence

Settings are automatically saved to `user_settings.json` whenever you start processing or close the app. The next session restores all tab state from this file. **Imported file paths are never saved.**

| Platform | Location |
|---|---|
| Windows | `%LOCALAPPDATA%\SOFA Buddy\user_settings.json` |
| Linux | `~/.config/SOFA Buddy/user_settings.json` |
| macOS | `~/Library/Preferences/SOFA Buddy/user_settings.json` |

**Reset Settings** (main window toolbar) deletes `user_settings.json` and restores factory defaults.

Advanced tunables not exposed in the UI can be edited directly in `user_settings.json`. Keys live under `sofa.advanced`, `dfhrtf.advanced`, `averaging`, and `processing`. The app validates and sanitizes all JSON edits on load — out-of-range values are clamped and invalid choices are reverted to defaults with a warning in the console.

Parallel execution is tuned under the `processing` key: `max_workers` (default `0` = auto, half of CPU cores) sets the concurrent worker-pool size, and `chunk_size` (default `16`) sets how many files each worker subprocess handles per batch.

## Running Tests

```bash
pytest tests/                   # all tests (requires pytest-qt for UI tests)
pytest tests/test_config.py     # config tests only — no Qt dependency
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
