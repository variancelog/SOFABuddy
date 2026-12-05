## Unreleased

### Changed
- **HRIR length is now Auto by default** (`sofa.hrir_length_mode`, "Auto" or "Manual"). The length a response needs is set by time (about 10.7 ms), not samples, so Auto gives 512 samples at 44.1/48 kHz and 1024 at 96 kHz; the fixed 256 was too short at 48 kHz and far too short at 96 kHz (single directions up to about 13 dB off at 200-2000 Hz). Longer outputs add no latency, because the arrival stays at the same sample. In the SOFA tab a dropdown next to the Samples slider picks the mode; in Auto the slider is greyed and shows the length for each ticked samplerate. Existing users with the default 256 now get longer outputs; users who had changed the length keep it as Manual (settings schema version 3). Mind the larger files.
- DFHRTF graphs (diffuse-field and stereo) are now 1800x1080 px (was 1500x900) and the right-ear line is solid instead of dashed.
- Per-direction LF extension: the Auto crossover for ARI-B and ARI-C rises from 315 to 400 Hz (the same as ARI-A). At 315 Hz the join sat on the edge of these files' 150-300 Hz bump and the dip after it; at 400 Hz that dip shrinks from about 1.5 to 0.6 dB and the level jump across the join falls by about 40%. 500 Hz was not chosen: it smooths the band out further but hands more of the listener's own 400-500 Hz detail to the simulated head (see `plans/` s16/s17 experiments).
- The window title is now just "SOFA Buddy", without the version number.
- The weighted grid plot filename no longer includes `{smoothing}` or `{tilt}`, which do not apply to grid weighting (default template gives `weighted <filename>.png`).

### Added
- **Reflection gate** for the DFHRTF diffuse-field curve, on by default. Measured HRTF sets contain rig reflections that arrive more than about 1.6 ms after the direct sound; in the direction-averaged spectrum they show up as ripple with a constant period in Hz. The gate removes it by cutting the direction-averaged autocorrelation beyond the gate length (a 1.6 ms gate with a short taper) before smoothing. On rig-free simulated data it changes the curve by about 0.01-0.02 dB with fixed or Variable smoothing, far less than smoothing does; with Hybrid smoothing it can reach about 0.1 dB RMS, because the gate changes the noise estimate Hybrid uses to choose each curve's smoothness.
  - Six JSON-only settings under `dfhrtf.advanced`: `reflection_gate` (true), `reflection_gate_ms` (1.6, range 0.5-10) and the four fade frequencies `reflection_gate_fade_in_start_hz` / `_fade_in_end_hz` (400 / 600) and `reflection_gate_fade_out_start_hz` / `_fade_out_end_hz` (16000 / 18000); CLI `--reflection-gate` / `--no-reflection-gate`, `--reflection-gate-ms` and `--reflection-gate-fade-*`. The effect is faded in and out over log-frequency because the gate misbehaves below about 500 Hz on some datasets and above about 16 kHz on band-limited ones.
  - Applies to the per-SOFA diffuse-field outputs only (not the ±30° stereo graph or the weighted-grid graph). The diffuse-field graph subtitle ends with `Gate 1.6 ms` (the script also prints `-> Reflection gate: 1.6 ms`, visible only when running it directly, since the app runs chunks quietly). Existing user settings files pick the gate up automatically (it is on); set `reflection_gate` to false to reproduce older output.

- **Hybrid top-end smoothing**, on by default: above about 17.5 kHz Hybrid is now as smooth as Variable mode. The Hybrid curve is crossfaded (raised cosine over log-frequency) from `hybrid_top_start_hz` (14000) to `hybrid_top_end_hz` (17500) into the 1/`hybrid_top_n`-octave smoothing (4, so 1/4 octave) of the raw spectrum, using the same window and averaging as Hybrid's first stage; above the end frequency the output is exactly that smoothing, which with the defaults equals Variable's top end. The light Hybrid fit was spiky there (worst on steep roll-offs such as ARI and SS2) because it is fitted against padded edge values and passes raw data through. Below 14 kHz the output is bit-identical to before. Four JSON-only settings under `dfhrtf.advanced`: `hybrid_top_smoothing` (true; false restores the previous Hybrid output), `hybrid_top_start_hz`, `hybrid_top_end_hz` (5000-20000, start below end) and `hybrid_top_n` (1-48); CLI `--hybrid-top-smoothing` / `--no-hybrid-top-smoothing`, `--hybrid-top-start-hz`, `--hybrid-top-end-hz`, `--hybrid-top-n`. The ±30° stereo graph uses the same smoother and gets the same change. Like Variable, the wide power-mean smoothing lifts the top of a steep roll-off (ARI, SS2) well above the raw data.

- **Hybrid low/mid regime mode**, a tenth JSON-only Hybrid setting, `dfhrtf.advanced.hybrid_low_mode` (CLI `--hybrid-low-mode`): `"huber"` (default: the robust local cubic fit across the whole spectrum; the crossover then has no effect), `"spline"` (the previous behaviour, set it to get that output back), `"none"` (below the crossover the 1/48-octave curve is left as is). With the reflection gate on, the spline has no rig ripple left to bridge and deforms the concha peak around 4-5 kHz, which is why `"huber"` is the default. `hybrid_xover_hz`, its width, `hybrid_tv_weight` and the `hybrid_s_*` settings only matter in the other modes. In `"huber"` and `"none"` the TV denoise and spline are skipped, no spline `s` exists (the `s` settings are ignored, the log prints `-> Hybrid low/mid: huber (no spline s)`), and graph subtitles read `Hybrid (robust, full range)` or `Hybrid (HF only)`.

- **Measurement-rig correction profiles for SOFA mastering**, two JSON-only options under `sofa.advanced`, both on by default (CLI `--rig-correction` / `--no-rig-correction`, `--hutubs-14k7-repair` / `--no-hutubs-14k7-repair` on `generate_sofa.py`). They only ever act on files that match a shipped profile; any other file is left untouched. Measured overhead is about 3-5% of mastering time. Set either key to false in the settings file to turn it off (e.g. to reproduce older output).
  - `rig_correction` removes the per-loudspeaker rig-reflection ripple (about 0.5-5 kHz) common to a dataset, using shipped profiles for ARI-C, ARI-B (early and late eras), HUTUBS measured and FABIAN measured (`data/rig_profiles/`, about 340 KB, built by `tools/build_rig_profiles.py`). The correction is a magnitude-only minimum-phase filter per elevation ring and ear, applied to the impulse responses in memory right after reading, before resampling, alignment or LF extension; source files are never modified.
  - `hutubs_14k7_repair` repairs the 14.7 kHz defect present in every HUTUBS-measured file, with or without `rig_correction`.
  - A profile is applied only if sampling rate, every direction (by value, not row order), subject code and dataset metadata match exactly one profile. Anything else, including simulated sets, is left untouched, with one `[Rig]` line printed by the script (visible when running `generate_sofa.py` directly or in the on-disk log of a failed chunk; the app runs chunks quietly).
  - Corrected outputs get a marker appended to their History attribute (e.g. `SOFA Buddy rig-artefact correction: profile ARI-C`, plus `; 14.7 kHz repair` when that ran), and any file already carrying "rig-artefact correction" in its History gets nothing applied, so re-mastering an output cannot correct it twice. Files that were not corrected are written exactly as before.
  - Corrected responses are 512 samples long; with LF extension off, `hrir_length` 512 keeps the sub-1.1 kHz part of the ARI correction (see README).
- **HRIR reflection gate for SOFA mastering**, optional and off by default, for measured files only. One JSON-only setting, `sofa.advanced.hrir_reflection_gate` (false; CLI `--hrir-reflection-gate` / `--no-hrir-reflection-gate` on `generate_sofa.py`). Each impulse response is windowed after its own onset (gate 1.6 ms from 2 kHz up, 2.2 ms at 1.2 kHz, 3.0 ms at 640 Hz and below; fade-in 450-700 Hz, fade-out 5.0-6.5 kHz; the 1.6 ms part grows to 2.4 ms at the far ear), with a guard that lengthens the gate or leaves an impulse response ungated when its onset would move by more than 0.5 sample or more than 10% of its energy would be removed. It runs in memory after rig correction and before any other mastering step. The gate parameters are fixed in `core/hrir_gate.py`; only on/off is a setting. Because it cannot tell a rig reflection from a real torso/shoulder reflection, it removes a few tenths of a dB of real far-ear energy at 0.6-2.5 kHz on torso-accurate data, and must not be used on simulated files. The correction (gated minus original, band-limited to 450 Hz-6.5 kHz) is never cut off abruptly: the impulse responses are extended with 10 ms of silence while they are gated, and the correction is faded in smoothly around each response's own onset and out over the second half of the extra 10 ms, so the diffuse field of the gated file stays within about 0.002 dB of the original above 8 kHz and about 0.04 dB below 300 Hz even in the nearly empty top octave of ARI and SS2 files, and mastering with DFEQ adds no late energy. The mastered file has exactly the length the settings ask for, with or without rig correction (mastering pads or crops to its processing length and then to the HRIR length; the extra 10 ms exists only in memory in between). Outputs get a History marker (`SOFA Buddy HRIR reflection gate: ...`) and a file carrying it is never gated twice; with the setting off, output is bit-identical to before. The script prints one `[Gate]` line with how many impulse responses were gated, lengthened and left ungated.
- **Per-direction LF extension** for SOFA mastering, now the default. A new setting `sofa.lf_mode` chooses the method: `"Per-direction"` (default) or `"Single curve"` (the previous method, unchanged, still using `sofa.xover`, default 1000 Hz). Per-direction gives each direction and ear the low-frequency response of a simulated head and torso for that direction (nearest of 440 simulated directions), time-aligned to the file and level-matched to it separately for each ear, instead of one fixed curve for all directions, so the left/right level differences and interaural arrival-time differences that the single curve flattens are kept. The file's own data is untouched from about 1.4 x the crossover upward (the single curve alters data up to 2 x its crossover, 2 kHz at the default). The simulated data ships as `data/lf_donor.npz` (low-frequency response only, below 3 kHz) and is rebuilt with `tools/build_lf_donor.py`.
  - New setting `sofa.xover_auto` (true): chooses the crossover per file, from a stored value for known measured datasets (`data/lf_datasets.json`) or 300 Hz for unknown files. HUTUBS, FABIAN (measured) and RIEC, whose authors already extended or compensated the low end, and simulated files are left alone, with a log line saying so. New setting `sofa.xover_per_direction` (300 Hz, range 250-600 Hz) is used when Auto is off. The mastering log states which rule chose the crossover.
  - The SOFA tab gets an LF Method dropdown and an Auto Crossover toggle; the Crossover Hz slider follows the chosen method. Existing settings files need no migration, the new keys are filled from defaults.
  - Internally, the attribute-matching helper is now shared in `core/rig_profiles.py`.
- **New Hybrid defaults**: `hybrid_xover_hz` 7350 -> 6000, `hybrid_xover_width_oct` 0.08 -> 0.20, `hybrid_tv_weight` 0.65 -> 0.60 and `hybrid_s_min` 4.0 -> 2.5 (in `default_settings.json`, `--hybrid-*` and the code fallbacks alike).


### Fixed
- **DFHRTF now analyses the mastered SOFA files made by the same batch.** It used to glob `sofa_mastered/` for any file whose name contained the input's name, so a second run with a different SOFA filename template could be fed from the first run's leftover files, an input whose SOFA job failed could still be analysed from an old file, and names such as P0001 and P00010 could collide. The sample rate was also guessed from the first number in the filename. SOFA mastering now reports which outputs it wrote (per input, with rate and EQ kind), and DFHRTF picks the uneq output at the lowest selected rate (44.1 kHz when ticked; DFHRTF only goes to 20 kHz), falling back to the dfeq file only if no uneq output exists. Inputs without a successful mastered output are skipped.
- The GUI log showed each progress line twice, and as "DFHRTF: DFHRTF chunk ...". The extra duplicate line at the end of every chunk is gone and the doubled stage prefix removed.
- **SOFA mastering: DFEQ top-band limit.** DFEQ no longer boosts above 20 kHz (or above 90 % of the source's Nyquist frequency, whichever is lower) and never by more than 18 dB (a 6 dB soft knee starts at +15 dB; cuts are untouched). Above that limit the EQ holds its last in-band gain and fades it to 0 dB over about a third of an octave (ending at the source's Nyquist at the latest). This applies to every DFEQ output, not only upsampled ones; before, files whose measurement rolls off well below 20 kHz (ARI and SS2 at about 18 and 16 kHz, SONICOM less so) had their empty top band boosted by 26-60 dB, which raised noise and the faint ringing before each response's arrival into a burst louder than the arrival itself (up to +17 dB in SS2, +3 to +4 dB in ARI at 48 kHz, in up to 30 % of directions), and native 44.1 kHz (COAT, HUTUBS) and native 96 kHz (BILI) files were boosted by +20 to +47 dB above 20 kHz. Now no direction has a pre-arrival burst at -6 dB or louder, 1-16 kHz is unchanged on every file tested, and a 44.1 kHz source upsampled to 48/96 kHz is bit-identical to the previous upsampling limit unless the cap engages. Side effects: SS2 outputs come out up to about 9 dB louder, because the burst no longer triggers the clipping guard (SS2 returns to the same distance-normalised level as other datasets); COAT and HUTUBS at 44.1 kHz come out 0.3-1.6 dB louder; ARI and SS2 lose their artificial 18-20 kHz fill (9-18 dB less in ARI, about 30 dB less in SS2; the source has no usable sound there). **All DFEQ outputs change slightly above about 20 kHz; uneq outputs are bit-identical.** The job log line now reads `EQ held and faded out above ... Hz; boost cap ...`.
- **Onset buffer default is now 64 samples (was 32)** (`sofa.advanced.onset_buffer`), so the arrival sits about 0.67 ms later at 48 kHz, leaving more room for the pre-arrival response and giving better ITD and level accuracy. Saved settings files that still hold the old default 32 are moved to 64 on first launch (settings schema version 4); any other value you set by hand is kept. The SOFA tab has no control for it; edit `onset_buffer` under `sofa.advanced` in the settings file.
- With Auto HRIR length and outputs at more than one length (for example 48 kHz and 96 kHz), SOFA mastering read and rig-corrected each input file once per length instead of once. Each job now carries its own output length, so every input is read once per chunk again. Output files are unchanged (verified bit-identical).

## v0.8.0 (2026-11-27)

### Added
- **Hybrid smoothing**, a new choice in the DFHRTF Smoothing dropdown (CLI `--smoothing hybrid`; the `{smoothing}` filename variable and graph subtitles read `Hybrid`). It removes measurement artefacts while keeping real pinna features, using two regimes joined by a smooth crossover:
  - Below the crossover (7.35 kHz) narrow dips, such as rig reflections and concha jitter, are bridged by a smoothing spline whose weights are reduced where a total-variation denoiser says the curve is rippling.
  - Above it, a robust (Huber-reweighted) local cubic fit rejects 1-2 bin glitches, such as the 14.69 kHz HUTUBS spike, but keeps multi-bin peaks and deep notches.
  - It runs on the 1/48-octave DFHRTF curve: the raw spectrum is first smoothed to the 1/48-octave grid with the usual window and averaging settings, then Hybrid is applied, then the result is interpolated to the output grid.
  - Nine JSON-only tunables, `dfhrtf.advanced.hybrid_xover_hz`, `hybrid_xover_width_oct`, `hybrid_tv_weight`, `hybrid_s_factor`, `hybrid_s_min`, `hybrid_s_max`, `hybrid_huber_window`, `hybrid_huber_delta` and `hybrid_huber_iter` (CLI `--hybrid-*`). Unrelated to `dfhrtf.xover`, the LF-extension crossover.
  - The spline's smoothness `s` is chosen per curve from its own noise level, so each ear (and each ±30° stereo curve) gets its own value: `s = s_factor x 479 x sigma^2` (sigma is the ripple the denoiser removes below the crossover), limited to `s_min`-`s_max` (defaults 3.0, 4.0, 12.0). A fixed `s` cannot suit every dataset: noisy ones (e.g. ARI) use it up on broad noise and keep their 3.5 kHz ripple, while a value big enough for them over-smooths clean HUTUBS and COAT curves.
  - The chosen `s` is printed in the job log (`-> Hybrid s: L 9.4, R 9.0`, and a `(stereo)` line for the ±30° curves) and shown on those graphs' subtitles (`Smoothing: Hybrid (s L 9.4, R 9.0)`). Averaged graphs, filenames and `{smoothing}` stay plain `Hybrid`.
  - Spectral tilt and LF extension are applied after smoothing, as in every mode.
  - The total-variation denoiser is a numpy port of scikit-image's, so no new dependency; `tools/build_hybrid_reference.py` regenerates the reference fixture the tests compare against.
- **Gaussian smoothing window**, the new default for every smoothing path (fixed 1/N, Variable, DFHRTF curves, the ±30° stereo curves). New setting `dfhrtf.advanced.smoothing_window`: `"gaussian"` (default) or `"flat"`; CLI `--smoothing-window`.
  - Why: for ripple periods between w/2 and w, the flat window's gain goes negative, so those peaks and dips come out inverted. The Gaussian's gain is never negative.
  - Its sigma is w/√12, the same variance as the flat window, so "1/N" means the same amount of smoothing in either window.
  - It is clipped at 20 kHz and renormalised by the Gaussian mass left in band, so it does not droop at the top. That droop, and over-smoothing from a too-wide sigma, were the problems with the old v0.3.0 Gaussian.
  - Every DFHRTF output changes slightly. Set `"flat"` to reproduce earlier output exactly: the flat window is bit-for-bit unchanged.
  - Graph subtitles now name the window, e.g. "Variable (Gaussian)".
- **Variable smoothing is now a list of points**, `dfhrtf.advanced.variable_smoothing_profile`, replacing the five `variable_smoothing_freq_low/_freq_hi/_n_low/_n_hi/_gamma` keys. CLI: `--var-smooth-profile "350:2,6000:12:0.88,14000:12,17500:4:1.6"`.
  - Each point is `{freq, n, gamma?}`. The width 1/n is interpolated over log-frequency between points, warped by t^gamma, with `gamma` on the point a ramp arrives at. The width is held below the first point and above the last.
  - Two neighbouring points with the same `n` make a hold; a single point is fixed 1/n.
  - The new default keeps the old 350 Hz → 6 kHz ramp (1/2 → 1/12), holds 1/12 to 14 kHz, then ramps to 1/4 octave at 17.5 kHz (gamma 1.6) and holds that up to 20 kHz. This tames the unreliable detail in the top octave.
- **`{smoothing}` filename variable** for DFHRTF outputs (text, graphs, per-SOFA average, global average). It is the Smoothing dropdown value with `/` replaced by `-`: `Variable`, `1-3` … `1-48`. The default text and graph templates now end in `{smoothing}` (`{filename} {LR} {smoothing}`, `{graphtype} {filename} {smoothing}`); the average templates are unchanged.
- **Settings migration (schema version 2).** A settings file saved by v0.7.0 is converted on first launch:
  - Untouched Variable settings become the new default profile.
  - Customised Variable settings are kept, with "do nothing" points appended that repeat their `n_hi`, so the smoothing is unchanged. Reset settings gives the new default.
  - Templates still on the old defaults (`{filename} {LR}`, `{graphtype} {filename}`) are updated to include `{smoothing}`; customised templates are left alone.
  - A one-time message explains what changed. It appears after the loading screen closes, and the settings are saved right away so it doesn't show again. Fresh installs see no message.
  - A malformed or hand-edited settings file no longer stops the app from starting; it falls back to defaults with a `[Config]` message.

### Changed
- **One smoothing method for everything** (fixed 1/N, Variable, DFHRTF curves and the ±30° stereo curves), integrated exactly between FFT bins on a log-frequency axis. Previously Variable used a Gaussian whose FWHM was 1/N, about 1.47 times smoother than a flat 1/N window, so Variable with n_hi=12 did not match fixed 1/12. Now a Variable profile with one N everywhere equals fixed 1/N, in either window.
- Smoothing only uses data up to 20 kHz. A window that reaches 20 kHz is clipped there and renormalised (one-sided at the edge), so the anti-alias roll-off above 20 kHz no longer drags the top of the curve down. For HUTUBS at 19.9 kHz, 1/12 was 6.9 dB and Variable 9.7 dB below the unsmoothed level; both are now about 2 dB below. The curve is also evaluated directly at the output frequencies, instead of interpolated from smoothed FFT bins.
- The default averaging domain inside a smoothing window is now power (mean of 10^(dB/10)); it used to be dB. Output curves change slightly, mostly around notches.
- Settings: `dfhrtf.advanced.variable_smoothing_mean_mode` is replaced by `dfhrtf.advanced.smoothing_mean_mode` (`power` default, `db`, `cubic`), which now applies to fixed smoothing too. The CLI flag `--var-smooth-mean-mode` is now `--smoothing-mean-mode`. An old saved value is dropped, not carried over.
- README and the Smoothing tooltip describe the windows, the profile, power averaging, the 20 kHz limit and the `{smoothing}` variable.

### Removed
- `apply_smoothing()`, `smooth_interp()` and `bracketing_bins()` in `generate_dfhrtf.py`, replaced by `core.smoothing.smooth_spectrum()` (with `fixed_smooth()` / `variable_smooth()` wrappers).
- The `--var-smooth-freq-low/-freq-hi/-n-low/-n-hi/-gamma` CLI flags, replaced by `--var-smooth-profile`.

## v0.7.0 (2026-11-25)

### Added
- `tools/preflight.py`: pre-push checks for the things that drifted in past releases — app version vs CHANGELOG, a CHANGELOG entry for code changes since the last tag, README image links and unlinked screenshots, forbidden or oversized files in outgoing commits, and the test suite. `--release vX.Y.Z` also checks the tag on GitHub and flags screenshots that may be stale after UI changes; `--fast` skips the tests.
- Test guards in `tests/test_suite_health.py`: the app version matches the top CHANGELOG heading, README image links resolve, and every screenshot in the repo root is linked from the README.

### Changed
- **Weighted Grid** plot redrawn: nodes are coloured by relative weight (weight x node count, 1 = mean) on a fixed 0-2 range; the colorbar marks the grid's min/max (or "all = 1" when uniform); excluded zero-weight nodes are drawn grey; the two-line title shows radius, node count (with "+k excluded"), elevation range, Full/Partial Sphere and a weight summary; axes run exactly +-radius in metres (this replaces the earlier fixed +-1.05 axes for this plot; View Grid is unchanged); 10.5x8 figure with black-edged markers. Drawing lives in the new `core/grid_plot.py`.
- The weighted-grid colour range settings moved to relative units: `dfhrtf.advanced.weighted_grid_scale_low/high` are replaced by `weighted_grid_rel_low/high` (defaults 0.0 and 2.0), and the `--grid-scale-*` CLI defaults now match (manual, 0.0, 2.0). Old saved values are ignored. 'auto' scale uses the 1st-99th percentile of the relative weights.
- DFHRTF export is much faster, with identical output files. The per-SOFA L/R average is now computed only when the average text file is requested (it used to be computed and thrown away, which made every worker load pandas/tslearn/numba). Weighted-grid-only jobs skip the FFT, smoothing and normalisation entirely; jobs that would produce no file (Per Folder grid scope, no other outputs) are no longer sent to a worker. Smoothing is evaluated only at the FFT bins the output grid actually reads, the diffuse-field average runs in bounded blocks (a 41 MB measured file dropped from about 6.4 GB to about 0.3 GB peak memory per worker), and matplotlib, pandas and tslearn are imported only when needed.
- SOFA mastering is faster, with identical output files. The uneq and dfeq variants of the same file and sample rate now share the work up to the LF splice, the grid-weight calculation is vectorised and reused, and a per-position calculation that only depended on the ear is done once.
- The default per-SOFA L/R average algorithm (`dfhrtf.per_sofa_avg_algo`) is now Geo-Arc-Length (was Soft-DTW), which is far cheaper and needs no tslearn. Soft-DTW stays selectable.
- README: View Grid and Weighted Grid screenshots updated to the new plot style.
- The app version now lives only in `core/version.py`; the window title reads it.
- Filename docs: `{samplerate}` is no longer listed for DFHRTF graph filenames, which never substituted it. The README's variable table now also lists where each variable works in the average-file names, and names the three average templates that are only set in `user_settings.json`.

### Removed
- `tools/weighting_lab.py` and `tools/grid_comparator.py`, maintainer scripts used while developing grid weighting, no longer needed.
- `data/lf_ref_mag_00.txt`, an unused backup of the previous LF reference curve.

## v0.6.0 (2026-11-21)

### Added
- **Elevation coverage display** for measurement grids, backed by a new dependency-free (numpy-only) module, `core/grid_info.py` (`GridCoverage`, `grid_coverage()`, `elevation_range()`, `format_elevation_range()`, `elevation_ring_xyz()`, `draw_elevation_rings()`, `apply_unit_sphere_axes()`). `core/sofa_utils.py` re-exports these; the backend scripts import them straight from `core/grid_info.py` so they don't load netCDF4.
  - **Files tab**: new "Elevation range" metadata row, computed instantly from the raw `SourcePosition`, with a "(full sphere)" tag when both poles are covered.
  - **View Grid** and **Weighted Grid** plots: the title gets a second line giving the elevation range. Dashed boundary rings are drawn only at open ends of partial grids. Axes are fixed at ±1.05 so different grids can be compared side by side. The Weighted Grid PNG computes its range from the cleaned (surviving) nodes only.
  - A pole counts as covered when its empty polar cap is no wider than the grid's median nearest-neighbour angular spacing. This means quadrature grids with no node on the pole, such as a t-design whose nodes only reach ±83.4°, still read as full sphere.
  - New tests for the helpers, the Files tab metadata, the axis limits and the weighted-grid PNG.

### Removed
- The dead `--advanced-dfeq` CLI option in `generate_dfhrtf.py`. It was always on, and `dfhrtf_processor.py` always passed `True` for it. Behaviour is unchanged.

### Changed
- README: the File list, View Grid and Weighted Grid sections now describe the elevation coverage display.
- `reference/` (a local maintainer folder) is now gitignored.
- IDEA.md: marked the finished items as done (parallel processing, Mesh2SOFA cleanup, file multiselect, the Output Folder move, elevation coverage, the "Post Processing" row move, and the DF source-of-truth question). Also noted that grid resampling is shelved on the local `wip/grid-resampling` branch, since it showed no DFHRTF benefit over geometric weighting.

## v0.5.0 (2026-08-22)

### Added
- **`core/naming.py`**: single implementation of output-filename template substitution (`render_filename()`), replacing five separate ad hoc `.replace()` chains previously duplicated across `sofa_processor.py` and `dfhrtf_processor.py`.
- **`core/config.py`**: `schema_default(section, key)` reads a single factory default out of `default_settings.json`. `ui/tabs.py` now sources every widget construction default and `set_config()` fallback from it instead of hardcoded literals, so the JSON is the sole source of truth for what the UI shows.
- **`core/geometry_weights.py`**: extracted the real-valued spherical-harmonic construction (with Condon–Shortley sign convention) into `real_sph_harm()`, now the single source of truth shared by the design classifier and its test suite.
- Test suite substantially expanded and reorganized (126 → 353 collected tests): `pytest.ini` (markers `qt`, `needs_sofa_fixtures`, `slow`; `xfail_strict = true`) and `tests/conftest.py` (shared argparse-derived fixtures, synthetic SOFA factories, automatic Qt marking) centralize what was previously duplicated per-test setup. `requirements-dev.txt` split out test-only deps (`pytest`, `pytest-qt`).
- Former ad hoc diagnostic scripts under `tests/` are now proper maintainer tools under `tools/`: `tools/audit_diffuse_ild.py`, `tools/grid_comparator.py`, `tools/weighting_lab.py` (renamed from `_grid_comparator.py` / `compare_weighting_grids.py`), plus new `tools/extract_grid_fixtures.py`.

### Fixed
- **Three-way default-value desync** between the GUI, CLI, and processor fallback paths, all now guarded by `tests/test_defaults_parity.py`: `ui/tabs.py` widget construction literals, `core/sofa_processor.py`'s `dict.get(..., <fallback>)` literals, and `generate_dfhrtf.py`'s `--var-smooth-*` argparse defaults had each drifted independently from `default_settings.json`. Corrected values (JSON is authoritative): SOFA `hrir_length` default is now **256** samples (was 512 in the UI/processor fallback) — spectrally equivalent given the 1 kHz LF crossover, at half the file size; `distance_m` 1.5 m (was 1.2); `ild_threshold` 1.2 dB over a 350–3500 Hz band (was 1.5 dB over 300–6000 Hz); LF-splice `blend_low_oct`/`blend_high_oct` 0.33/1.0 (was 0.50/0.75); variable-smoothing `freq_hi`/`n_low` 6000 Hz/2.0 in the CLI path (was 3000 Hz/1.0, matching what the JSON/GUI path already used — see `core/smoothing.py`'s `SmoothingParams`).
- `process_dfhrtf_exports()` now checks the DFHRTF backend script exists before running, matching the guard already present on the SOFA processor — previously a missing/misnamed `generate_dfhrtf.py` failed asymmetrically compared to a missing `generate_sofa.py`.
- `core/averaging.py`'s `DataIngestor` assumed `header=0` unconditionally when reading averaging-input text files; for the headerless space/tab/semicolon-delimited files `generate_dfhrtf.py`'s text output can produce, this ate the lowest-frequency row as a column name. Now detects header presence by checking whether the first row's first field parses as a number.

## v0.4.1 (2026-07-09)

### Fixed
- **CPU oversubscription during parallel batch runs**: with the new bounded chunk pool (half of CPU cores) the app was still pegging every core at 100%. Root cause: `core/averaging.py`'s Soft-DTW barycenter (`_softdtw_func`) spun up an *unbounded* `ThreadPoolExecutor` (one thread per input curve) on top of the chunk-pool parallelism — nested inside every chunk subprocess's per-SOFA L/R average, and again unguarded (plus BLAS fan-out) in the parent process's global averaging. `soft_dtw_barycenter()`/`_softdtw_func()` now take an `n_workers` parameter (default `1`): the per-SOFA average inside a chunk subprocess passes `n_workers=1` (the chunk pool already provides concurrency), and the parent's global averaging (`dfhrtf_processor.run_averaging`) sizes it to the resolved chunk-pool worker count. The app entry point (`main.pyw`) now pins `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` (via `setdefault`, respecting user values) before any numpy/scipy import so the in-process averaging can't oversubscribe through BLAS. Batch worker subprocesses are also launched at below-normal priority (`BELOW_NORMAL_PRIORITY_CLASS` on Windows, `os.nice(10)` on POSIX) so a full-core run keeps the GUI responsive.

## v0.4.0 (2026-07-08)

### Added
- **Parallel + chunked batch processing** for both SOFA mastering and DFHRTF analysis: each stage now builds its full job list up front, groups it into contiguous chunks, and runs chunks concurrently through a bounded thread pool (`core/subprocess_utils.py`: `run_chunks_parallel()`), instead of one subprocess per file run strictly sequentially. Each backend script gained a `--manifest` mode that processes many jobs in one process (amortizing the numpy/scipy/sofar import cost) and prints a `[JOB OK]`/`[JOB FAIL]` sentinel per file so progress and failure reporting stay attributed per file rather than per subprocess. New JSON-only settings `processing.max_workers` (default `0` = auto, half of CPU cores) and `processing.chunk_size` (default `16`).
- **Per-file console/progress feedback** during batch runs: `run_task()` now streams every subprocess line through an optional `line_callback`, and `run_chunks_parallel()` uses it to parse `[JOB OK]`/`[JOB FAIL]` sentinels as they arrive, advancing the progress bar per file across all concurrent chunks instead of only when an entire chunk finishes.

### Changed
- Raised the SOFA/DFHRTF LF-splice crossover default from 400 Hz to 1000 Hz (schema bounds updated to match): matching Brinkmann's HUTUBS reference showed the old crossover forced the phase-blend seam into a band where measured-file phase is unreliable, producing ripple on measured (ARI/BILI/LISTEN) sources at 256-sample output. All four validation datasets now pass cleanly at 256 samples with no algorithm change.
- If SOFA mastering fails for every job in a run, `process_sofa_exports()` now returns failure instead of reporting success — the app stops before running DFHRTF analysis on stale or raw input, rather than logging a misleading "OK" over data that was never mastered.
- If SOFA mastering is enabled but fails for only *some* files, DFHRTF analysis now skips those specific files (with a `[!] Skipping <name>: no mastered SOFA found` log line) instead of silently falling back to analyzing their raw, un-mastered input.
- `tests/` is now tracked in git (previously gitignored despite containing the full test suite); superseded ad-hoc diagnostic scripts were removed as part of the same cleanup.

### Fixed
- `core/sofa_io.py`'s `sanitize_sofa()` now normalizes non-conformant `GLOBAL_RoomType` values (e.g. `"free-field"` → `"free field"`) on load. Some source databases (e.g. RWTH Aachen) declare RoomType with a hyphen/underscore/mixed case, which sofar accepts on read but rejects on write ("must be free field, reverberant, shoebox, dae") — every SOFA mastering job for such a file previously failed.
- Fixed 6 stale test failures and 1 collection error surfaced by the crossover-default change and the tests/ tracking cleanup (hardcoded crossover literals, an ILD test fixture that needed curating, and grid-classifier fixtures referencing directories that were never committed).

## v0.3.0 (2026-07-04)

### Added
- **Variable smoothing** (new default for DFHRTF): frequency-dependent Gaussian smoothing in log-frequency space (`core/smoothing.py`: `SmoothingParams`, `variable_smooth()`), transitioning from 1-octave bandwidth at/below 350 Hz to 1/12-octave at/above 3 kHz. Tunable via `dfhrtf.advanced.variable_smoothing_*` keys (`freq_low`, `freq_hi`, `n_low`, `n_hi`, `gamma`, `mean_mode`). The DFHRTF tab's smoothing control is now a dropdown (`Variable`, `1/3`…`1/48`) replacing the old fixed 1/n slider.
- **ILD correction** on the SOFA tab: a "Balance ILDs" toggle + dB threshold slider estimates diffuse-field inter-aural level difference and applies a symmetric split-level gain correction when it exceeds the threshold. Wired through `core/ild_audit.py` (`diffuse_field_ild(..., estimate_band=...)`) and new `generate_sofa.py` flags (`--ild-fix`, `--ild-threshold`, `--ild-low-freq`, `--ild-high-freq`).
- **Robust SOFA loading** (`core/sofa_io.py`, `read_sofa_robust()`): normalizes legacy `NC_GLOBAL.`-prefixed attributes from old SOFA C++ API 1.x files (e.g. IRCAM BILI), falls back to `verify=False` when a file's non-standard custom entries fail sofar's convention check, and sanitizes known convention violations in-memory (e.g. collapsing multi-emitter positions on `SimpleFreeFieldHRIR` files). Used by both `generate_sofa.py` and `ild_audit.py`.
- New minimum-phase LF splicing algorithm in `generate_sofa.py`: blends minimum-phase and excess-phase components separately, replacing the raw excess phase below crossover with a pure linear delay extrapolated from the crossover's time-of-arrival — fixes comb-filtering and time-dispersion artifacts from the previous complex-domain splice.
- Files tab multi-select: extended selection across the file list, batch "Calculate" for ITD/Grid Radius across all selected files, and a multi-file "View Grid" viewer with ←/→ cycling between grids in one window. The list is now sorted by filename (full path retained for processing/tooltips).
- App icon and splash screen image (`ui/sb_icon.png`, `ui/sb_splash.png`), replacing the placeholder colored-pixmap splash.
- `core/plotting.py`: shared `plot_diffuse_field()` helper so averaged and per-SOFA diffuse-field graphs render with identical styling.
- Global averaging can now interpolate onto the same fractional-octave axis used by the per-SOFA text files (`CommonAxisInterpolator.interpolate_to_common_axis(..., octave_fraction=...)`) instead of always falling back to a fixed-`num_points` log grid.

### Changed
- **Output Folder control moved** from the Files tab to a new row on the main window (above the action bar) — it's an app-level setting, not scoped to a single tab.
- `OutlierDetector.filter_outliers()` now always uses Euclidean pairwise distance for outlier detection (dropped the Soft-DTW-gamma distance-matrix path); Soft-DTW remains available as an averaging *algorithm* downstream.
- New defaults: SOFA `lf_extension` is now `true` (was `false`); `xover` for both SOFA and DFHRTF is `400 Hz` (was `375 Hz`); global averaging `algo` is `Geo-Arc-Length` (was `Soft-DTW`); `averaging.geo_arc_y_scale` is `0.02` (was `0.01`).
- Simplified default filename templates: SOFA naming drops the `-n` suffix (`{filename} {samplerate} {eq}`), DFHRTF graph filename drops `{folder}` (`{graphtype} {filename}`).
- Removed dead code from `generate_sofa.py`: the unused `mesh2hrtf` project import/export helpers and the standalone `merge_sofas` L/R-merge path, along with their now-unused `--left`/`--right`/`--m2h_path`/`--only-48k` CLI flags.
- SOFA/DFHRTF crossover sliders now read their min/max from the JSON schema (`schema_bounds()` in `core/config.py`) instead of hardcoded UI values.
- Updated README screenshots and docs for the new Smoothing dropdown, ILD controls, default templates, and output folder layout.

### Fixed
- `dfhrtf.avg_graph_filename` was missing from `SCHEMA` in `core/config.py`, so it wasn't type-validated/coerced like other filename templates.

## v0.2.1 (2026-06-14)

### Added
- **ILD preservation** (`dfhrtf.advanced.preserve_lr_balance`, default `true`): L and R DFHRTF channels (both diffuse-field and ±30° stereo outputs) are now normalized using a single shared mean 1 kHz reference, preserving the real inter-aural level difference. Set to `false` to restore the legacy per-channel zeroing behavior.
- Console color-coding: diagnostics log path lines appear in blue, `[+]` success lines in teal, "Processing completed." in teal. Added `OK_TEXT` and `SUCCESS_TEXT` constants to `ui/theme.py`.

### Changed
- **Improved auto weighting-mode**: replaced the CV-threshold heuristic with a provenance-free spherical-harmonic quadrature test (`_is_equal_weight_design` in `geometry_weights.py`). Genuine t/n-design grids (SH residual ~1e-11) now receive 1/N weights regardless of grid size or order; non-designs (residual ~1e0) always receive geometric weights. Eliminates false positives on high-order n-designs where the old CV was erratic (8–16% with no clean threshold).
- Removed `balance_weight_cv_threshold` advanced setting and `--balance-weight-cv` CLI flag (superseded by the SH quadrature test).
- Added scipy ≥ 1.15 compatibility shim for the renamed `sph_harm_y` API in `geometry_weights.py`.
- Updated weighting-mode tooltip in the DFHRTF tab to describe the new SH quadrature test.

### Fixed
- Diagnostics log path messages were emitted via `error_callback` (red) in both SOFA and DFHRTF processors; now correctly use `log_callback`.

## v0.2.0 (2026-06-13)

### Added
- Unified subprocess management (`core/subprocess_utils.py`) with real-time console logging and persistent diagnostics logs.
- Advanced configuration schema (`core/default_settings.schema.json`) with automated generation script for developer ergonomics.
- Support for `{tilt}` variable in filename templates across SOFA and DFHRTF exports.
- Automated diagnostics logging: execution logs are now saved to a `logs/` directory relative to the output root.
- Soft-DTW gamma controls are now split into per-SOFA (`softdtw_gamma_persofa`) and global (`softdtw_gamma_global`) settings for finer tuning.
- `IDEA.md` for tracking roadmap and future feature brainstorms.

### Changed
- Refined default naming templates to be more concise (e.g., `s_` for SOFA, `t_` for text, `g_` for graphs).
- Improved SOFA mastering to automatically ensure attribute units (SamplingRate, etc.) are lowercase, fixing compatibility with strict SOFA readers.
- Migrated all internal task execution to use the new `run_task` utility for consistent error reporting.
- Enhanced help text and tooltips in the DFHRTF tab to better explain template variables.
- Improved weighting algorithm for diffuse field calculation: process now correctly weights sliced-off grids (e.g. measurement grids missing lower elevations)

### Fixed
- Fixed SOFA unit casing issues that prevented saving mastered files from certain source datasets.
- Improved exception handling and traceback reporting in CLI scripts to ensure errors are captured in logs even when piped.

## 2026-06-11

### Added
- Configuration persistence (`core/config.py`, `core/default_settings.json`): cascaded defaults ⊕ per-user `user_settings.json` with schema validation (type coercion, range clamping, choice/list sanitizing), atomic save on app close and on Start Processing, and a "Reset Settings" button. The imported files list is never persisted; advanced tunables (`sofa.advanced.*`, `dfhrtf.advanced.*`, `averaging.*`) are JSON-only.
- App-level Output Folder control on the Files tab: Default (per-source-folder outputs + per-folder averages) vs Custom (single shared root + one global average).
- Grid Radius readout with on-demand Calculate, and a "View Grid" button that renders the measurement grid as a 3D scatter plot (window titled with the source filename).
- DFHRTF weighted-grid graph output with Per-Folder / All-Files scope, and Per-SOFA Avg DFHRTF text output with a selectable averaging algorithm.
- `{folder}` filename-template variable (source file's parent folder name), usable in SOFA naming and DFHRTF text/graph filename templates; resolves per file so multi-folder batches name correctly.
- "Remove Selected" action on the Files tab: a 2×2 button grid (`[Add Files][Add Folder]` / `[Remove Selected][Clear All]`) plus a right-click "Remove" context menu.
- `tests/test_config.py` covering config load, merge, validate, and persistence.

### Changed
- Renamed the Files-tab "Clear List" button to "Clear All".
- `core/sofa_utils.py` gained `calculate_grid_radius()` and `get_grid_cartesian()` for the Grid Radius readout and grid visualization.

## 2026-06-04

### Added
- Added `ui/theme.py` as a single source of truth for all UI colors and sizing constants; refactored inline stylesheets across `main_window.py`, `tabs.py`, and `widgets.py` to reference it.
- Bundled Roboto and Roboto Mono font faces in `ui/fonts/`, auto-registered at startup via `QFontDatabase` (`_load_bundled_fonts` in `main.pyw`), with graceful fallback to system fonts when absent.

### Changed
- Migrated the UI framework from PyQt6 to PySide6 (`pyqtSignal` → `Signal`); updated `requirements.txt` accordingly and added the `sofar` dependency.
- Standardized all interactive control heights to 40px via `theme.CONTROL_HEIGHT` for consistent vertical alignment.
- Added a 120px minimum width to the first grid column of the SOFA and DFHRTF tabs to align setting labels.
- Made `FlameLabel` backgrounds transparent and tidied control padding for consistent spacing.

## 2026-06-01

### Added
- Added a draggable vertical `QSplitter` to adjust the size of the bottom console pane.
- Added `{algo}` variable support for text output filename templates, automatically inserting shortened algorithm names (`arithmean`, `geoarc`, `softdtw`) for global averages.

### Changed
- Improved navigation bar file count to update dynamically for all list actions (add, clear, drag-and-drop).
- Unified dimensions of navigation bar buttons for consistent width and height.
- Standardized custom UI widget heights (`FlameToggleButton`, `FlameDropdown`, `FlameNumericSlider`, `FlameLineEdit`) to `32px` to fix horizontal alignment issues.
- Set the console's initial minimum height to 200px and ensured window resizing only expands the console.
- Adjusted default gamma/smoothing weights for Geometric Arc-Length and Soft-DTW averaging algorithms from `0.05` to `0.01`.

## 2026-05-31

Initial version