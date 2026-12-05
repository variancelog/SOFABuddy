"""Tests for the two orchestrators: core.sofa_processor.process_sofa_exports()
and core.dfhrtf_processor.process_dfhrtf_exports().

Every test here runs fully in-process. `run_chunks_parallel` is monkeypatched out
in an autouse fixture, so no backend subprocess is ever spawned: the guard
branches all return before reaching it, and the cases that need to observe or
fake chunk execution (job-list construction, the all-fail abort) do so through
the patched seam.
"""

import os

import pytest

from core import dfhrtf_processor, sofa_processor


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
class Recorder:
    """Collects the four processor callbacks."""

    def __init__(self):
        self.progress = []
        self.logs = []
        self.errors = []

    def on_progress(self, pct, msg):
        self.progress.append((pct, msg))

    def on_log(self, msg):
        self.logs.append(msg)

    def on_error(self, msg):
        self.errors.append(msg)

    @property
    def kwargs(self):
        return dict(progress_callback=self.on_progress,
                    log_callback=self.on_log,
                    error_callback=self.on_error)

    def logged(self, needle):
        return any(needle in m for m in self.logs)

    def errored(self, needle):
        return any(needle in m for m in self.errors)


class ChunkSpy:
    """Stand-in for run_chunks_parallel: records calls, returns a canned result."""

    def __init__(self, result=([], [], False)):
        self.calls = []
        self.result = result

    def __call__(self, chunk_specs, max_workers, progress_callback, log_callback,
                 stop_checker, log_path, error_callback, env=None):
        self.calls.append(chunk_specs)
        return self.result

    @property
    def called(self):
        return bool(self.calls)

    @property
    def chunks(self):
        assert len(self.calls) == 1, f"expected one call, got {len(self.calls)}"
        return self.calls[0]

    @property
    def jobs(self):
        """Flattened job list in build order."""
        return [j for chunk in self.chunks for j in chunk["jobs"]]


@pytest.fixture(autouse=True)
def spies(monkeypatch):
    """Replace run_chunks_parallel in both processor modules. Autouse, so a test
    that unexpectedly reaches chunk execution still spawns nothing."""
    sofa_spy = ChunkSpy()
    dfhrtf_spy = ChunkSpy()
    monkeypatch.setattr(sofa_processor, "run_chunks_parallel", sofa_spy)
    monkeypatch.setattr(dfhrtf_processor, "run_chunks_parallel", dfhrtf_spy)
    return {"sofa": sofa_spy, "dfhrtf": dfhrtf_spy}


def make_config(files, *, sofa_enabled=True, dfhrtf_enabled=True,
                output=None, samplerates=(48000,), uneq=True, dfeq=False):
    """Minimal-but-complete config dict of the shape ProcessingWorker builds."""
    return {
        "files": [str(f) for f in files],
        "output": output if output is not None else {"default": True, "folder": ""},
        "sofa": {
            "enabled": sofa_enabled,
            "samplerates": list(samplerates),
            "uneq": uneq,
            "dfeq": dfeq,
            "naming": "{filename}_{samplerate}_{eq}",
        },
        "dfhrtf": {
            "enabled": dfhrtf_enabled,
            "per_sofa_lr": True,
            "text_filename": "{filename}_{samplerate}_{LR}",
            "text_extension": "txt",
        },
        "processing": {"max_workers": 1, "chunk_size": 16},
    }


def touch_inputs(tmp_path, names):
    """Create placeholder input paths. The processors never open these — they
    only ever take dirname/basename of them."""
    out = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b"")
        out.append(str(p))
    return out


# `proc` parametrization: (entry point, key to flip for "disabled", spy key)
PROCESSORS = [
    pytest.param(
        (sofa_processor.process_sofa_exports, "sofa", "sofa"), id="sofa"
    ),
    pytest.param(
        (dfhrtf_processor.process_dfhrtf_exports, "dfhrtf", "dfhrtf"), id="dfhrtf"
    ),
]


@pytest.fixture(params=PROCESSORS)
def proc(request):
    return request.param


# --------------------------------------------------------------------------- #
# Guard branches shared by both processors
# --------------------------------------------------------------------------- #
class TestSharedGuards:
    def test_disabled_returns_true_without_working(self, proc, spies, tmp_path):
        run, key, spy_key = proc
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files)
        cfg[key]["enabled"] = False
        rec = Recorder()

        assert run(cfg, **rec.kwargs) is True
        assert not spies[spy_key].called
        assert rec.errors == []
        assert rec.progress == []

    def test_empty_file_list_returns_true(self, proc, spies):
        run, key, spy_key = proc
        cfg = make_config([])
        rec = Recorder()

        assert run(cfg, **rec.kwargs) is True
        assert not spies[spy_key].called
        assert rec.errors == []

    def test_blank_custom_output_folder_returns_false(self, proc, spies, tmp_path):
        run, key, spy_key = proc
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, output={"default": False, "folder": "   "})
        rec = Recorder()

        assert run(cfg, **rec.kwargs) is False
        assert not spies[spy_key].called
        assert rec.errored("No custom folder selected")

    def test_stop_checker_fires_immediately(self, proc, spies, tmp_path):
        run, key, spy_key = proc
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=(key == "sofa"))
        rec = Recorder()

        assert run(cfg, **rec.kwargs, stop_checker=lambda: True) is False
        assert not spies[spy_key].called

    def test_processor_error_is_reported_not_raised(self, proc, spies, tmp_path):
        """The blanket try/except turns an internal failure into (False + error)."""
        run, key, spy_key = proc
        cfg = make_config(touch_inputs(tmp_path, ["a.sofa"]))
        cfg["output"] = "not-a-dict"  # forces an AttributeError inside
        rec = Recorder()

        assert run(cfg, **rec.kwargs) is False
        assert rec.errors


# --------------------------------------------------------------------------- #
# Backend-script resolution
# --------------------------------------------------------------------------- #
class TestBackendScriptGuard:
    def _hide(self, monkeypatch, script_name):
        real_exists = os.path.exists
        monkeypatch.setattr(
            os.path, "exists",
            lambda p: False if str(p).endswith(script_name) else real_exists(p),
        )

    def test_sofa_missing_backend_script_returns_false(self, monkeypatch, spies, tmp_path):
        self._hide(monkeypatch, "generate_sofa.py")
        cfg = make_config(touch_inputs(tmp_path, ["a.sofa"]))
        rec = Recorder()

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is False
        assert not spies["sofa"].called
        assert rec.errored("Backend script not found")

    def test_dfhrtf_missing_backend_script_returns_false(self, monkeypatch, spies, tmp_path):
        self._hide(monkeypatch, "generate_dfhrtf.py")
        cfg = make_config(touch_inputs(tmp_path, ["a.sofa"]), sofa_enabled=False)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs) is False
        assert not spies["dfhrtf"].called
        assert rec.errored("Backend script not found")


# --------------------------------------------------------------------------- #
# SOFA job-list construction
# --------------------------------------------------------------------------- #
class TestSofaJobList:
    def test_two_files_two_samplerates_two_eq_yields_eight_contiguous_jobs(
            self, spies, tmp_path):
        files = touch_inputs(tmp_path, ["a.sofa", "b.sofa"])
        cfg = make_config(files, samplerates=(48000, 44100), uneq=True, dfeq=True)
        rec = Recorder()

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is True

        jobs = spies["sofa"].jobs
        assert len(jobs) == 8

        # Same-input jobs must be adjacent: generate_sofa.py's manifest mode reads
        # each unique input SOFA only once per chunk.
        inputs = [j["input"] for j in jobs]
        assert inputs == [files[0]] * 4 + [files[1]] * 4

        # ...and adjacent *within a single chunk*, which is what the read-once
        # optimization actually depends on.
        for chunk in spies["sofa"].chunks:
            chunk_inputs = [j["input"] for j in chunk["jobs"]]
            for name in set(chunk_inputs):
                first, last = chunk_inputs.index(name), len(chunk_inputs) - 1 - chunk_inputs[::-1].index(name)
                assert chunk_inputs[first:last + 1] == [name] * (last - first + 1)

        # Full SR x EQ cross-product per input, in build order.
        variants = [(j["target_fs"], j["dfeq"]) for j in jobs[:4]]
        assert variants == [(48000, False), (48000, True),
                            (44100, False), (44100, True)]

        # Rendered output names carry the resolved tokens.
        names = [os.path.basename(j["output"]) for j in jobs[:4]]
        assert names == ["a_48000_uneq.sofa", "a_48000_dfeq.sofa",
                         "a_44100_uneq.sofa", "a_44100_dfeq.sofa"]
        # Default output mode writes beside each source file.
        assert all(os.path.dirname(j["output"]) ==
                   os.path.join(str(tmp_path), dfhrtf_processor.SOFA_MASTERED_DIR)
                   for j in jobs)

    def test_no_eq_variants_selected_produces_no_jobs(self, spies, tmp_path):
        cfg = make_config(touch_inputs(tmp_path, ["a.sofa"]), uneq=False, dfeq=False)
        rec = Recorder()

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is True
        assert not spies["sofa"].called


# --------------------------------------------------------------------------- #
# SOFA all-fail abort
# --------------------------------------------------------------------------- #
class TestSofaAllFailAbort:
    def _run(self, tmp_path, result, n_files=2):
        files = touch_inputs(tmp_path, [f"f{i}.sofa" for i in range(n_files)])
        cfg = make_config(files)
        rec = Recorder()
        spy = ChunkSpy(result=result)
        return files, cfg, rec, spy

    def test_every_job_failed_returns_false(self, monkeypatch, tmp_path):
        files, cfg, rec, spy = self._run(tmp_path, None)
        spy.result = ([(f, "boom") for f in files], [], False)
        monkeypatch.setattr(sofa_processor, "run_chunks_parallel", spy)

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is False
        assert rec.errored("all tasks failed")
        assert rec.errored("Aborting before DFHRTF analysis")

    def test_partial_failure_still_returns_true(self, monkeypatch, tmp_path):
        files, cfg, rec, spy = self._run(tmp_path, None)
        spy.result = ([(files[0], "boom")], [], False)
        monkeypatch.setattr(sofa_processor, "run_chunks_parallel", spy)

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is True
        assert rec.errored("1/2 tasks failed")
        assert not rec.errored("Aborting before DFHRTF analysis")

    def test_whole_chunk_failure_counts_toward_the_abort(self, monkeypatch, tmp_path):
        """A chunk that died with no per-file sentinel still accounts for all of
        its jobs, so a single all-encompassing failed chunk aborts too."""
        files, cfg, rec, _ = self._run(tmp_path, None)

        def failing(chunk_specs, *a, **kw):
            return [], [c["desc"] for c in chunk_specs], False

        monkeypatch.setattr(sofa_processor, "run_chunks_parallel", failing)
        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is False
        assert rec.errored("Aborting before DFHRTF analysis")

    def test_stop_during_chunk_run_returns_false_without_abort_error(
            self, monkeypatch, tmp_path):
        files, cfg, rec, spy = self._run(tmp_path, None)
        spy.result = ([], [], True)
        monkeypatch.setattr(sofa_processor, "run_chunks_parallel", spy)

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is False
        assert not rec.errored("all tasks failed")


# --------------------------------------------------------------------------- #
# DFHRTF input resolution
# --------------------------------------------------------------------------- #
def sofa_result(mastered_dir, name, sr, eq="uneq"):
    """One entry of the results dict process_sofa_exports hands to DFHRTF."""
    return {"output": str(mastered_dir / name), "samplerate": sr, "eq": eq}


class OkChunkSpy(ChunkSpy):
    """run_chunks_parallel stand-in that marks jobs ok like the real one does on
    [JOB OK]; `failing` holds output file names whose job 'failed'."""

    def __init__(self, failing=()):
        super().__init__()
        self.failing = set(failing)

    def __call__(self, chunk_specs, *args, **kwargs):
        for chunk in chunk_specs:
            for job in chunk["jobs"]:
                if os.path.basename(job["output"]) not in self.failing:
                    job["ok"] = True
        return super().__call__(chunk_specs, *args, **kwargs)


class TestDfhrtfInputResolution:
    def test_no_sofa_results_skips_input_and_never_falls_back_to_raw(
            self, spies, tmp_path, synthetic_sofa_file):
        """SOFA mastering enabled + nothing mastered this batch => the raw input is
        skipped with a log line, not silently analyzed raw."""
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        cfg = make_config([raw], sofa_enabled=True)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs, sofa_results={}) is True
        assert rec.logged("Skipping subject01: no mastered SOFA found")
        assert not spies["dfhrtf"].called

    def test_stale_files_on_disk_are_never_used(self, spies, tmp_path, synthetic_sofa_file):
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        mastered = tmp_path / dfhrtf_processor.SOFA_MASTERED_DIR
        mastered.mkdir()
        (mastered / "subject01_44100_uneq.sofa").write_bytes(b"")
        cfg = make_config([raw], sofa_enabled=True)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs, sofa_results={}) is True
        assert rec.logged("Skipping subject01: no mastered SOFA found")
        assert not spies["dfhrtf"].called

    def test_uneq_preferred_and_sr_label_from_job_data(
            self, spies, tmp_path, synthetic_sofa_file):
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        m = tmp_path / dfhrtf_processor.SOFA_MASTERED_DIR
        results = {raw: [
            sofa_result(m, "x_44100_dfeq.sofa", 44100, "dfeq"),
            sofa_result(m, "x_48000_uneq.sofa", 48000, "uneq"),
        ]}
        cfg = make_config([raw], sofa_enabled=True)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(
            cfg, **rec.kwargs, sofa_results=results) is True
        jobs = spies["dfhrtf"].jobs
        assert [j["input"] for j in jobs] == [str(m / "x_48000_uneq.sofa")]
        # sr_label comes from the job data and lands in the output name
        assert any("_48000_" in os.path.basename(v) for k, v in jobs[0].items()
                   if k.startswith("text_out") and isinstance(v, str))

    def test_dfeq_used_only_when_no_uneq(self, spies, tmp_path, synthetic_sofa_file):
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        m = tmp_path / dfhrtf_processor.SOFA_MASTERED_DIR
        results = {raw: [sofa_result(m, "a.sofa", 48000, "dfeq"),
                         sofa_result(m, "b.sofa", 44100, "dfeq")]}
        cfg = make_config([raw], sofa_enabled=True)

        dfhrtf_processor.process_dfhrtf_exports(
            cfg, **Recorder().kwargs, sofa_results=results)
        assert [j["input"] for j in spies["dfhrtf"].jobs] == [str(m / "b.sofa")]

    def test_lowest_selected_rate_is_chosen(self, spies, tmp_path, synthetic_sofa_file):
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        sofa_spy = OkChunkSpy()
        sofa_processor.run_chunks_parallel = sofa_spy  # restored by the autouse monkeypatch
        cfg = make_config([raw], samplerates=(96000, 44100, 48000))
        results = {}
        assert sofa_processor.process_sofa_exports(cfg, **Recorder().kwargs, results=results)
        assert len(results[raw]) == 3

        assert dfhrtf_processor.process_dfhrtf_exports(
            cfg, **Recorder().kwargs, sofa_results=results)
        [job] = spies["dfhrtf"].jobs
        assert os.path.basename(job["input"]) == "subject01_44100_uneq.sofa"

    def test_second_run_with_new_template_uses_its_own_files(
            self, spies, tmp_path, synthetic_sofa_file):
        raw = synthetic_sofa_file(tmp_path / "subject01.sofa")
        sofa_processor.run_chunks_parallel = OkChunkSpy()
        m = tmp_path / dfhrtf_processor.SOFA_MASTERED_DIR

        cfg1 = make_config([raw])
        cfg1["sofa"]["naming"] = "{filename}_lf_{samplerate}_{eq}"
        r1 = {}
        sofa_processor.process_sofa_exports(cfg1, **Recorder().kwargs, results=r1)
        for o in r1[raw]:
            open(o["output"], "wb").close()  # leftovers from the first run

        cfg2 = make_config([raw])
        cfg2["sofa"]["naming"] = "{filename}_nolf_{samplerate}_{eq}"
        r2 = {}
        sofa_processor.run_chunks_parallel = OkChunkSpy()
        sofa_processor.process_sofa_exports(cfg2, **Recorder().kwargs, results=r2)

        assert dfhrtf_processor.process_dfhrtf_exports(
            cfg2, **Recorder().kwargs, sofa_results=r2) is True
        assert [j["input"] for j in spies["dfhrtf"].jobs] == [
            str(m / "subject01_nolf_48000_uneq.sofa")]

    def test_failed_sofa_job_skips_input_even_with_old_file_present(
            self, spies, tmp_path, synthetic_sofa_file):
        good = synthetic_sofa_file(tmp_path / "good.sofa")
        bad = synthetic_sofa_file(tmp_path / "bad.sofa")
        m = tmp_path / dfhrtf_processor.SOFA_MASTERED_DIR
        m.mkdir(exist_ok=True)
        (m / "bad_48000_uneq.sofa").write_bytes(b"")  # stale from an earlier run
        sofa_processor.run_chunks_parallel = OkChunkSpy(failing={"bad_48000_uneq.sofa"})
        cfg = make_config([good, bad])
        results = {}
        rec = Recorder()

        assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs, results=results)
        assert bad not in results
        assert dfhrtf_processor.process_dfhrtf_exports(
            cfg, **rec.kwargs, sofa_results=results) is True
        assert rec.logged("Skipping bad: no mastered SOFA found")
        assert [j["input"] for j in spies["dfhrtf"].jobs] == [str(m / "good_48000_uneq.sofa")]

    def test_substring_names_each_get_their_own_file(self, spies, tmp_path, synthetic_sofa_file):
        a = synthetic_sofa_file(tmp_path / "P0001.sofa")
        b = synthetic_sofa_file(tmp_path / "P00010.sofa")
        sofa_processor.run_chunks_parallel = OkChunkSpy()
        cfg = make_config([a, b])
        results = {}
        sofa_processor.process_sofa_exports(cfg, **Recorder().kwargs, results=results)

        dfhrtf_processor.process_dfhrtf_exports(
            cfg, **Recorder().kwargs, sofa_results=results)
        names = [os.path.basename(j["input"]) for j in spies["dfhrtf"].jobs]
        assert names == ["P0001_48000_uneq.sofa", "P00010_48000_uneq.sofa"]

    def test_sofa_disabled_uses_raw_inputs(self, spies, tmp_path):
        files = touch_inputs(tmp_path, ["a.sofa", "b.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs) is True
        jobs = spies["dfhrtf"].jobs
        assert [j["input"] for j in jobs] == files
        # 'raw' sr label lands in the rendered text output names
        assert os.path.basename(jobs[0]["text_out_l"]) == "a_raw_L.txt"
        assert os.path.basename(jobs[0]["text_out_r"]) == "a_raw_R.txt"
        assert all(os.path.dirname(j["text_out_l"]) ==
                   os.path.join(str(tmp_path), dfhrtf_processor.DFHRTF_OUTPUT_DIR)
                   for j in jobs)


    @pytest.mark.parametrize("dropdown,expected", [
        ("Variable", "Variable"), ("Hybrid", "Hybrid"), ("1/3", "1-3"), ("1/6", "1-6"),
        ("1/12", "1-12"), ("1/24", "1-24"), ("1/48", "1-48"),
    ])
    def test_smoothing_token_in_dfhrtf_output_names(self, spies, tmp_path,
                                                    dropdown, expected):
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        cfg["dfhrtf"].update({
            "smoothing": dropdown,
            "text_filename": "{filename} {LR} {smoothing}",
            "per_sofa_avg": True,
            "per_sofa_avg_filename": "{filename} avg {smoothing}",
            "dfhrtf_graphs": True,
            "weighted_grid": True,
            "graph_filename": "{graphtype} {filename} {smoothing}",
        })
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs) is True
        job = spies["dfhrtf"].jobs[0]
        names = {k: os.path.basename(job[k]) for k in
                 ("text_out_l", "text_out_r", "text_out_avg",
                  "graph_out", "graph_weighted_out")}
        assert names["text_out_l"] == f"a L {expected}.txt"
        assert names["text_out_r"] == f"a R {expected}.txt"
        assert names["text_out_avg"] == f"a avg {expected}.txt"
        assert names["graph_out"] == f"df a {expected}.png"
        assert names["graph_weighted_out"] == "weighted a.png"
        assert not any("{" in n for n in names.values())

    @pytest.mark.parametrize("template, expected", [
        ("{graphtype} {filename} {smoothing}", "weighted a.png"),
        ("{filename} {tilt} {smoothing}", "a_weighted.png"),
        ("{smoothing}-{tilt} {graphtype} {filename}", "weighted a.png"),
    ])
    def test_weighted_grid_name_drops_smoothing_and_tilt(self, spies, tmp_path,
                                                         template, expected):
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        cfg["dfhrtf"].update({
            "dfhrtf_graphs": False,
            "weighted_grid": True,
            "graph_filename": template,
        })
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs) is True
        job = spies["dfhrtf"].jobs[0]
        assert os.path.basename(job["graph_weighted_out"]) == expected

    def test_global_average_names_carry_smoothing(self, spies, tmp_path, monkeypatch):
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        cfg["dfhrtf"].update({
            "smoothing": "1/12", "avg_all": True, "dfhrtf_graphs": True,
            "avg_filename": "{folder} avg {LR} {smoothing}",
            "avg_graph_filename": "{folder} avg {smoothing}",
        })
        seen = []
        monkeypatch.setattr(dfhrtf_processor, "run_averaging",
                            lambda l, algo, ex, out, *a, **k: seen.append(out) or None)
        rec = Recorder()

        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **rec.kwargs) is True
        assert [os.path.basename(p) for p in seen] == [
            f"{os.path.basename(tmp_path)} avg L 1-12.txt",
            f"{os.path.basename(tmp_path)} avg R 1-12.txt"]


# --------------------------------------------------------------------------- #
# Plotting: no figure leaks (runs inside the worker thread)
# --------------------------------------------------------------------------- #
def test_plot_diffuse_field_closes_its_figure(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from core.plotting import plot_diffuse_field

    plt.close("all")
    freqs = np.logspace(np.log10(20), np.log10(20000), 256)
    val_l = np.sin(np.log10(freqs))
    val_r = val_l * 0.9
    out = tmp_path / "avg.png"

    plot_diffuse_field(freqs, val_l, val_r, str(out), "0.0")

    assert out.exists()
    assert plt.get_fignums() == []


class TestSmoothingProfileHandoff:
    """The settings' profile list reaches the backend as the compact
    --var-smooth-profile string (via the manifest's common section)."""

    def _common(self, spies, tmp_path, monkeypatch, advanced):
        seen = {}
        real = dfhrtf_processor.write_manifest

        def spy(tmp_dir, common, jobs):
            seen.update(common)
            return real(tmp_dir, common, jobs)

        monkeypatch.setattr(dfhrtf_processor, "write_manifest", spy)
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        cfg["dfhrtf"]["advanced"] = advanced
        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **Recorder().kwargs) is True
        return seen

    def test_profile_list_becomes_the_compact_string(self, spies, tmp_path, monkeypatch):
        common = self._common(spies, tmp_path, monkeypatch, {
            "variable_smoothing_profile": [
                {"freq": 500.0, "n": 3.0}, {"freq": 5000.0, "n": 12.0, "gamma": 0.7},
                {"freq": 12000.0, "n": 12.0}],
            "smoothing_window": "flat",
        })
        assert common["var_smooth_profile"] == "500:3,5000:12:0.7,12000:12"
        assert common["smoothing_window"] == "flat"

    @pytest.mark.parametrize("dropdown, arg", [
        ("Variable", "variable"), ("Hybrid", "hybrid"), ("1/24", "24"), ("24", "24")])
    def test_smoothing_dropdown_maps_to_the_backend_value(self, spies, tmp_path, monkeypatch,
                                                          dropdown, arg):
        seen = {}
        real = dfhrtf_processor.write_manifest

        def spy(tmp_dir, common, jobs):
            seen.update(common)
            return real(tmp_dir, common, jobs)

        monkeypatch.setattr(dfhrtf_processor, "write_manifest", spy)
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, sofa_enabled=False)
        cfg["dfhrtf"]["smoothing"] = dropdown
        assert dfhrtf_processor.process_dfhrtf_exports(cfg, **Recorder().kwargs) is True
        assert seen["smoothing"] == arg

    def test_hybrid_settings_reach_the_backend(self, spies, tmp_path, monkeypatch):
        common = self._common(spies, tmp_path, monkeypatch, {
            "hybrid_xover_hz": 6000.0, "hybrid_xover_width_oct": 0.2, "hybrid_tv_weight": 1.0,
            "hybrid_s_factor": 2.0, "hybrid_s_min": 3.0, "hybrid_s_max": 9.0,
            "hybrid_huber_window": 11,
            "hybrid_huber_delta": 0.2, "hybrid_huber_iter": 3,
        })
        assert (common["hybrid_xover_hz"], common["hybrid_xover_width_oct"],
                common["hybrid_tv_weight"], common["hybrid_s_factor"],
                common["hybrid_s_min"], common["hybrid_s_max"],
                common["hybrid_huber_window"], common["hybrid_huber_delta"],
                common["hybrid_huber_iter"]) == (6000.0, 0.2, 1.0, 2.0, 3.0, 9.0, 11, 0.2, 3)

    def test_hybrid_low_mode_reaches_the_backend_and_defaults_to_huber(self, spies, tmp_path, monkeypatch):
        assert self._common(spies, tmp_path, monkeypatch, {"hybrid_low_mode": "spline"})[
            "hybrid_low_mode"] == "spline"
        assert self._common(spies, tmp_path, monkeypatch, {})["hybrid_low_mode"] == "huber"

    def test_reflection_gate_settings_reach_the_backend(self, spies, tmp_path, monkeypatch):
        common = self._common(spies, tmp_path, monkeypatch, {
            "reflection_gate": False, "reflection_gate_ms": 2.5,
            "reflection_gate_fade_in_start_hz": 300.0, "reflection_gate_fade_in_end_hz": 700.0,
            "reflection_gate_fade_out_start_hz": 15000.0, "reflection_gate_fade_out_end_hz": 19000.0,
        })
        assert (common["reflection_gate"], common["reflection_gate_ms"],
                common["reflection_gate_fade_in_start_hz"], common["reflection_gate_fade_in_end_hz"],
                common["reflection_gate_fade_out_start_hz"],
                common["reflection_gate_fade_out_end_hz"]) == (False, 2.5, 300.0, 700.0, 15000.0, 19000.0)

    def test_missing_reflection_gate_settings_fall_back_to_gate_on(self, spies, tmp_path, monkeypatch):
        from core.reflection_gate import ReflectionGateParams
        common = self._common(spies, tmp_path, monkeypatch, {})
        p = ReflectionGateParams()
        assert common["reflection_gate"] is p.enabled is True
        assert common["reflection_gate_ms"] == p.gate_ms

    def test_missing_hybrid_settings_fall_back_to_the_factory_values(self, spies, tmp_path, monkeypatch):
        from core.hybrid_smoothing import HybridParams
        common = self._common(spies, tmp_path, monkeypatch, {})
        p = HybridParams()
        assert common["hybrid_huber_window"] == p.huber_window
        assert common["hybrid_xover_hz"] == p.xover_hz
        assert common["hybrid_huber_iter"] == p.huber_iter

    def test_missing_settings_fall_back_to_the_factory_values(self, spies, tmp_path, monkeypatch):
        from core.smoothing import SmoothingParams, format_profile
        common = self._common(spies, tmp_path, monkeypatch, {})
        assert common["var_smooth_profile"] == format_profile(SmoothingParams().points)
        assert common["smoothing_window"] == SmoothingParams().window


@pytest.mark.parametrize("value, shown", [
    ("Variable", "Variable"),   # GUI dropdown value
    ("variable", "Variable"),   # backend CLI value
    ("1/24", "1/24"),           # GUI dropdown value
    ("24", "1/24"),             # backend CLI value
    ("Hybrid", "Hybrid"),       # GUI dropdown value
    ("hybrid", "Hybrid"),       # backend CLI value
])
def test_graph_subtitle_names_smoothing_like_the_dropdown(value, shown):
    from core.plotting import graph_subtitle

    assert graph_subtitle(0.0, value) == f"Spectral Tilt: 0.0 dB/oct; Smoothing: {shown}"


def test_graph_subtitle_names_hybrid_modes_without_an_s():
    from core.plotting import graph_subtitle
    assert graph_subtitle(0.0, "hybrid", hybrid_s=None, hybrid_low_mode="huber").endswith(
        "Smoothing: Hybrid (robust, full range)")
    assert graph_subtitle(0.0, "hybrid", hybrid_low_mode="none").endswith("Smoothing: Hybrid (HF only)")
    assert graph_subtitle(0.0, "hybrid", hybrid_low_mode="spline").endswith("Smoothing: Hybrid")
    assert graph_subtitle(0.0, "hybrid", hybrid_s=(9.4, 9.0), hybrid_low_mode="spline").endswith(
        "Smoothing: Hybrid (s L 9.4, R 9.0)")


def test_graph_subtitle_without_smoothing_is_tilt_only():
    from core.plotting import graph_subtitle

    assert graph_subtitle("-1.0") == "Spectral Tilt: -1.0 dB/oct"


@pytest.mark.parametrize("value, window, shown", [
    ("Variable", "gaussian", "Variable (Gaussian)"),
    ("variable", "flat", "Variable (Flat)"),
    ("1/24", "gaussian", "1/24 (Gaussian)"),
    ("24", "flat", "1/24 (Flat)"),
    ("Hybrid", "gaussian", "Hybrid"),   # the window only shapes Hybrid's first stage
    ("hybrid", "flat", "Hybrid"),
])
def test_graph_subtitle_names_the_window_when_given(value, window, shown):
    from core.plotting import graph_subtitle

    assert graph_subtitle(0.0, value, window) == f"Spectral Tilt: 0.0 dB/oct; Smoothing: {shown}"


def test_graph_subtitle_shows_hybrid_s_per_ear_to_one_decimal():
    from core.plotting import graph_subtitle

    assert (graph_subtitle(0.0, "hybrid", "gaussian", (9.43, 8.96))
            == "Spectral Tilt: 0.0 dB/oct; Smoothing: Hybrid (s L 9.4, R 9.0)")
    assert graph_subtitle(0.0, "Hybrid", None, (4.0, 12.0)).endswith("Hybrid (s L 4.0, R 12.0)")


def test_graph_subtitle_hybrid_without_s_stays_plain():
    """Averaged graphs (no single s) and filenames/{smoothing} keep plain 'Hybrid'."""
    from core.plotting import graph_subtitle, smoothing_display_name

    assert graph_subtitle(0.0, "Hybrid", "gaussian") == "Spectral Tilt: 0.0 dB/oct; Smoothing: Hybrid"
    assert smoothing_display_name("Hybrid") == "Hybrid"


def test_hybrid_s_is_ignored_for_non_hybrid_smoothing():
    from core.plotting import smoothing_display_name

    assert smoothing_display_name("Variable", "gaussian", (9.0, 9.0)) == "Variable (Gaussian)"


class TestSofaRigProfileHandoff:
    """sofa.advanced.rig_correction / hutubs_14k7_repair reach generate_sofa.py
    through the manifest's common section, on when absent."""

    def _common(self, tmp_path, monkeypatch, advanced):
        seen = {}
        real = sofa_processor.write_manifest

        def spy(tmp_dir, common, jobs):
            seen.update(common)
            return real(tmp_dir, common, jobs)

        monkeypatch.setattr(sofa_processor, "write_manifest", spy)
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, dfhrtf_enabled=False)
        cfg["sofa"]["advanced"] = advanced
        assert sofa_processor.process_sofa_exports(cfg, **Recorder().kwargs) is True
        return seen

    def test_settings_reach_the_backend(self, tmp_path, monkeypatch):
        common = self._common(tmp_path, monkeypatch,
                              {"rig_correction": True, "hutubs_14k7_repair": True})
        assert common["rig_correction"] is True and common["hutubs_14k7_repair"] is True

    def test_each_option_is_independent(self, tmp_path, monkeypatch):
        common = self._common(tmp_path, monkeypatch, {"rig_correction": False, "hutubs_14k7_repair": True})
        assert common["rig_correction"] is False and common["hutubs_14k7_repair"] is True

    def test_missing_settings_fall_back_to_on(self, tmp_path, monkeypatch):
        common = self._common(tmp_path, monkeypatch, {})
        assert common["rig_correction"] is True and common["hutubs_14k7_repair"] is True


class TestSofaLfModeHandoff:
    """sofa.lf_mode / xover_auto / xover_per_direction reach generate_sofa.py through the
    manifest's common section; the fallbacks are the factory defaults."""

    def _common(self, tmp_path, monkeypatch, sofa_extra):
        seen = {}
        real = sofa_processor.write_manifest

        def spy(tmp_dir, common, jobs):
            seen.update(common)
            return real(tmp_dir, common, jobs)

        monkeypatch.setattr(sofa_processor, "write_manifest", spy)
        files = touch_inputs(tmp_path, ["a.sofa"])
        cfg = make_config(files, dfhrtf_enabled=False)
        cfg["sofa"].update(sofa_extra)
        assert sofa_processor.process_sofa_exports(cfg, **Recorder().kwargs) is True
        return seen

    def test_settings_reach_the_backend(self, tmp_path, monkeypatch):
        c = self._common(tmp_path, monkeypatch, {"lf_mode": "Single curve", "xover_auto": False,
                                                 "xover_per_direction": 420.0})
        assert (c["lf_mode"], c["lf_crossover_auto"], c["lf_crossover_per_direction"]) == \
            ("Single curve", False, 420.0)

    def test_missing_settings_fall_back_to_the_factory_defaults(self, tmp_path, monkeypatch):
        from core.config import load_defaults
        d = load_defaults()["sofa"]
        c = self._common(tmp_path, monkeypatch, {})
        assert (c["lf_mode"], c["lf_crossover_auto"], c["lf_crossover_per_direction"]) == \
            (d["lf_mode"], d["xover_auto"], d["xover_per_direction"])


class TestSofaHrirGateHandoff(TestSofaRigProfileHandoff):
    """sofa.advanced.hrir_reflection_gate reaches generate_sofa.py through the manifest's
    common section, off when absent."""

    def test_setting_reaches_the_backend(self, tmp_path, monkeypatch):
        assert self._common(tmp_path, monkeypatch, {"hrir_reflection_gate": True})["hrir_reflection_gate"] is True
        assert self._common(tmp_path, monkeypatch, {"hrir_reflection_gate": False})["hrir_reflection_gate"] is False

    def test_missing_setting_falls_back_to_off(self, tmp_path, monkeypatch):
        assert self._common(tmp_path, monkeypatch, {})["hrir_reflection_gate"] is False

    test_each_option_is_independent = None          # inherited rig tests are not repeated
    test_missing_settings_fall_back_to_on = None
