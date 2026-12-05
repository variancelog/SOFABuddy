"""Auto/Manual HRIR output length: the table, the migration, the per-job length
reaching the backend manifest, and the SOFA tab controls."""
import json

import pytest

from core import config as C
from core import sofa_processor
from core.hrir_length import auto_hrir_length, resolve_hrir_length
from tests.test_processors import Recorder, make_config, touch_inputs, spies  # noqa: F401


# --- table / resolver -------------------------------------------------------
@pytest.mark.parametrize("fs, n", [(44100, 512), (48000, 512), (96000, 1024)])
def test_auto_table(fs, n):
    assert auto_hrir_length(fs) == n


def test_resolver_auto_ignores_manual_value():
    assert resolve_hrir_length("Auto", 384, 48000) == 512
    assert resolve_hrir_length("Auto", 384, 96000) == 1024


def test_resolver_manual_ignores_rate():
    assert resolve_hrir_length("Manual", 384, 48000) == 384
    assert resolve_hrir_length("Manual", 384.0, 96000) == 384


# --- migration --------------------------------------------------------------
def _load(tmp_path, sofa, version=2):
    p = tmp_path / "user_settings.json"
    p.write_text(json.dumps({"schema_version": version, "sofa": sofa}), encoding="utf-8")
    return C.load_merged(str(p), [])[0]["sofa"]


def test_schema_version_bumped_and_default_is_auto():
    assert C.SCHEMA_VERSION >= 3
    assert C.load_defaults()["sofa"]["hrir_length_mode"] == "Auto"


def test_old_file_with_default_length_becomes_auto(tmp_path):
    s = _load(tmp_path, {"hrir_length": 256.0})
    assert s["hrir_length_mode"] == "Auto" and s["hrir_length"] == 256.0


def test_old_file_without_length_becomes_auto(tmp_path):
    assert _load(tmp_path, {"xover": 900.0})["hrir_length_mode"] == "Auto"


def test_old_file_with_changed_length_keeps_it_as_manual(tmp_path):
    s = _load(tmp_path, {"hrir_length": 384.0})
    assert s["hrir_length_mode"] == "Manual" and s["hrir_length"] == 384.0


def test_current_version_file_is_not_remigrated(tmp_path):
    s = _load(tmp_path, {"hrir_length": 384.0, "hrir_length_mode": "Auto"}, version=3)
    assert s["hrir_length_mode"] == "Auto"


def _load_adv(tmp_path, adv, version):
    p = tmp_path / "user_settings.json"
    p.write_text(json.dumps({"schema_version": version, "sofa": {"advanced": adv}}), encoding="utf-8")
    return C.load_merged(str(p), [])[0]["sofa"]["advanced"]


def test_v3_file_with_old_default_onset_buffer_moves_to_64(tmp_path):
    assert C.SCHEMA_VERSION == 4
    assert C.load_defaults()["sofa"]["advanced"]["onset_buffer"] == 64
    assert _load_adv(tmp_path, {"onset_buffer": 32}, 3)["onset_buffer"] == 64


def test_v3_file_with_custom_onset_buffer_keeps_it(tmp_path):
    assert _load_adv(tmp_path, {"onset_buffer": 48}, 3)["onset_buffer"] == 48


def test_older_files_also_get_onset_buffer_64(tmp_path):
    assert _load_adv(tmp_path, {"onset_buffer": 32}, 2)["onset_buffer"] == 64
    assert _load_adv(tmp_path, {"onset_buffer": 32}, 1)["onset_buffer"] == 64


def test_v4_file_with_32_is_not_remigrated(tmp_path):
    assert _load_adv(tmp_path, {"onset_buffer": 32}, 4)["onset_buffer"] == 32


def test_invalid_mode_reverts_to_default():
    cfg = C.load_defaults()
    cfg["sofa"]["hrir_length_mode"] = "Banana"
    out, warns = C.validate(cfg)
    assert out["sofa"]["hrir_length_mode"] == "Auto" and warns


# --- backend ----------------------------------------------------------------
def _run(spies, tmp_path, monkeypatch, **sofa_over):
    """Run the processor, capturing each chunk's manifest 'common' + jobs before cleanup."""
    seen = []
    real = sofa_processor.write_manifest

    def spy(tmp_dir, common, jobs):
        seen.append((common, jobs))
        return real(tmp_dir, common, jobs)

    monkeypatch.setattr(sofa_processor, "write_manifest", spy)
    files = touch_inputs(tmp_path, ["a.sofa"])
    cfg = make_config(files, samplerates=(48000, 96000), **{})
    cfg["sofa"].update(sofa_over)
    assert sofa_processor.process_sofa_exports(cfg, **Recorder().kwargs) is True
    return seen


def _jobs(seen):
    return [j for _, jobs in seen for j in jobs]


def test_auto_passes_512_for_48k_and_1024_for_96k(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Auto", hrir_length=256)
    by_fs = {j["target_fs"]: j["hrir_length"] for j in _jobs(seen)}
    assert by_fs == {48000: 512, 96000: 1024}
    assert all(j["processing_length"] >= j["hrir_length"] for j in _jobs(seen))
    # both lengths travel in one manifest; 'common' keeps the base values
    assert len(seen) == 1
    assert seen[0][0]["processing_length"] == 2048


def test_manual_passes_the_manual_value_for_every_rate(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Manual", hrir_length=384)
    assert {j["hrir_length"] for j in _jobs(seen)} == {384}
    assert len(seen) == 1


def test_length_above_processing_length_raises_it(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Manual", hrir_length=1024,
                advanced={"processing_length": 512})
    assert all(j["processing_length"] == 1024 for j in _jobs(seen))
    assert seen[0][0]["processing_length"] == 512


def test_auto_mixed_rates_read_each_input_once_per_chunk(spies, tmp_path, monkeypatch):
    """Auto + 48k/96k used to chunk each length separately, so every input was
    read twice. Feed the real manifests to run_manifest and count the reads."""
    from core.scripts import generate_sofa as gs
    seen = []
    real = sofa_processor.write_manifest
    monkeypatch.setattr(sofa_processor, "write_manifest",
                        lambda d, c, j: (seen.append((c, j)), real(d, c, j))[1])
    files = touch_inputs(tmp_path, ["a.sofa", "b.sofa", "c.sofa"])
    cfg = make_config(files, samplerates=(44100, 48000, 96000), dfeq=True)
    cfg["sofa"].update(hrir_length_mode="Auto")
    cfg["processing"]["chunk_size"] = 64
    rec = Recorder()
    assert sofa_processor.process_sofa_exports(cfg, **rec.kwargs) is True
    assert rec.logged("HRIR length 512, 1024.")

    reads, calls = [], []
    monkeypatch.setattr(gs, "read_and_correct", lambda path, args: reads.append(path) or object())
    monkeypatch.setattr(gs, "master_sofa", lambda raw, fs, dfeq, out, args, _prep_cache=None:
                        calls.append((fs, args)))
    for i, (common, jobs) in enumerate(seen):
        m = tmp_path / f"m{i}.json"
        m.write_text(json.dumps({"common": common, "jobs": jobs}), encoding="utf-8")
        assert gs.run_manifest(str(m)) == 0
    assert len(seen) == 1                   # 18 jobs, chunk size 64: one chunk
    assert sorted(reads) == sorted(files)   # so one read per input
    assert len(calls) == 3 * 3 * 2
    for fs, args in calls:
        assert args.hrir_length == (1024 if fs == 96000 else 512)
        assert args.processing_length == 2048
    # one namespace object per distinct length, so the prep cache can match on identity
    assert len({id(a) for _, a in calls}) == 2


# --- UI ---------------------------------------------------------------------
@pytest.mark.qt
def test_ui_default_is_auto_with_disabled_slider(qtbot):
    from ui.tabs import SofaTab
    tab = SofaTab()
    qtbot.addWidget(tab)
    assert tab.get_config()["hrir_length_mode"] == "Auto"
    assert not tab.slider_length.isEnabled() or not tab.container.isEnabled()
    assert tab.dd_length_mode.get_value() == "Auto"


@pytest.mark.qt
def test_ui_slider_enabled_state_follows_mode(qtbot):
    from ui.tabs import SofaTab
    tab = SofaTab()
    qtbot.addWidget(tab)
    tab.set_config({"enabled": True, "hrir_length_mode": "Auto"})
    assert not tab.slider_length.isEnabled()
    tab.set_config({"enabled": True, "hrir_length_mode": "Manual", "hrir_length": 384})
    assert tab.slider_length.isEnabled()
    assert tab.slider_length.label_widget.text() == "Samples: 384"


@pytest.mark.qt
def test_ui_auto_display_tracks_ticked_rates(qtbot):
    from ui.tabs import SofaTab
    tab = SofaTab()
    qtbot.addWidget(tab)
    tab.set_config({"enabled": True, "samplerates": [48000], "hrir_length_mode": "Auto"})
    text = lambda: tab.slider_length.label_widget.text()
    assert text() == "Samples: 512"
    tab.btn_sr_96k.setChecked(True)
    assert text() == "Samples: 512 · 1024"
    tab.btn_sr_48k.setChecked(False)
    tab.btn_sr_96k.setChecked(False)
    assert text() == "Samples: —"
    tab.btn_sr_44k.setChecked(True)
    assert text() == "Samples: 512"
    tab.dd_length_mode.set_value("Manual")
    tab._sync_length_widgets()
    assert text() == "Samples: 256"


@pytest.mark.qt
def test_ui_mode_change_by_user_updates_slider(qtbot):
    from ui.tabs import SofaTab
    tab = SofaTab()
    qtbot.addWidget(tab)
    tab.set_config({"enabled": True, "hrir_length_mode": "Auto"})
    tab.dd_length_mode.setCurrentIndex(1)
    assert tab.slider_length.isEnabled()
    assert tab.get_config()["hrir_length_mode"] == "Manual"


@pytest.mark.qt
@pytest.mark.parametrize("mode, length", [("Auto", 256.0), ("Manual", 384.0)])
def test_ui_config_round_trip(qtbot, mode, length):
    from ui.tabs import SofaTab
    tab = SofaTab()
    qtbot.addWidget(tab)
    tab.set_config({"hrir_length_mode": mode, "hrir_length": length})
    cfg = tab.get_config()
    assert (cfg["hrir_length_mode"], cfg["hrir_length"]) == (mode, length)
