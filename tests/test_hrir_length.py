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
    assert C.SCHEMA_VERSION == 3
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


def test_auto_passes_512_for_48k_and_1024_for_96k(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Auto", hrir_length=256)
    by_fs = {}
    for common, jobs in seen:
        for j in jobs:
            by_fs[j["target_fs"]] = common["hrir_length"]
    assert by_fs == {48000: 512, 96000: 1024}
    assert all(c["processing_length"] >= c["hrir_length"] for c, _ in seen)


def test_manual_passes_the_manual_value_for_every_rate(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Manual", hrir_length=384)
    assert {c["hrir_length"] for c, _ in seen} == {384}
    assert len(seen) == 1       # one length: same chunking as before


def test_length_above_processing_length_raises_it(spies, tmp_path, monkeypatch):
    seen = _run(spies, tmp_path, monkeypatch, hrir_length_mode="Manual", hrir_length=1024,
                advanced={"processing_length": 512})
    assert all(c["processing_length"] == 1024 for c, _ in seen)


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
