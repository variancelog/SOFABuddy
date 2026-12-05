"""The steps-1-6 reuse cache in generate_sofa.master_sofa must be invisible:
mastering the uneq then dfeq variant through a shared cache has to give
exactly the same files as two independent master_sofa calls."""
import json

import numpy as np
import pytest
import sofar as sf

from core.scripts import generate_sofa as gs
from core.scripts.generate_sofa import master_sofa

CASES = {
    "plain": {},
    "lf_harmonize_ild": dict(lf_extend=True, harmonize_radius=True,
                             target_radius=1.2, ild_fix=True),
}


def _read(path):
    s = sf.read_sofa(str(path), verbose=False)
    return np.asarray(s.Data_IR), np.asarray(s.SourcePosition), float(s.Data_SamplingRate)


@pytest.mark.parametrize("name", list(CASES))
def test_cached_variants_equal_independent_calls(name, synthetic_sofa, sofa_args,
                                                 tmp_path, capsys):
    synthetic_sofa = synthetic_sofa()
    args = sofa_args(**CASES[name])
    ref, cached = {}, {}
    for dfeq in (False, True):
        p = tmp_path / f"ref_{dfeq}.sofa"
        master_sofa(synthetic_sofa, 44100, dfeq, str(p), args)
        ref[dfeq] = _read(p)
    ref_out = capsys.readouterr().out

    cache = {}
    for dfeq in (False, True):
        p = tmp_path / f"cached_{dfeq}.sofa"
        master_sofa(synthetic_sofa, 44100, dfeq, str(p), args, _prep_cache=cache)
        cached[dfeq] = _read(p)
    cached_out = capsys.readouterr().out

    for dfeq in (False, True):
        for a, b in zip(ref[dfeq], cached[dfeq]):
            assert np.array_equal(a, b)
    # reuse must not change the printed step lines either (bar the file names)
    norm = lambda s: s.replace("cached_", "ref_")
    assert norm(cached_out) == ref_out

    # a different samplerate invalidates the entry; the source is never mutated
    before = np.array(synthetic_sofa.Data_IR)
    p = tmp_path / "fs48.sofa"
    master_sofa(synthetic_sofa, 48000, True, str(p), args, _prep_cache=cache)
    assert cache["fs"] == 48000
    assert np.array_equal(before, synthetic_sofa.Data_IR)


def test_manifest_per_job_lengths_share_prep_and_match_independent_calls(
        synthetic_sofa, sofa_args, tmp_path, monkeypatch, capsys):
    """Jobs in one manifest may carry their own hrir_length/processing_length
    (Auto length). The input is read once, each (rate, lengths) prep is built
    once for its uneq+dfeq pair, and every output equals an independent call."""
    src = synthetic_sofa()
    common = vars(sofa_args())
    plan = [(44100, 128, 512), (96000, 256, 512), (96000, 1024, 1024)]
    jobs = [{"input": str(tmp_path / "in.sofa"), "output": str(tmp_path / f"m_{fs}_{n}_{d}.sofa"),
             "target_fs": fs, "dfeq": d, "hrir_length": n, "processing_length": p}
            for fs, n, p in plan for d in (False, True)]
    (tmp_path / "in.sofa").write_bytes(b"")
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"common": common, "jobs": jobs}), encoding="utf-8")

    reads, preps = [], []
    monkeypatch.setattr(gs, "read_and_correct", lambda path, args: reads.append(path) or src)
    real_prep = gs._prepare_master_logged
    monkeypatch.setattr(gs, "_prepare_master_logged",
                        lambda raw, fs, args: preps.append((fs, args.processing_length))
                        or real_prep(raw, fs, args))
    assert gs.run_manifest(str(m)) == 0
    assert capsys.readouterr().out.count("[JOB OK]") == len(jobs)
    assert len(reads) == 1
    assert preps == [(44100, 512), (96000, 512), (96000, 1024)]

    for fs, n, p in plan:
        for d in (False, True):
            ref = tmp_path / f"ref_{fs}_{n}_{d}.sofa"
            master_sofa(src, fs, d, str(ref),
                        sofa_args(**dict(common, hrir_length=n, processing_length=p)))
            got = _read(tmp_path / f"m_{fs}_{n}_{d}.sofa")
            assert got[0].shape[-1] == n
            for a, b in zip(_read(ref), got):
                assert np.array_equal(a, b)
