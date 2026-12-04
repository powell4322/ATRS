import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def e00(monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "scripts"))
    monkeypatch.chdir(repo)
    import run_v2_e00
    return run_v2_e00


def test_e00_inherits_the_frozen_pair_and_rejects_changed_inputs(e00, tmp_path):
    cfg = e00._configuration(str(e00.CONFIG))
    display = json.loads(e00.BASE.read_bytes())
    pair = e00.matched_pair(e00.PAIR, cfg, display)
    assert (pair["dfme"]["epochs"], pair["fixed_epochs"], pair["validation_every"]) == (100, [80, 100], 20)
    assert len(pair["initial_items"]) == 1000
    assert pair["cells"]["random_split"]["snapshots"]["100"]["steps"] == 155500
    assert set(e00.historical_endpoints(display)) == {"random_split", "constrained_a_plus_b"}
    cfg["attacks"]["dfme"]["epochs"] = 99
    with pytest.raises(ValueError, match="experiment settings"):
        e00.matched_pair(e00.PAIR, cfg, display)
    tampered = tmp_path / "pair_manifest.json"
    tampered.write_bytes(e00.PAIR.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        e00.matched_pair(tampered, cfg, display)


def test_e00_preflight_blocks_on_missing_teacher(e00, tmp_path, monkeypatch, capsys):
    cfg = e00._configuration(str(e00.CONFIG))
    cfg["_teacher_run_root"] = str(tmp_path)
    monkeypatch.setattr(e00, "_configuration", lambda _: cfg)
    monkeypatch.setattr(e00, "_configured_split", lambda _: SimpleNamespace())
    monkeypatch.setattr(sys, "argv", ["e00", "--mode", "check"])
    with pytest.raises(SystemExit) as error:
        e00.main()
    assert error.value.code == 1
    assert "E00 BLOCKED | missing or mismatched frozen teacher:" in capsys.readouterr().err


def test_e00_refuses_existing_output(e00, tmp_path, monkeypatch, capsys):
    report = tmp_path / "scores.json"
    report.write_text("existing scores", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["e00", "--mode", "formal", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        e00.main()
    assert error.value.code == 2
    assert "output directory already exists" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == "existing scores"
