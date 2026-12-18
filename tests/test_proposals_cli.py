import json

import pytest

from adcagent.cli import main
from adcagent.proposals import ProposalStore


def _result():
    return {"model": "m", "prompt_version": "1", "trace": [{"tool": "x"}],
            "proposals": [{"proposal_id": "prop-1", "architecture": "sar", "summary": "s",
                           "metrics": {"dr_db": 66.0, "power_w": 1e-6}}]}


def test_record_list_and_decide(tmp_path):
    store = ProposalStore(tmp_path)
    [pid] = store.record_run("run-1", "prompt", _result())
    assert store.list()[0]["status"] == "pending_approval"
    store.decide(pid, "approve", by="designer", note="ok")
    assert store.list()[0]["status"] == "approved"
    store.decide(pid, "reject", by="designer", note="changed my mind")
    assert store.list()[0]["status"] == "rejected"  # latest decision wins


def test_log_is_append_only(tmp_path):
    store = ProposalStore(tmp_path)
    [pid] = store.record_run("run-1", "p", _result())
    before = store.decisions_path.read_text() if store.decisions_path.exists() else ""
    store.decide(pid, "approve", by="a")
    store.decide(pid, "reject", by="b")
    after = store.decisions_path.read_text()
    assert after.startswith(before) and len(after.splitlines()) == 2


def test_decide_validates(tmp_path):
    store = ProposalStore(tmp_path)
    [pid] = store.record_run("run-1", "p", _result())
    with pytest.raises(KeyError):
        store.decide("run-9/prop-1", "approve", by="a")
    with pytest.raises(ValueError):
        store.decide(pid, "maybe", by="a")
    with pytest.raises(ValueError):
        store.decide(pid, "approve", by="  ")


def test_cli_translate_by_case(capsys):
    assert main(["translate", "--case", "audio-hifi"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["architecture"] == "dsm" and out["osr"] == 256


def test_cli_translate_incomplete_spec_exits_2(capsys):
    assert main(["translate", "--bw", "1e6"]) == 2
    assert "missing" in capsys.readouterr().err


def test_cli_decide_unknown_proposal(tmp_path, capsys):
    assert main(["decide", "nope/prop-1", "approve", "--by", "me", "--runs", str(tmp_path)]) == 2


def test_regrade_writes_a_new_file_and_keeps_the_original(tmp_path):
    import json
    import shutil
    from pathlib import Path

    from adcagent.cli import regrade_file
    from adcagent.evaluate import load_cases

    src = Path(__file__).parents[1] / "results" / "agent_eval_20261217-195328.json"
    run = tmp_path / src.name
    shutil.copy(src, run)
    before = run.read_text(encoding="utf-8")
    out = regrade_file(run, load_cases())
    assert run.read_text(encoding="utf-8") == before
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["regraded_from"]["failed"] == ["ultrasound-clock-limited"]
    assert data["summary"]["failed"] == [] and data["summary"]["pass_rate"] == 1.0
    assert all(r["grade"]["passed"] for r in data["records"])


def test_regrade_refuses_a_run_with_unknown_cases(tmp_path):
    import json

    import pytest

    from adcagent.cli import regrade_file
    from adcagent.evaluate import load_cases

    run = tmp_path / "run.json"
    run.write_text(json.dumps({"summary": {"pass_rate": 1.0},
                               "records": [{"case": "no-such-case", "result": {},
                                            "grade": {"passed": True}}]}))
    with pytest.raises(SystemExit, match="no-such-case"):
        regrade_file(run, load_cases())
