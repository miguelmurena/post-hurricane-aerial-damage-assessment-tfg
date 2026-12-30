"""CLI messages must remain usable by both terminal users and scripts."""
import io
import json
import logging
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from uavdamage import check_research_snapshot
from uavdamage._logging import get_logger
from uavdamage.validity import validate_yolov8_uav_final_event_seal as seal


def test_redirected_streams_and_progress():
    logger = get_logger("uavdamage.example")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err), patch.object(out, "flush") as flush:
        logger.info("Starting… %s%%", 50, extra={"end": "", "flush": True})
        flush.assert_called_once_with()
        logger.info("")
        logger.warning("Skipping %s", "α")
        logger.error("STOPPED: %s", "test", extra={"stderr": True})
    assert out.getvalue() == "Starting… 50%\nSkipping α\n"
    assert err.getvalue() == "STOPPED: test\n"


def test_repeated_logger_lookup_does_not_duplicate_or_propagate():
    out = io.StringIO()
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    with redirect_stdout(out), patch.object(root, "handle") as root_handle:
        logger = get_logger("example")
        assert logger is get_logger("example")
        logger.debug("quiet")
        logger.info("once")
        root_handle.assert_not_called()
    assert root.handlers == old_handlers
    assert out.getvalue() == "once\n"


def test_seal_stdout_matches_json_file(tmp_path, capsys, monkeypatch):
    destination = tmp_path / "audit.json"
    monkeypatch.setattr("sys.argv", ["seal", "--output", str(destination)])
    assert seal.main() == 0
    out, err = capsys.readouterr()
    assert not err
    assert out == destination.read_text(encoding="utf-8")
    assert out.endswith("}\n")
    assert json.loads(out)["source_data_reads"] == 0


def test_snapshot_failure_reports_to_stderr_and_keeps_exit_code(capsys, monkeypatch):
    monkeypatch.setattr(check_research_snapshot, "MODULES", ("broken.py",))
    monkeypatch.setattr(check_research_snapshot.subprocess, "run", Mock(return_value=Mock(returncode=1)))
    assert check_research_snapshot.main() == 1
    out, err = capsys.readouterr()
    assert out == "\nChecking broken.py\n"
    assert err == "\nFailed modules: broken.py\n"
