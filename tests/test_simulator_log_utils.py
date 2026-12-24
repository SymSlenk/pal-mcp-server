"""The simulator's log reader scopes assertions to the current run.

``get_server_logs_since`` used to ignore its argument and return both whole log
files, so a scenario's log-based checks could pass on lines an earlier run wrote.
"""

from simulator_tests.log_utils import LogUtils

LOG = (
    "2026-11-28 14:19:26,303 - server - INFO - old run\n"
    "2026-11-28 14:20:00,000 - server - ERROR - boundary\n"
    "Traceback (most recent call last):\n"
    "  continuation line of the boundary entry\n"
    "2026-11-28 14:20:01,500 - server - INFO - new run\n"
)


def test_filters_to_entries_at_or_after_cutoff(tmp_path, monkeypatch):
    main = tmp_path / "mcp_server.log"
    main.write_text(LOG)
    monkeypatch.setattr(LogUtils, "MAIN_LOG_FILE", str(main))
    monkeypatch.setattr(LogUtils, "ACTIVITY_LOG_FILE", str(tmp_path / "missing.log"))

    logs = LogUtils.get_server_logs_since("2026-11-28T14:20:00")

    assert "old run" not in logs
    assert "boundary" in logs
    assert "continuation line" in logs
    assert "new run" in logs
    assert LogUtils.get_server_logs_since(None).count("\n") >= LOG.count("\n")


def test_millisecond_cutoff_drops_an_earlier_entry_in_the_same_second(tmp_path, monkeypatch):
    main = tmp_path / "mcp_server.log"
    main.write_text(LOG)
    monkeypatch.setattr(LogUtils, "MAIN_LOG_FILE", str(main))
    monkeypatch.setattr(LogUtils, "ACTIVITY_LOG_FILE", str(tmp_path / "missing.log"))

    logs = LogUtils.get_server_logs_since("2026-11-28T14:19:26.304")

    assert "old run" not in logs
    assert "boundary" in logs
    assert "old run" in LogUtils.get_server_logs_since("2026-11-28T14:19:26.303")
