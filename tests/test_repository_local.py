"""The local JSONL store is shared by the API and worker processes."""
from __future__ import annotations

import json

import pytest

from app.db.supabase_client import TradeRepository


@pytest.fixture
def repository(tmp_path):
    repo = TradeRepository.__new__(TradeRepository)
    repo.settings = None
    repo.base_path = tmp_path
    repo.client = None
    return repo


def test_runtime_state_round_trip_leaves_no_temp_file(repository, tmp_path):
    repository.write_runtime_state("controls", {"kill_switch": True})
    repository.write_runtime_state("worker_status", {"last_error": None})

    assert repository.read_runtime_state("controls") == {"kill_switch": True}
    assert repository.read_runtime_state("worker_status") == {"last_error": None}
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_runtime_state_write_keeps_previous_state(repository, monkeypatch):
    repository.write_runtime_state("controls", {"kill_switch": True})

    def exploding_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr("app.db.supabase_client.os.replace", exploding_replace)
    with pytest.raises(OSError):
        repository.write_runtime_state("controls", {"kill_switch": False})
    monkeypatch.undo()

    # The original file was never truncated, so the kill switch is still on.
    assert repository.read_runtime_state("controls") == {"kill_switch": True}


def test_updatable_tables_get_sequential_local_ids(repository):
    repository.submit_external_signal({"symbol": "AAPL", "direction": "long", "source": "a"})
    repository.submit_external_signal({"symbol": "AAPL", "direction": "short", "source": "b"})

    ids = [row["_local_id"] for row in repository.pending_external_signals("AAPL")]
    assert ids == [1, 2]


def test_append_only_tables_skip_local_ids(repository):
    repository.log_prediction({"symbol": "AAPL", "direction": "long"})

    assert "_local_id" not in repository.recent_predictions()[0]


def test_marking_signals_consumed_keeps_other_rows(repository):
    repository.submit_external_signal({"symbol": "AAPL", "direction": "long", "source": "a"})
    repository.submit_external_signal({"symbol": "AAPL", "direction": "short", "source": "b"})

    repository.mark_signals_consumed([1])

    pending = repository.pending_external_signals("AAPL")
    assert [row["source"] for row in pending] == ["b"]
    assert len(repository.list_external_signals()) == 2


def test_decision_memory_outcome_update_is_persisted(repository):
    repository.store_decision_memory({"symbol": "AAPL", "trade_date": "2024-01-03", "status": "pending"})
    entry = repository.pending_decision_memory("AAPL")[0]

    repository.update_decision_memory_outcome(entry, {"status": "resolved", "decision_alpha": 0.02})

    assert repository.pending_decision_memory("AAPL") == []
    resolved = repository.recent_decision_memory(symbol="AAPL")
    assert resolved[0]["decision_alpha"] == pytest.approx(0.02)


def test_torn_line_does_not_break_reads(repository, tmp_path):
    repository.log_prediction({"symbol": "AAPL", "direction": "long"})
    with (tmp_path / "predictions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"symbol": "MSFT", "direc')

    rows = repository.recent_predictions()

    assert [row["symbol"] for row in rows] == ["AAPL"]
    assert json.loads((tmp_path / "predictions.jsonl").read_text().splitlines()[0])["symbol"] == "AAPL"
