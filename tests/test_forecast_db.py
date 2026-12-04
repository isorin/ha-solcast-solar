"""Tests for incremental SQLite forecast storage."""

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from custom_components.solcast_solar.const import ESTIMATE, ESTIMATE10, ESTIMATE90, FORECASTS, LAST_UPDATED, PERIOD_START, SITE_INFO
from custom_components.solcast_solar.forecast_db import ForecastDatabase


@pytest.fixture
def forecast_data() -> dict[str, Any]:
    """Return records spanning several dates and both forecast sites."""
    now = datetime(2026, 12, 4, tzinfo=UTC)
    return {
        LAST_UPDATED: now,
        SITE_INFO: {
            "site-a": {
                FORECASTS: [
                    {PERIOD_START: now - timedelta(days=30), ESTIMATE: 0.1},
                    {PERIOD_START: now - timedelta(days=10), ESTIMATE: 0.3},
                    {PERIOD_START: now, ESTIMATE: 2.5, ESTIMATE10: 1.5, ESTIMATE90: 3.5},
                ]
            },
            "site-b": {FORECASTS: [{PERIOD_START: now, ESTIMATE: 1, ESTIMATE10: None, "extra": "legacy"}]},
            "empty-site": {"label": "Preserve site metadata", FORECASTS: []},
        },
    }


def test_commit_only_changed_forecasts(tmp_path: Path, forecast_data: dict[str, Any]) -> None:
    """Save new and changed periods, expire rows, and leave old records untouched."""
    path = tmp_path / "solcast.sqlite3"
    database = ForecastDatabase(path)
    assert database.load() is None
    database.save(forecast_data)
    assert ForecastDatabase(path).load() == forecast_data

    # An UPDATE of an unchanged record would now fail even if the data is identical.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TRIGGER protect_old_forecast BEFORE UPDATE ON forecast
            WHEN OLD.estimate = 0.3
            BEGIN SELECT RAISE(ABORT, 'unexpected rewrite of old forecast'); END
        """)
    records = forecast_data[SITE_INFO]["site-a"][FORECASTS]
    del records[0]
    records[-1][ESTIMATE] = 4.0
    records.append({PERIOD_START: forecast_data[LAST_UPDATED] + timedelta(minutes=30), ESTIMATE: 1.2})
    del forecast_data[SITE_INFO]["site-b"]
    forecast_data[LAST_UPDATED] += timedelta(hours=2)
    database.save(forecast_data)
    assert ForecastDatabase(path).load() == forecast_data


def test_failed_transaction_preserves_cache(tmp_path: Path, forecast_data: dict[str, Any]) -> None:
    """Roll back expiry, updates and metadata together, and allow retry."""
    path = tmp_path / "solcast.sqlite3"
    database = ForecastDatabase(path)
    database.save(forecast_data)
    before = ForecastDatabase(path).load()
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TRIGGER reject_update BEFORE UPDATE ON forecast
            BEGIN SELECT RAISE(ABORT, 'test write failure'); END
        """)
    records = forecast_data[SITE_INFO]["site-a"][FORECASTS]
    del records[0]
    records[-1][ESTIMATE] = 4.0
    forecast_data[LAST_UPDATED] += timedelta(hours=1)
    with pytest.raises(sqlite3.IntegrityError, match="test write failure"):
        database.save(forecast_data)
    assert ForecastDatabase(path).load() == before

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER reject_update")
    database.save(forecast_data)
    assert ForecastDatabase(path).load() == forecast_data


def test_forecast_database_backup_and_clear(tmp_path: Path, forecast_data: dict[str, Any]) -> None:
    """Create a consistent snapshot with a live WAL and clear the main cache."""
    path = tmp_path / "solcast.sqlite3"
    database = ForecastDatabase(path)
    database.save(forecast_data)
    backup_path = tmp_path / "forecast.sqlite3.bak"
    before = ForecastDatabase(path).load()
    with closing(sqlite3.connect(path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT id FROM metadata").fetchone()
        forecast_data[SITE_INFO]["site-a"][FORECASTS][-1][ESTIMATE] += 1
        database.save(forecast_data)
        assert path.with_name(path.name + "-wal").stat().st_size > 0
        assert before != forecast_data
        database.backup(backup_path)
        assert ForecastDatabase(backup_path).load() == forecast_data
    database.clear()
    assert database.load() is None
    assert backup_path.is_file()
    assert not list(tmp_path.glob("solcast.sqlite3*"))


def test_rejects_unknown_database_schema(tmp_path: Path, forecast_data: dict[str, Any]) -> None:
    """Preserve a cache written by an unsupported database schema."""
    path = tmp_path / "solcast.sqlite3"
    ForecastDatabase(path).save(forecast_data)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA user_version=9")
    with pytest.raises(sqlite3.DatabaseError, match="Unsupported.*schema 9"):
        ForecastDatabase(path).load()
    with pytest.raises(sqlite3.DatabaseError, match="Unsupported.*schema 9"):
        ForecastDatabase(path).save(forecast_data)


@pytest.mark.parametrize(
    ("statement", "parameters", "message"),
    [
        ("DELETE FROM metadata", (), "Missing Solcast forecast metadata"),
        ("UPDATE metadata SET data = ?", (b"[]",), "Invalid Solcast forecast metadata"),
        ("UPDATE metadata SET data = ?", (b'{"siteinfo":{"site-a":[]}}',), "Invalid metadata for Solcast site"),
        ("UPDATE forecast SET extra = ? WHERE site = 'site-b'", (b"[]",), "Invalid Solcast forecast row"),
    ],
)
def test_rejects_corrupt_cache(tmp_path: Path, forecast_data: dict[str, Any], statement: str, parameters: tuple[bytes, ...], message: str) -> None:
    """Reject malformed snapshots before using incomplete forecast data."""
    path = tmp_path / "solcast.sqlite3"
    database = ForecastDatabase(path)
    database.save(forecast_data)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(statement, parameters)
    with pytest.raises(sqlite3.DatabaseError, match=message):
        database.load()


def test_rejects_invalid_timestamp(tmp_path: Path, forecast_data: dict[str, Any]) -> None:
    """Keep the saved cache when a future write has an invalid timestamp."""
    database = ForecastDatabase(tmp_path / "solcast.sqlite3")
    database.save(forecast_data)
    before = database.load()
    forecast_data[SITE_INFO]["site-a"][FORECASTS][0][PERIOD_START] = datetime(2026, 12, 4)
    with pytest.raises(ValueError, match="must include a time zone"):
        database.save(forecast_data)
    assert database.load() == before
