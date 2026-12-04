"""SQLite storage for the dampened forecast cache."""

from __future__ import annotations  # noqa: TID251

from contextlib import closing
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, Final

import orjson

from .const import ESTIMATE, ESTIMATE10, ESTIMATE90, FORECASTS, PERIOD_START, SITE_INFO
from .dates import DateTimeEncoder, JSONDecoder

_EPOCH: Final = datetime.fromtimestamp(0, UTC)
_MICROSECOND: Final = timedelta(microseconds=1)
_ESTIMATES: Final = (ESTIMATE, ESTIMATE10, ESTIMATE90)
_FORECAST_FIELDS: Final = frozenset((PERIOD_START, *_ESTIMATES))
_SCHEMA_VERSION: Final = 1

_SCHEMA: Final = """
CREATE TABLE metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data BLOB NOT NULL
);
CREATE TABLE forecast (
    site TEXT NOT NULL,
    period_start INTEGER NOT NULL,
    estimate REAL,
    estimate10 REAL,
    estimate90 REAL,
    extra BLOB,
    PRIMARY KEY (site, period_start)
) WITHOUT ROWID;
"""
_UPSERT: Final = """
INSERT INTO forecast (site, period_start, estimate, estimate10, estimate90, extra)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (site, period_start) DO UPDATE SET
    estimate = excluded.estimate,
    estimate10 = excluded.estimate10,
    estimate90 = excluded.estimate90,
    extra = excluded.extra
"""
_SELECT: Final = "SELECT site, period_start, estimate, estimate10, estimate90, extra FROM forecast ORDER BY site, period_start"

type ForecastKey = tuple[str, int]
type ForecastValues = tuple[int | float | None, int | float | None, int | float | None, bytes | None]


def _encode(data: Any) -> bytes:
    return orjson.dumps(data, default=DateTimeEncoder().default)


def _forecasts(data: dict[str, Any]) -> dict[ForecastKey, ForecastValues]:
    rows: dict[ForecastKey, ForecastValues] = {}
    for site, site_data in data[SITE_INFO].items():
        for record in site_data[FORECASTS]:
            period = record[PERIOD_START]
            if not isinstance(period, datetime) or period.tzinfo is None:
                raise ValueError("Forecast period_start must include a time zone")
            timestamp = (period - _EPOCH) // _MICROSECOND
            if record.keys() <= _FORECAST_FIELDS and all(key not in record or isinstance(record[key], (float, int)) for key in _ESTIMATES):
                rows[site, timestamp] = (record.get(ESTIMATE), record.get(ESTIMATE10), record.get(ESTIMATE90), None)
            else:
                extra = _encode({key: value for key, value in record.items() if key != PERIOD_START})
                rows[site, timestamp] = (None, None, None, extra)
    return rows


class ForecastDatabase:
    """Store forecasts and refresh metadata as one committed snapshot."""

    def __init__(self, path: Path) -> None:
        """Initialise the store for a single forecast database."""
        self.path = path
        self._lock = Lock()
        self._stored: dict[ForecastKey, ForecastValues] | None = None

    @staticmethod
    def _read_rows(connection: sqlite3.Connection) -> dict[ForecastKey, ForecastValues]:
        return {
            (site, timestamp): (estimate, estimate10, estimate90, extra)
            for site, timestamp, estimate, estimate10, estimate90, extra in connection.execute(_SELECT)
        }

    @staticmethod
    def _check_schema(connection: sqlite3.Connection) -> None:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != _SCHEMA_VERSION:
            raise sqlite3.DatabaseError(f"Unsupported Solcast forecast database schema {version}")

    def load(self) -> dict[str, Any] | None:
        """Load the last committed cache, or return None for a legacy install."""
        with self._lock:
            if not self.path.exists():
                self._stored = None
                return None

            with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
                connection.execute("BEGIN")
                self._check_schema(connection)
                row = connection.execute("SELECT data FROM metadata WHERE id = 1").fetchone()
                if row is None:
                    raise sqlite3.DatabaseError("Missing Solcast forecast metadata")
                data = json.loads(row[0], cls=JSONDecoder)
                rows = self._read_rows(connection)
            if not isinstance(data, dict) or not isinstance(data.get(SITE_INFO), dict):
                raise sqlite3.DatabaseError("Invalid Solcast forecast metadata")
            for site, site_data in data[SITE_INFO].items():
                if not isinstance(site_data, dict):
                    raise sqlite3.DatabaseError(f"Invalid metadata for Solcast site {site}")
                site_data[FORECASTS] = []
            for (site, timestamp), (estimate, estimate10, estimate90, extra) in rows.items():
                values = (
                    json.loads(extra, cls=JSONDecoder)
                    if extra is not None
                    else {key: value for key, value in zip(_ESTIMATES, (estimate, estimate10, estimate90), strict=True) if value is not None}
                )
                if site not in data[SITE_INFO] or not isinstance(values, dict):
                    raise sqlite3.DatabaseError("Invalid Solcast forecast row")
                values[PERIOD_START] = _EPOCH + timestamp * _MICROSECOND
                data[SITE_INFO][site][FORECASTS].append(values)
            self._stored = rows
            return data

    @staticmethod
    def _write(
        path: Path,
        metadata: bytes,
        rows: dict[ForecastKey, ForecastValues],
        stored: dict[ForecastKey, ForecastValues] | None,
        *,
        create: bool = False,
    ) -> None:
        with closing(sqlite3.connect(path)) as connection, connection:
            if create:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(_SCHEMA)
                connection.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
            else:
                ForecastDatabase._check_schema(connection)
            if stored is None:
                stored = ForecastDatabase._read_rows(connection)

            connection.executemany(
                "DELETE FROM forecast WHERE site = ? AND period_start = ?",
                sorted(stored.keys() - rows.keys()),
            )
            connection.executemany(
                _UPSERT,
                ((*key, *row) for key, row in rows.items() if row != stored.get(key)),
            )
            connection.execute(
                "INSERT INTO metadata VALUES (1, ?) ON CONFLICT (id) DO UPDATE SET data = excluded.data WHERE data IS NOT excluded.data",
                (metadata,),
            )

    def save(self, data: dict[str, Any]) -> None:
        """Commit only new, changed, or expired forecast rows."""
        rows = _forecasts(data)
        site_metadata = {site: {key: value for key, value in entry.items() if key != FORECASTS} for site, entry in data[SITE_INFO].items()}
        metadata = _encode({**data, SITE_INFO: site_metadata})

        with self._lock:
            if self.path.exists():
                self._write(self.path, metadata, rows, self._stored)
            else:
                # A failed first write must leave the original JSON eligible for import.
                with TemporaryDirectory(dir=self.path.parent) as directory:
                    staging = Path(directory) / self.path.name
                    self._write(staging, metadata, rows, {}, create=True)
                    staging.replace(self.path)
            self._stored = rows

    def backup(self, destination: Path) -> None:
        """Copy the current snapshot including any committed journal pages."""
        with self._lock, TemporaryDirectory(dir=destination.parent) as directory:
            staging = Path(directory) / destination.name
            with (
                closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as source,
                closing(sqlite3.connect(staging)) as target,
            ):
                source.backup(target)
            staging.replace(destination)

    def clear(self) -> None:
        """Remove the cache and any journal files left by an interrupted process."""
        with self._lock:
            for suffix in ("", "-wal", "-shm", "-journal"):
                self.path.with_name(self.path.name + suffix).unlink(missing_ok=True)
            self._stored = None
