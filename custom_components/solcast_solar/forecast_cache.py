"""Persist recent forecasts separately from the long-term forecast history."""

from __future__ import annotations

import contextlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Final

from homeassistant.util.file import write_utf8_file_atomic

from .const import FORECASTS, PERIOD_START, SITE_INFO
from .dates import DateTimeEncoder, JSONDecoder

HISTORY_FILE: Final = "history_file"
RECENT_FORECAST_DAYS: Final = 7


def split_forecasts(data: dict[str, Any], cutoff: datetime) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Snapshot recent forecasts and archive records for the file writer."""
    recent = deepcopy({key: value for key, value in data.items() if key != SITE_INFO})
    recent[SITE_INFO] = {}
    history: dict[str, list[dict[str, Any]]] = {}
    for site, site_data in data[SITE_INFO].items():
        older = []
        current = []
        for record in site_data[FORECASTS]:
            (older if record[PERIOD_START] < cutoff else current).append(record.copy())
        recent[SITE_INFO][site] = {**site_data, FORECASTS: current}
        if older:
            history[site] = older
    return recent, history


class ForecastCache:
    """Save recent data and publish archive changes through the main cache file."""

    def __init__(self) -> None:
        """Initialise the archive state."""
        self._lock = Lock()
        self._archive: Path | None = None
        self._history: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _archive_paths(filename: str) -> tuple[Path, Path]:
        path = Path(filename)
        return path.with_stem(f"{path.stem}-history"), path.with_stem(f"{path.stem}-history-2")

    def load_history(self, filename: str, data: dict[str, Any]) -> None:
        """Merge the committed archive into the recent forecasts, preferring the recent record on overlap."""
        with self._lock:
            archive_name = data.pop(HISTORY_FILE, None)
            if archive_name is None:
                self._archive = None
                self._history = {}
                return

            archive = next((path for path in self._archive_paths(filename) if path.name == archive_name), None)
            if archive is None:
                raise json.JSONDecodeError("Invalid forecast history filename", "", 0)
            try:
                payload = archive.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise json.JSONDecodeError(f"Cannot read forecast history {archive.name}", "", 0) from error
            history = json.loads(payload, cls=JSONDecoder)
            if not isinstance(history, dict):
                raise json.JSONDecodeError(f"Invalid forecast history in {archive.name}", payload, 0)
            for site, records in history.items():
                if not isinstance(records, list) or any(
                    not isinstance(record, dict) or not isinstance(record.get(PERIOD_START), datetime) for record in records
                ):
                    raise json.JSONDecodeError(f"Invalid forecast records in {archive.name}", payload, 0)
                site_data = data[SITE_INFO].setdefault(site, {FORECASTS: []})
                forecasts = {record[PERIOD_START]: record.copy() for record in records}
                forecasts.update({record[PERIOD_START]: record for record in site_data[FORECASTS]})
                site_data[FORECASTS] = [forecasts[period] for period in sorted(forecasts)]
            self._archive = archive
            self._history = history

    def save(self, filename: str, recent: dict[str, Any], history: dict[str, list[dict[str, Any]]]) -> None:
        """Write changed history first and commit the pair by replacing the main file."""
        with self._lock:
            previous_archive = self._archive
            next_archive = previous_archive
            if history != self._history:
                next_archive = None
                if history:
                    first, second = self._archive_paths(filename)
                    # Leave the committed archive in place until the main file points to its replacement.
                    next_archive = second if previous_archive == first else first
                    write_utf8_file_atomic(str(next_archive), json.dumps(history, ensure_ascii=False, cls=DateTimeEncoder))
            if next_archive is not None:
                recent = {**recent, HISTORY_FILE: next_archive.name}
            write_utf8_file_atomic(filename, json.dumps(recent, ensure_ascii=False, cls=DateTimeEncoder))
            self._archive = next_archive
            self._history = history
            if previous_archive is not None and previous_archive != next_archive:
                with contextlib.suppress(OSError):
                    previous_archive.unlink(missing_ok=True)

    def clear_history(self, filename: str) -> None:
        """Clear both archive slots and forget their in-memory state."""
        with self._lock:
            for path in self._archive_paths(filename):
                path.unlink(missing_ok=True)
            self._archive = None
            self._history = {}
