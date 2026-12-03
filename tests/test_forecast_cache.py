"""Tests for incremental forecast cache persistence."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from custom_components.solcast_solar import forecast_cache
from custom_components.solcast_solar.const import API_KEY, FORECASTS, JSON_VERSION, LAST_UPDATED, PERIOD_START, RESOURCE_ID, SITE_INFO, VERSION
from custom_components.solcast_solar.dates import DateTimeEncoder, JSONDecoder
from custom_components.solcast_solar.enums import SolcastApiStatus, UpdateOutcome, UpdateResult
from custom_components.solcast_solar.forecast_cache import HISTORY_FILE, ForecastCache, split_forecasts
from custom_components.solcast_solar.sites_cache import SitesCache


class TestForecastCache(TestCase):
    """Check that splitting preserves records and only writes changed history."""

    def setUp(self) -> None:
        """Create a temporary cache with a legacy-format data set."""
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "solcast.json"
        self.cache = ForecastCache()
        self.cutoff = datetime(2026, 11, 25, tzinfo=UTC)
        self.old = {PERIOD_START: self.cutoff - timedelta(minutes=30), "pv_estimate": 1.0}
        self.boundary = {PERIOD_START: self.cutoff, "pv_estimate": 2.0}
        self.recent = {PERIOD_START: self.cutoff + timedelta(days=1), "pv_estimate": 3.0}
        self.data = {
            SITE_INFO: {
                "site-one": {FORECASTS: [self.old, self.boundary, self.recent]},
                "site-two": {FORECASTS: [self.boundary.copy()]},
            },
            "version": 10,
        }
        self.path.write_text(json.dumps(self.data, cls=DateTimeEncoder), encoding="utf-8")

    def read_forecasts(self, cache: ForecastCache) -> dict[str, Any]:
        """Load the recently committed data as the integration does."""
        data = json.loads(self.path.read_text(encoding="utf-8"), cls=JSONDecoder)
        cache.load_history(str(self.path), data)
        return data

    def save(self, cutoff: datetime | None = None) -> None:
        """Save the current test data at the given cutoff."""
        recent, history = split_forecasts(self.data, cutoff or self.cutoff)
        self.cache.save(str(self.path), recent, history)

    def archive(self) -> Path:
        """Return the archive referenced by the committed main file."""
        return self.path.with_name(json.loads(self.path.read_text(encoding="utf-8"))[HISTORY_FILE])

    def test_round_trip_and_recent_only_update(self) -> None:
        """Import an existing file and preserve the archive on routine refreshes."""
        assert self.read_forecasts(self.cache) == self.data
        self.save()
        archive = self.archive()
        assert archive.name == "solcast-history.json"
        saved = json.loads(self.path.read_text(encoding="utf-8"), cls=JSONDecoder)
        assert saved[SITE_INFO]["site-one"][FORECASTS] == [self.boundary, self.recent]
        assert self.read_forecasts(ForecastCache()) == self.data

        self.cache = ForecastCache()
        self.read_forecasts(self.cache)
        self.recent["pv_estimate"] = 4.0
        with patch.object(forecast_cache, "write_utf8_file_atomic", wraps=forecast_cache.write_utf8_file_atomic) as writer:
            self.save()
        assert [call.args[0] for call in writer.call_args_list] == [str(self.path)]
        assert self.archive() == archive
        assert self.read_forecasts(ForecastCache()) == self.data

    def test_rollover_history_changes_and_clear(self) -> None:
        """Publish a new archive on rollover, historical correction, and pruning."""
        self.save()
        first_archive = self.archive()
        self.save(self.cutoff + timedelta(days=1))
        second_archive = self.archive()
        assert second_archive.name == "solcast-history-2.json"
        assert not first_archive.exists()
        assert self.read_forecasts(ForecastCache()) == self.data

        self.old["pv_estimate"] = 6.0
        self.save(self.cutoff + timedelta(days=1))
        assert self.archive() == first_archive
        assert not second_archive.exists()
        assert self.read_forecasts(ForecastCache()) == self.data

        self.data[SITE_INFO]["site-one"][FORECASTS].remove(self.old)
        self.save()
        assert HISTORY_FILE not in json.loads(self.path.read_text(encoding="utf-8"))
        assert not first_archive.exists()
        assert self.read_forecasts(ForecastCache()) == self.data

        self.save(self.cutoff + timedelta(days=1))
        first_archive.touch()
        second_archive.touch()
        self.cache.clear_history(str(self.path))
        assert not first_archive.exists()
        assert not second_archive.exists()

    def test_interruption_preserves_committed_forecasts(self) -> None:
        """A failed main-file write leaves the previous pair readable."""
        self.save()
        committed = self.read_forecasts(ForecastCache())
        archive = self.archive()
        writer: Callable[[str, str], None] = forecast_cache.write_utf8_file_atomic

        def fail_main_file(filename: str, payload: str) -> None:
            if filename == str(self.path):
                raise OSError("interrupted")
            writer(filename, payload)

        self.data[SITE_INFO].pop("site-one")
        with patch.object(forecast_cache, "write_utf8_file_atomic", side_effect=fail_main_file), self.assertRaisesRegex(OSError, "interrupted"):
            self.save(self.cutoff + timedelta(days=1))

        assert self.archive() == archive
        assert self.read_forecasts(ForecastCache()) == committed
        self.save(self.cutoff + timedelta(days=1))
        assert self.read_forecasts(ForecastCache()) == self.data

    def test_rejects_missing_or_invalid_archive(self) -> None:
        """Keep archive failures visible instead of loading partial history."""
        self.save()
        archive = self.archive()
        archive.unlink()
        with self.assertRaisesRegex(json.JSONDecodeError, "Cannot read forecast history"):
            self.read_forecasts(ForecastCache())
        for contents, message in (("[]", "Invalid forecast history"), ('{"site-one": ["bad"]}', "Invalid forecast records")):
            archive.write_text(contents, encoding="utf-8")
            with self.assertRaisesRegex(json.JSONDecodeError, message):
                self.read_forecasts(ForecastCache())
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data[HISTORY_FILE] = "../other.json"
        with self.assertRaisesRegex(json.JSONDecodeError, "Invalid forecast history filename"):
            self.cache.load_history(str(self.path), data)


class TestSitesCacheForecasts(IsolatedAsyncioTestCase):
    """Exercise the integration's forecast cache entry points."""

    async def test_save_reload_and_clear_history(self) -> None:
        """Load a legacy cache, save the split format, and clear both files."""
        directory = Path(self.enterContext(TemporaryDirectory()))
        main = directory / "solcast.json"
        last_updated = datetime(2026, 12, 3, 10, tzinfo=UTC)
        cutoff = last_updated - timedelta(days=7)
        data = {
            SITE_INFO: {
                "site": {
                    FORECASTS: [
                        {PERIOD_START: cutoff - timedelta(days=1)},
                        {PERIOD_START: cutoff + timedelta(days=1)},
                    ]
                }
            },
            LAST_UPDATED: last_updated,
            VERSION: JSON_VERSION,
        }
        main.write_text(json.dumps(data, cls=DateTimeEncoder), encoding="utf-8")
        fetcher = SimpleNamespace(get_forecast_update=AsyncMock(return_value=UpdateResult(UpdateOutcome.FAILED, "offline")))
        api = SimpleNamespace(
            filename=str(main),
            filename_undampened=str(directory / "solcast-undampened.json"),
            filename_actuals=str(directory / "solcast-actuals.json"),
            filename_actuals_dampened=str(directory / "solcast-actuals-dampened.json"),
            filename_generation=str(directory / "solcast-generation.json"),
            sites=[{RESOURCE_ID: "site", API_KEY: "test-key"}],
            status=SolcastApiStatus.UNKNOWN,
            options=SimpleNamespace(api_key="test-key", auto_dampen=False),
            entry=None,
            entry_options={API_KEY: "test-key"},
            loaded_data=False,
            integration_version="test",
            dt_helper=SimpleNamespace(day_start_utc=lambda future: last_updated + timedelta(days=future)),
            fetcher=fetcher,
            dampening=SimpleNamespace(load_generation_data=AsyncMock(return_value=None), migrate_undampened_history=AsyncMock()),
            hass=SimpleNamespace(async_add_executor_job=asyncio.to_thread),
            serialise_lock=asyncio.Lock(),
        )
        cache = SitesCache(api)  # pyright: ignore[reportArgumentType]
        assert await cache.load_saved_data()
        assert api.data == data
        assert await cache.serialise_data(api.data, api.filename)
        archive = directory / "solcast-history.json"
        assert archive.is_file()

        cache = SitesCache(api)  # pyright: ignore[reportArgumentType]
        assert await cache.load_saved_data()
        assert api.data[SITE_INFO] == data[SITE_INFO]
        fetcher.get_forecast_update.assert_not_awaited()

        await cache.delete_solcast_file()
        assert not main.exists()
        assert not archive.exists()
        fetcher.get_forecast_update.assert_awaited_once_with(do_past_hours=168)
