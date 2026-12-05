"""In-process periodic monitor for the API server."""

import asyncio

from logger.logging import get_logger
from monitoring.service import run_monitor
from monitoring.signals import LiveFxProvider, OpenMeteoWeatherProvider

logger = get_logger(__name__)


async def monitor_loop(interval_minutes: float) -> None:
    while True:
        try:
            # Signal fetching is blocking HTTP; keep it off the event loop.
            await asyncio.to_thread(run_monitor, OpenMeteoWeatherProvider(), LiveFxProvider())
        except Exception:
            logger.exception("Scheduled monitor pass failed")
        await asyncio.sleep(interval_minutes * 60)
