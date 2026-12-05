"""One monitor pass over every active trip, against live signals.

    python -m monitoring.run

Suits a cron job / Task Scheduler entry as an alternative to the
in-process loop (monitoring.enabled in config.yaml).
"""

import json

from dotenv import load_dotenv

from monitoring.service import run_monitor
from monitoring.signals import LiveFxProvider, OpenMeteoWeatherProvider


def main():
    load_dotenv()
    result = run_monitor(OpenMeteoWeatherProvider(), LiveFxProvider())
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
