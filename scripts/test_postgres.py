"""Run the test suite against a throwaway embedded Postgres (no Docker).

    uv run python scripts/test_postgres.py [pytest args]

Uses pgserver (dev dependency) to start Postgres 16 in a temp directory,
creates an empty database and runs pytest with DATABASE_URL pointing at it.
CI does the same against a Postgres service container.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pgserver

PROJECT = Path(__file__).resolve().parent.parent


def main() -> int:
    with tempfile.TemporaryDirectory() as data_dir:
        server = pgserver.get_server(data_dir, cleanup_mode="stop")
        server.psql("CREATE DATABASE travelpilot_test;")
        url = server.get_uri().rsplit("/", 1)[0] + "/travelpilot_test"
        print(f"DATABASE_URL={url}", flush=True)
        env = {**os.environ, "DATABASE_URL": url}
        return subprocess.run([sys.executable, "-m", "pytest", "-q", *sys.argv[1:]], cwd=PROJECT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
