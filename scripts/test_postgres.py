"""Run the test suite against a throwaway embedded Postgres (no Docker).

    uv run python scripts/test_postgres.py [pytest args]

Uses pgserver (dev dependency) to start Postgres 16 in a temp directory,
creates an empty database and runs pytest with DATABASE_URL pointing at it.
CI does the same against a Postgres service container.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pgserver

PROJECT = Path(__file__).resolve().parent.parent


def main() -> int:
    # pgserver creates its data directory itself, so give it a fresh path.
    tmp = Path(tempfile.mkdtemp(prefix="travelpilot-pg-"))
    server = pgserver.get_server(tmp / "pgdata", cleanup_mode="stop")
    try:
        server.psql("CREATE DATABASE travelpilot_test;")
        url = server.get_uri().rsplit("/", 1)[0] + "/travelpilot_test"
        print(f"DATABASE_URL={url}", flush=True)
        env = {**os.environ, "DATABASE_URL": url}
        return subprocess.run([sys.executable, "-m", "pytest", "-q", *sys.argv[1:]], cwd=PROJECT, env=env).returncode
    finally:
        server.cleanup()  # stop Postgres before deleting its files (Windows locks them)
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
