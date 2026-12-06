import logging
import sys
from pathlib import Path

LOG_DIR = Path("logs")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class SafeConsoleHandler(logging.StreamHandler):
    """A Windows console is often cp1252; an LLM message containing e.g. a
    non-breaking hyphen then raised UnicodeEncodeError and the record was
    lost. Unprintable characters are escaped instead (the log file is UTF-8
    and keeps the exact text)."""

    def emit(self, record):
        try:
            msg = self.format(record)
            encoding = getattr(self.stream, "encoding", None) or "utf-8"
            msg = msg.encode(encoding, errors="backslashreplace").decode(encoding)
            self.stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


def get_logger(name: str = "travel_pilot", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger that writes to console and logs/travel_pilot.log."""

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = SafeConsoleHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    LOG_DIR.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(LOG_DIR / "travel_pilot.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger
