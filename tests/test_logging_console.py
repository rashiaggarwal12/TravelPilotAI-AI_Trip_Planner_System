import io
import logging

from logger.logging import SafeConsoleHandler


class Cp1252Stream(io.StringIO):
    encoding = "cp1252"

    def write(self, s):
        s.encode(self.encoding)  # raises like a real cp1252 console would
        return super().write(s)


def test_console_handler_escapes_unencodable_characters():
    stream = Cp1252Stream()
    handler = SafeConsoleHandler(stream)
    handler.handleError = lambda record: (_ for _ in ()).throw(AssertionError("record was lost"))
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "Check\u2011in at Pariwana", None, None)

    handler.emit(record)

    assert "Check\\u2011in at Pariwana" in stream.getvalue()  # escaped, not dropped
