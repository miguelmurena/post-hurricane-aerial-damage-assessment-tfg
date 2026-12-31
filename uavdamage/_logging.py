"""Console logging for the command-line tools, independent of the root logger."""
import logging
import sys


class _ConsoleHandler(logging.Handler):
    def emit(self, record):
        # Resolve at emission time so redirects, pipes and test captures work.
        """Write one formatted record to the current stream, honoring its newline and flush options."""
        stream = sys.stderr if getattr(record, "stderr", False) else sys.stdout
        stream.write(self.format(record) + getattr(record, "end", "\n"))
        if getattr(record, "flush", False):
            stream.flush()


_console = logging.getLogger("uavdamage.console")
_console.setLevel(logging.INFO)
_console.propagate = False
if not _console.handlers:
    _console.addHandler(_ConsoleHandler())


def get_logger(module: str) -> logging.Logger:
    """Keep the original message-only CLI format, including JSON and handoffs."""
    return _console.getChild(module.removeprefix("uavdamage."))
