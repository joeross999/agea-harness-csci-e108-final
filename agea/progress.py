"""Progress lines for long runs. Off by default.

    import agea
    agea.show_progress()         # turn on, for example in a notebook's first cell
    agea.show_progress(False)    # turn off

The helper modules send their progress to the standard `logging` module under
the name "agea". This switch attaches one handler that prints each line, so in
a notebook the lines appear as ordinary text under the cell that is running.
"""
from __future__ import annotations

import logging

LOGGER_NAME = "agea"
HANDLER_NAME = "agea-progress"


class PrintHandler(logging.Handler):
    """Prints each record, flushed at once so a line shows while the cell is still running."""

    def emit(self, record: logging.LogRecord) -> None:
        print(self.format(record), flush=True)


def show_progress(on: bool = True) -> None:
    """Turn progress lines on or off. Safe to call again, for example when a cell is re-run."""
    logger = logging.getLogger(LOGGER_NAME)
    # Found by name, not by class, so a handler left by a reloaded module is still removed.
    for handler in list(logger.handlers):
        if handler.get_name() == HANDLER_NAME:
            logger.removeHandler(handler)

    if not on:
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
        return

    handler = PrintHandler()
    handler.set_name(HANDLER_NAME)
    handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # otherwise a configured root logger would print each line twice
