"""Tests for the rm_lite.utils.logging quiet_logs context manager."""

from __future__ import annotations

import logging
import threading

from rm_lite.utils.logging import TqdmToLogger, get_logger, logger, quiet_logs
from tqdm import tqdm


def test_quiet_logs_restores_level() -> None:
    original_level = logger.level
    with quiet_logs(logging.ERROR):
        assert logger.level == logging.ERROR
    assert logger.level == original_level


def test_logger_is_quiet_by_default() -> None:
    assert get_logger("rm-lite-default", attach_handler=False).level == logging.ERROR


def test_quiet_logs_nested_uses_most_restrictive_level() -> None:
    original_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        with quiet_logs(logging.WARNING):
            assert logger.level == logging.WARNING
            with quiet_logs(logging.ERROR):
                assert logger.level == logging.ERROR
            # The outer, less restrictive request must be back in effect, not
            # the original pre-quiet level.
            assert logger.level == logging.WARNING
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(original_level)


def test_quiet_logs_never_lowers_the_level() -> None:
    original_level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with quiet_logs(logging.WARNING):
            assert logger.level == logging.ERROR
        assert logger.level == logging.ERROR
    finally:
        logger.setLevel(original_level)


def test_quiet_logs_concurrent_callers_do_not_under_suppress(caplog) -> None:
    """A looser concurrent request must not leak a stricter one's messages."""
    entered_warning = threading.Event()
    release_warning = threading.Event()
    strict_saw_level = []

    def hold_warning_scope() -> None:
        with quiet_logs(logging.WARNING):
            entered_warning.set()
            release_warning.wait(timeout=5)

    def enter_error_scope() -> None:
        entered_warning.wait(timeout=5)
        with quiet_logs(logging.ERROR):
            strict_saw_level.append(logger.level)
            # Deliberately not using caplog.at_level here: it would set the
            # logger's level itself, defeating the point of this check.
            logger.warning("should be suppressed by the concurrent ERROR scope")

    warning_thread = threading.Thread(target=hold_warning_scope)
    error_thread = threading.Thread(target=enter_error_scope)

    warning_thread.start()
    error_thread.start()
    error_thread.join(timeout=5)
    release_warning.set()
    warning_thread.join(timeout=5)

    assert strict_saw_level == [logging.ERROR]
    assert "should be suppressed by the concurrent ERROR scope" not in caplog.text


def test_progress_bars_write_through_the_logger(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="rm-lite"):
        for _ in tqdm(
            range(3),
            desc="Counting",
            file=TqdmToLogger(logger, level=logging.INFO),
            mininterval=0,
        ):
            pass
    assert "Counting" in caplog.text
