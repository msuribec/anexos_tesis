"""Shared logging setup for CLI entry points and module demos."""

from __future__ import annotations

import logging

DEFAULT_LOG_FORMAT = "%(levelname)s:%(name)s:%(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for command-line execution."""
    logging.basicConfig(level=level, format=DEFAULT_LOG_FORMAT)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for package modules."""
    return logging.getLogger(name)
