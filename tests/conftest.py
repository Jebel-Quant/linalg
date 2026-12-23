"""Pytest configuration and fixtures for the linalg test suite.

Security Notes:
- S101 (assert usage): Asserts are appropriate in test code for validating conditions.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Ignore hypothesis' notice that ``--hypothesis-seed`` is redundant.

    ``rhiza-task hypothesis-test`` always passes ``--hypothesis-seed=0``. On CI, hypothesis
    loads a profile with ``derandomize=True``, which is deterministic without a seed, and
    since 6.177 it warns that the seed is unused. The template-owned pytest.ini turns
    every warning into an error, so the filter for this one message lives here.
    """
    config.addinivalue_line("filterwarnings", "ignore:The --hypothesis-seed=.* option has no effect on this test")


@pytest.fixture(scope="session")
def resource_dir():
    """Provide the path to the test resources directory.

    Returns:
        pathlib.Path: Path to the test resources directory

    """
    return Path(__file__).parent / "resources"
