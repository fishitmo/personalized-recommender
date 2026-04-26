import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "redis: marks tests that require a live Redis instance (skip with -m 'not redis')",
    )
