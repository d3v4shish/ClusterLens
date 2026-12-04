from __future__ import annotations

import uuid

import pytest
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtTest import QTest

from apps.pyqt_production.single_instance import SingleInstanceCoordinator


@pytest.fixture
def application():
    """Keep the dispatcher alive before either socket is constructed."""
    return QCoreApplication.instance() or QCoreApplication([])


def _process_events_until(app, predicate, *, timeout_ms: int = 1200) -> bool:
    for _ in range(timeout_ms // 10):
        app.processEvents()
        if predicate():
            return True
        QTest.qWait(10)
    return bool(predicate())


def test_second_launch_hands_off_activation_to_primary(tmp_path, application):
    runtime_root = tmp_path / uuid.uuid4().hex
    activations: list[str] = []
    primary = SingleInstanceCoordinator(runtime_root)
    secondary = SingleInstanceCoordinator(runtime_root)
    try:
        assert primary.acquire_or_handoff(lambda: activations.append("activate"))
        assert not secondary.acquire_or_handoff(lambda: activations.append("secondary"))
        assert _process_events_until(application, lambda: activations == ["activate"])
    finally:
        secondary.close()
        primary.close()


def test_closed_primary_allows_a_later_launch_to_take_ownership(tmp_path, application):
    runtime_root = tmp_path / uuid.uuid4().hex
    first = SingleInstanceCoordinator(runtime_root)
    later = SingleInstanceCoordinator(runtime_root)
    try:
        assert first.acquire_or_handoff(lambda: None)
        first.close()
        assert later.acquire_or_handoff(lambda: None)
    finally:
        later.close()
        first.close()
