"""Unit tests for async persistence engine helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.foundation.persistence import session as db_session


def test_init_and_dispose_engine() -> None:
    """``init_engine`` should wire a session factory; dispose clears it.

    :return: None.
    :raises AssertionError: If factory wiring is wrong.
    """
    fake_engine = MagicMock()
    fake_factory = MagicMock()
    with (
        patch(
            "app.foundation.persistence.session.create_async_engine",
            return_value=fake_engine,
        ) as create,
        patch(
            "app.foundation.persistence.session.async_sessionmaker",
            return_value=fake_factory,
        ),
    ):
        engine = db_session.init_engine("postgresql+asyncpg://u:p@localhost/db")
        assert engine is fake_engine
        create.assert_called_once()
        assert db_session.get_session_factory() is fake_factory
        db_session.dispose_engine()
        # Recreate after dispose.
        db_session.init_engine("postgresql+asyncpg://u:p@localhost/db")
        assert db_session.get_session_factory() is fake_factory
        db_session.dispose_engine()
