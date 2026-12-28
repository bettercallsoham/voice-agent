"""SQLAlchemy engine and session helpers for PostgreSQL."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import DATABASE_URL

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


class Base(DeclarativeBase):
    """Declarative base for all PostgreSQL ORM models."""


def get_engine() -> Engine:
    """Lazily create the SQLAlchemy engine so imports work before DB drivers/services are up."""
    global _engine, _session_factory
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def get_session() -> Session:
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional database session scope."""
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Create all registered ORM tables in PostgreSQL."""
    # Ensure ORM models are imported before creating metadata.
    import backend.models  # noqa: F401

    Base.metadata.create_all(bind=get_engine())


def ping_postgres() -> bool:
    """Return True if PostgreSQL responds to a simple health query."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False
