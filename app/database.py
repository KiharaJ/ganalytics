"""SQLAlchemy engine, session factory and FastAPI dependency."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

# SQLite needs check_same_thread disabled for use across FastAPI threads.
_connect_args = {"check_same_thread": False} if settings.is_sqlite else {}

# Ensure the SQLite parent directory exists before the engine opens the file.
if settings.is_sqlite:
    db_file = settings.database_url.split("///", 1)[-1]
    if db_file and db_file != ":memory:":
        Path(db_file).resolve().parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.database_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables, then add any columns the models gained since the DB was
    created. Additive only (ADD COLUMN) — safe on the live DB; for structural
    changes adopt Alembic."""
    from app.models import Base  # imported here to register all mappers

    Base.metadata.create_all(bind=engine)
    _auto_migrate(Base)


def _sqlite_affinity(col) -> str:
    from sqlalchemy import Boolean, Float, Integer
    if isinstance(col.type, (Integer, Boolean)):
        return "INTEGER"
    if isinstance(col.type, Float):
        return "REAL"
    return "TEXT"  # str / datetime / JSON / enum


def _auto_migrate(base) -> None:
    """Add model columns missing from existing tables — dialect-agnostic (SQLite +
    MySQL/Postgres). Only ever ADDs columns, never drops/alters, so it's safe to run
    against a live database on startup. Column types come from the active dialect's
    own compiler, so each backend gets valid DDL."""
    import logging

    from sqlalchemy import inspect as sa_inspect

    log = logging.getLogger("avap")
    insp = sa_inspect(engine)
    existing_tables = set(insp.get_table_names())
    for table in base.metadata.sorted_tables:
        if table.name not in existing_tables:
            continue  # create_all already made it with every column
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing:
                continue
            coltype = _sqlite_affinity(col) if settings.is_sqlite else \
                col.type.compile(dialect=engine.dialect)
            ddl = f"ALTER TABLE {table.name} ADD COLUMN {col.name} {coltype}"
            arg = getattr(col.default, "arg", None) if col.default is not None else None
            if arg is not None and not callable(arg):
                if isinstance(arg, bool):
                    ddl += f" DEFAULT {1 if arg else 0}"
                elif isinstance(arg, (int, float)):
                    ddl += f" DEFAULT {arg}"
                else:
                    ddl += f" DEFAULT '{arg}'"
            try:  # isolate each ALTER so one failure can't abort the rest or startup
                with engine.begin() as conn:
                    conn.exec_driver_sql(ddl)
                log.info("auto-migrate: added %s.%s", table.name, col.name)
            except Exception:
                log.exception("auto-migrate: failed to add %s.%s", table.name, col.name)
