from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .core.settings import get_settings


class Base(DeclarativeBase):
    pass


def make_engine(url: str):
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _pragmas(connection, _record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine
    # Managed Postgres plans allow few connections, and the API and worker each hold a pool.
    return create_engine(
        url, pool_pre_ping=True, pool_size=4, max_overflow=4, pool_recycle=1800,
        connect_args={"connect_timeout": 15},
    )


engine = make_engine(get_settings().resolved_database_url)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def upsert(db: Session, model, rows: list[dict], keys: tuple[str, ...], update: tuple[str, ...] | None = None) -> None:
    """Insert many rows in few round trips, updating `update` columns on a key conflict.

    `update=None` updates every non-key column supplied; `update=()` leaves existing rows alone.
    All rows must have the same columns.
    """
    if not rows:
        return
    insert = sqlite_insert if db.get_bind().dialect.name == "sqlite" else pg_insert
    columns = tuple(c for c in rows[0] if c not in keys) if update is None else update
    for start in range(0, len(rows), 500):
        statement = insert(model).values(rows[start:start + 500])
        if columns:
            statement = statement.on_conflict_do_update(
                index_elements=list(keys), set_={c: statement.excluded[c] for c in columns}
            )
        else:
            statement = statement.on_conflict_do_nothing(index_elements=list(keys))
        db.execute(statement)


def get_db() -> Iterator[Session]:
    with SessionLocal() as db:
        yield db
