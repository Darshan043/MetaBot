from logging.config import fileConfig

from alembic import context

from app import models  # noqa: F401  (registers the tables)
from app.core.settings import get_settings
from app.db import Base, make_engine

if context.config.config_file_name:
    fileConfig(context.config.config_file_name, disable_existing_loggers=False)

# The URL comes from .env, never from alembic.ini.
engine = make_engine(get_settings().resolved_database_url)

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True,
                      render_as_batch=connection.dialect.name == "sqlite")
    with context.begin_transaction():
        context.run_migrations()
