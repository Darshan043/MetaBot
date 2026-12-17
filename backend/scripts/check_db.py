"""Read-only look at the configured database. Never prints credentials."""

from sqlalchemy import text

from app.db import engine


def main() -> None:
    with engine.connect() as conn:
        if conn.dialect.name != "postgresql":
            print(f"Dialect: {conn.dialect.name}")
            return
        conn.execute(text("SET TRANSACTION READ ONLY"))
        row = conn.execute(text(
            "SELECT current_database(), current_user, current_setting('server_version'), "
            "has_schema_privilege(current_user, 'public', 'CREATE')"
        )).one()
        print(f"database={row[0]} user={row[1]} postgres={row[2]} can_create_in_public={row[3]}")
        tables = conn.execute(text(
            "SELECT schemaname, relname, n_live_tup FROM pg_stat_user_tables ORDER BY 1, 2"
        )).all()
        print(f"{len(tables)} table(s)")
        for schema, name, count in tables:
            print(f"  {schema}.{name} (~{count} rows)")
        schemas = conn.execute(text(
            "SELECT nspname FROM pg_namespace WHERE nspname NOT LIKE 'pg_%' "
            "AND nspname <> 'information_schema' ORDER BY 1"
        )).scalars().all()
        print("schemas:", ", ".join(schemas))


if __name__ == "__main__":
    main()
