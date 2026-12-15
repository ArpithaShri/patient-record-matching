"""Initialize the local PostgreSQL database, apply ordered SQL migrations,
and configure strict role-based access control (RBAC).

Usage:
    python -m db.init_db
"""

from __future__ import annotations

from pathlib import Path

import psycopg2
from psycopg2 import sql

from db.connection import DBConfig, connect_admin, get_db_config

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def ensure_database_exists(cfg: DBConfig) -> bool:
    """Create PGDATABASE if it does not already exist. Returns True if created."""
    conn = connect_admin(cfg, database="postgres")
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (cfg.database,))
            if cur.fetchone():
                print(f"[init_db] Database '{cfg.database}' already exists.")
                return False
            cur.execute(
                sql.SQL("CREATE DATABASE {} ENCODING 'UTF8';").format(
                    sql.Identifier(cfg.database)
                )
            )
            print(f"[init_db] Created database '{cfg.database}'.")
            return True
    finally:
        conn.close()


def apply_migrations(conn: psycopg2.extensions.connection) -> list[str]:
    """Apply all unapplied SQL migrations in db/migrations/ in filename order."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS public.schema_migrations (
                version    VARCHAR(32) PRIMARY KEY,
                filename   TEXT        NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
    conn.commit()

    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not migration_files:
        raise FileNotFoundError(f"No SQL migration files found in {MIGRATIONS_DIR}")

    applied_now: list[str] = []
    with conn.cursor() as cur:
        cur.execute("SELECT version FROM public.schema_migrations;")
        already_applied = {row[0] for row in cur.fetchall()}

    for path in migration_files:
        version = path.name.split("_", 1)[0]
        if version in already_applied:
            print(f"[init_db] Migration {path.name} already applied — skipping.")
            continue

        sql_text = path.read_text(encoding="utf-8")
        try:
            with conn.cursor() as cur:
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO public.schema_migrations (version, filename) VALUES (%s, %s);",
                    (version, path.name),
                )
            conn.commit()
            applied_now.append(path.name)
            print(f"[init_db] Applied migration {path.name}.")
        except Exception:
            conn.rollback()
            raise

    return applied_now


def _upsert_restricted_role(
    cur: psycopg2.extensions.cursor,
    role_name: str,
    password: str,
) -> None:
    """Create or alter a role enforcing strict non-superuser, non-admin isolation."""
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s;", (role_name,))
    exists = cur.fetchone() is not None
    role_id = sql.Identifier(role_name)

    if not exists:
        cur.execute(
            sql.SQL(
                """
                CREATE ROLE {} WITH
                    LOGIN
                    NOSUPERUSER
                    NOCREATEDB
                    NOCREATEROLE
                    NOINHERIT
                    NOREPLICATION
                    NOBYPASSRLS
                    PASSWORD %s;
                """
            ).format(role_id),
            (password,),
        )
    else:
        cur.execute(
            sql.SQL(
                """
                ALTER ROLE {} WITH
                    LOGIN
                    NOSUPERUSER
                    NOCREATEDB
                    NOCREATEROLE
                    NOINHERIT
                    NOREPLICATION
                    NOBYPASSRLS
                    PASSWORD %s;
                """
            ).format(role_id),
            (password,),
        )

    # Revoke any inherited/group role memberships to prevent accidental privilege escalation
    cur.execute(
        """
        SELECT r_parent.rolname
        FROM pg_auth_members m
        JOIN pg_roles r_member ON r_member.oid = m.member
        JOIN pg_roles r_parent ON r_parent.oid = m.roleid
        WHERE r_member.rolname = %s;
        """,
        (role_name,),
    )
    for (parent_role,) in cur.fetchall():
        cur.execute(
            sql.SQL("REVOKE {} FROM {};").format(
                sql.Identifier(parent_role),
                role_id,
            )
        )


def configure_rbac(conn: psycopg2.extensions.connection, cfg: DBConfig) -> None:
    """Provision restricted matcher & evaluator roles and enforce schema-level RBAC."""
    db_id = sql.Identifier(cfg.database)
    matcher_id = sql.Identifier(cfg.matching_user)
    eval_id = sql.Identifier(cfg.eval_user)

    try:
        with conn.cursor() as cur:
            _upsert_restricted_role(cur, cfg.matching_user, cfg.matching_password)
            _upsert_restricted_role(cur, cfg.eval_user, cfg.eval_password)

            # Defensive baseline: strip PUBLIC access across database & schemas
            cur.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC;").format(db_id))
            cur.execute("REVOKE ALL ON SCHEMA public, raw, matching, eval, review FROM PUBLIC;")
            cur.execute("REVOKE ALL ON ALL TABLES IN SCHEMA raw, matching, eval, review FROM PUBLIC;")
            cur.execute("REVOKE ALL ON ALL SEQUENCES IN SCHEMA raw, matching, eval, review FROM PUBLIC;")

            # ------------------------------------------------------------------
            # Matching pipeline role: raw (RO) + matching (split RO, outputs RW) + review (RW queue, append audit)
            # EXPLICITLY ZERO PRIVILEGES on eval schema!
            # ------------------------------------------------------------------
            cur.execute(sql.SQL("REVOKE ALL ON SCHEMA eval FROM {};").format(matcher_id))
            cur.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA eval FROM {};").format(matcher_id))
            cur.execute(sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA eval FROM {};").format(matcher_id))
            cur.execute(sql.SQL("REVOKE ALL ON SCHEMA public FROM {};").format(matcher_id))

            cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {};").format(db_id, matcher_id))
            cur.execute(sql.SQL("GRANT USAGE ON SCHEMA raw, matching, review TO {};").format(matcher_id))
            cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA raw TO {};").format(matcher_id))
            cur.execute(sql.SQL("GRANT SELECT ON matching.split_records TO {};").format(matcher_id))
            cur.execute(
                sql.SQL(
                    "GRANT SELECT, INSERT, UPDATE, DELETE ON "
                    "matching.predicted_entities, matching.record_entity_assignments TO {};"
                ).format(matcher_id)
            )
            cur.execute(
                sql.SQL(
                    "GRANT SELECT, INSERT, UPDATE ON review.review_queue TO {};"
                ).format(matcher_id)
            )
            cur.execute(
                sql.SQL(
                    "GRANT SELECT, INSERT ON review.review_decision_audit TO {};"
                ).format(matcher_id)
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA raw GRANT SELECT ON TABLES TO {};").format(
                    matcher_id
                )
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA eval REVOKE ALL ON TABLES FROM {};").format(
                    matcher_id
                )
            )

            # ------------------------------------------------------------------
            # Evaluation role: strictly read-only across raw, matching, eval, and review
            # ------------------------------------------------------------------
            cur.execute(sql.SQL("REVOKE ALL ON SCHEMA public FROM {};").format(eval_id))
            cur.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA raw, matching, eval, review FROM {};").format(eval_id))
            cur.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {};").format(db_id, eval_id))
            cur.execute(sql.SQL("GRANT USAGE ON SCHEMA raw, matching, eval, review TO {};").format(eval_id))
            cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA raw, matching, eval, review TO {};").format(eval_id))
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA raw GRANT SELECT ON TABLES TO {};").format(eval_id)
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA matching GRANT SELECT ON TABLES TO {};").format(eval_id)
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA eval GRANT SELECT ON TABLES TO {};").format(eval_id)
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA review GRANT SELECT ON TABLES TO {};").format(eval_id)
            )

        conn.commit()
        print(
            f"[init_db] RBAC configured: matcher='{cfg.matching_user}' (eval DENIED), "
            f"evaluator='{cfg.eval_user}' (read-only)."
        )
    except Exception:
        conn.rollback()
        raise


def init_database(cfg: DBConfig | None = None) -> None:
    """Create database if needed, apply SQL migrations, and enforce RBAC."""
    c = cfg or get_db_config()
    ensure_database_exists(c)
    conn = connect_admin(c)
    try:
        apply_migrations(conn)
        configure_rbac(conn, c)
    finally:
        conn.close()


def main() -> None:
    init_database()


if __name__ == "__main__":
    main()
