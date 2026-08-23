"""
db_manager.py
==================================================================
Module 1: Database Layer for the Self-Hosted Dynamic Memory Server
==================================================================

Purpose
-------
This module owns all direct interaction with the SQL Server backing
store. It is responsible for:

    1. Defining and provisioning the T-SQL schema for a lightweight
       temporal Knowledge Graph (`Entities` + `Relations`).
    2. Reading the currently "true" facts for a given tenant / project
       / user scope (`get_active_context`).
    3. Writing new facts while automatically retiring any facts they
       contradict, using temporal-validity columns (`upsert_relation`).

Design notes
------------
* Every row in both tables is scoped by (TenantID, ProjectID, UserID).
  This is a hard multi-tenancy boundary -- every query in this module
  filters on all three columns. Never relax this without a very good
  reason.
* "Contradiction" is defined at the (Subject, Predicate) level within
  a scope. E.g. (User, USES_LANGUAGE, React) and
  (User, USES_LANGUAGE, Python) contradict each other because they
  share the same Subject + Predicate but differ in Object. When a new
  fact arrives that shares Subject+Predicate with an existing ACTIVE
  fact but has a different Object, the old fact is soft-retired
  (IsActive = 0, ValidTo = now) and the new fact is inserted as the
  new source of truth. This is intentionally conservative -- it does
  NOT try to disambiguate one-to-many vs one-to-one relationships. If
  a predicate should allow multiple simultaneous active objects (e.g.
  KNOWS_LANGUAGE, where a person can know several languages at once),
  pass `allow_multiple=True` to `upsert_relation`.
* Nothing in this file ever DELETEs a fact. History is preserved via
  IsActive/ValidFrom/ValidTo so the graph can always answer "what did
  we believe, and when."

This file intentionally does NOT talk to any LLM. It is a pure data
access layer so it can be unit-tested in isolation and swapped out
(e.g. for Postgres) without touching the extraction engine (Module 2).
"""

import os
import logging
import datetime as dt
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Generator

import pyodbc

# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
logger = logging.getLogger("memory_server.db_manager")
logging.basicConfig(level=logging.INFO)

# ----------------------------------------------------------------------
# Connection configuration
# ----------------------------------------------------------------------
# Pulled from environment variables so credentials never live in code.
# Set these in your shell / .env / secrets manager before running.
DB_DRIVER = os.getenv("MEMORY_DB_DRIVER", "{ODBC Driver 18 for SQL Server}")
DB_SERVER = os.getenv("MEMORY_DB_SERVER", "localhost")
DB_NAME = os.getenv("MEMORY_DB_NAME", "AgentMemoryDB")
DB_UID = os.getenv("MEMORY_DB_UID")          # None -> fall back to trusted connection
DB_PWD = os.getenv("MEMORY_DB_PWD")
DB_ENCRYPT = os.getenv("MEMORY_DB_ENCRYPT", "yes")
DB_TRUST_CERT = os.getenv("MEMORY_DB_TRUST_SERVER_CERT", "yes")  # set "no" in prod with a real cert


def _build_connection_string() -> str:
    """
    Builds an ODBC connection string. Falls back to Windows/AD trusted
    connection if no UID/PWD are supplied -- otherwise uses SQL auth.
    """
    base = (
        f"DRIVER={DB_DRIVER};"
        f"SERVER={DB_SERVER};"
        f"DATABASE={DB_NAME};"
        f"Encrypt={DB_ENCRYPT};"
        f"TrustServerCertificate={DB_TRUST_CERT};"
    )
    if DB_UID and DB_PWD:
        return base + f"UID={DB_UID};PWD={DB_PWD};"
    return base + "Trusted_Connection=yes;"


@contextmanager
def get_connection() -> Generator[pyodbc.Connection, None, None]:
    """
    Context-managed pyodbc connection. Guarantees the connection is
    always closed, and that a whole unit of work either fully commits
    or fully rolls back.

    Usage:
        with get_connection() as conn:
            cursor = conn.cursor()
            ...
    """
    conn = pyodbc.connect(_build_connection_string(), autocommit=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------
# Every CREATE TABLE is guarded with an IF OBJECT_ID(...) IS NULL check
# so this script is safe to run repeatedly (idempotent provisioning).
# NOTE: no 'GO' batch separators -- 'GO' is an SSMS/sqlcmd convention,
# not real T-SQL, and pyodbc's cursor.execute() can't parse it.
SCHEMA_SQL = """
-- ============================================================
-- Entities: the "nodes" of the knowledge graph.
-- Anything that can be a Subject or Object of a fact -- people,
-- technologies, preferences, projects, companies, etc.
-- ============================================================
IF OBJECT_ID(N'dbo.Entities', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Entities (
        EntityID        BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,

        -- Multi-tenant scoping boundary. Every read/write MUST filter
        -- on all three of these columns.
        TenantID        NVARCHAR(100)   NOT NULL,
        ProjectID       NVARCHAR(100)   NOT NULL,
        UserID          NVARCHAR(100)   NOT NULL,

        EntityName      NVARCHAR(500)   NOT NULL,   -- e.g. "Python", "React", "User"
        EntityType      NVARCHAR(100)   NULL,       -- e.g. "Technology", "Person", "Preference"

        CreatedAt       DATETIME2(3)    NOT NULL CONSTRAINT DF_Entities_CreatedAt DEFAULT SYSUTCDATETIME(),

        -- Temporal validity boundary (entities themselves are rarely
        -- retired, but the columns are kept for symmetry and for
        -- future use-cases like merging duplicate entities).
        IsActive        BIT             NOT NULL CONSTRAINT DF_Entities_IsActive DEFAULT 1,
        ValidFrom       DATETIME2(3)    NOT NULL CONSTRAINT DF_Entities_ValidFrom DEFAULT SYSUTCDATETIME(),
        ValidTo         DATETIME2(3)    NULL
    );

    -- Fast lookup / de-duplication of an entity by name within a scope.
    CREATE UNIQUE INDEX UX_Entities_Scope_Name
        ON dbo.Entities (TenantID, ProjectID, UserID, EntityName)
        WHERE IsActive = 1;
END;

-- ============================================================
-- Relations: the "edges" of the knowledge graph.
-- A single fact: (Subject) --[Predicate]--> (Object), scoped to a
-- tenant/project/user, valid for some window of time.
-- ============================================================
IF OBJECT_ID(N'dbo.Relations', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Relations (
        RelationID       BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,

        -- Multi-tenant scoping boundary.
        TenantID         NVARCHAR(100)  NOT NULL,
        ProjectID        NVARCHAR(100)  NOT NULL,
        UserID           NVARCHAR(100)  NOT NULL,

        SubjectEntityID  BIGINT         NOT NULL,
        PredicateType    NVARCHAR(200)  NOT NULL,   -- e.g. "USES_LANGUAGE", "PREFERS", "WORKS_AT"
        ObjectEntityID   BIGINT         NOT NULL,

        Confidence       FLOAT          NULL,       -- 0.0 - 1.0, supplied by the LLM extractor
        SourceText       NVARCHAR(MAX)  NULL,       -- raw utterance this fact came from (audit trail)

        CreatedAt        DATETIME2(3)   NOT NULL CONSTRAINT DF_Relations_CreatedAt DEFAULT SYSUTCDATETIME(),

        -- Temporal validity boundary -- this is how changing facts are
        -- handled without ever deleting history.
        IsActive         BIT            NOT NULL CONSTRAINT DF_Relations_IsActive DEFAULT 1,
        ValidFrom        DATETIME2(3)   NOT NULL CONSTRAINT DF_Relations_ValidFrom DEFAULT SYSUTCDATETIME(),
        ValidTo          DATETIME2(3)   NULL,

        CONSTRAINT FK_Relations_Subject FOREIGN KEY (SubjectEntityID) REFERENCES dbo.Entities (EntityID),
        CONSTRAINT FK_Relations_Object  FOREIGN KEY (ObjectEntityID)  REFERENCES dbo.Entities (EntityID)
    );

    -- Hot-path index: "give me every active fact for this scope."
    CREATE INDEX IX_Relations_ActiveScope
        ON dbo.Relations (TenantID, ProjectID, UserID, IsActive)
        INCLUDE (SubjectEntityID, PredicateType, ObjectEntityID, ValidFrom, ValidTo, Confidence);

    -- Contradiction-detection index: "does this Subject already have
    -- an active fact for this Predicate?"
    CREATE INDEX IX_Relations_ContradictionLookup
        ON dbo.Relations (TenantID, ProjectID, UserID, SubjectEntityID, PredicateType, IsActive);
END;
"""


def initialize_database() -> None:
    """
    Idempotently provisions the Entities and Relations tables (and
    their indexes) if they do not already exist. Safe to call on
    every application startup.
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(SCHEMA_SQL)
        logger.info("Database schema verified/created successfully.")


# ----------------------------------------------------------------------
# Entity resolution
# ----------------------------------------------------------------------
def get_or_create_entity(
    cursor: pyodbc.Cursor,
    tenant: str,
    project: str,
    user: str,
    entity_name: str,
    entity_type: Optional[str] = None,
) -> int:
    """
    Resolves an entity by (scope, name), creating it if it doesn't
    exist yet. Returns the EntityID.

    NOTE: this expects to be called with a cursor from an already-open
    connection/transaction, so entity creation and relation creation
    stay atomic (see `upsert_relation`).
    """
    entity_name = entity_name.strip()

    cursor.execute(
        """
        SELECT EntityID FROM dbo.Entities
        WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
          AND EntityName = ? AND IsActive = 1
        """,
        (tenant, project, user, entity_name),
    )
    row = cursor.fetchone()
    if row:
        return row.EntityID

    cursor.execute(
        """
        INSERT INTO dbo.Entities (TenantID, ProjectID, UserID, EntityName, EntityType)
        OUTPUT INSERTED.EntityID
        VALUES (?, ?, ?, ?, ?)
        """,
        (tenant, project, user, entity_name, entity_type),
    )
    new_id = cursor.fetchone().EntityID
    logger.debug(
        f"Created new entity '{entity_name}' (ID={new_id}) in scope {tenant}/{project}/{user}"
    )
    return new_id


# ----------------------------------------------------------------------
# Read path
# ----------------------------------------------------------------------
def get_active_context(tenant: str, project: str, user: str) -> List[Dict[str, Any]]:
    """
    Returns every currently-active fact for the given scope, as a list
    of plain dicts, ready to be serialized/injected into an LLM prompt
    as grounding context.

    Each dict has the shape:
        {
            "relation_id": int,
            "subject": str,
            "subject_type": str | None,
            "predicate": str,
            "object": str,
            "object_type": str | None,
            "confidence": float | None,
            "valid_from": datetime,
        }
    """
    query = """
        SELECT
            r.RelationID,
            s.EntityName  AS SubjectName,
            s.EntityType  AS SubjectType,
            r.PredicateType,
            o.EntityName  AS ObjectName,
            o.EntityType  AS ObjectType,
            r.Confidence,
            r.ValidFrom
        FROM dbo.Relations r
        INNER JOIN dbo.Entities s ON s.EntityID = r.SubjectEntityID
        INNER JOIN dbo.Entities o ON o.EntityID = r.ObjectEntityID
        WHERE r.TenantID = ? AND r.ProjectID = ? AND r.UserID = ?
          AND r.IsActive = 1
        ORDER BY r.ValidFrom DESC;
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, (tenant, project, user))
        rows = cursor.fetchall()

        return [
            {
                "relation_id": row.RelationID,
                "subject": row.SubjectName,
                "subject_type": row.SubjectType,
                "predicate": row.PredicateType,
                "object": row.ObjectName,
                "object_type": row.ObjectType,
                "confidence": row.Confidence,
                "valid_from": row.ValidFrom,
            }
            for row in rows
        ]


# ----------------------------------------------------------------------
# Write path
# ----------------------------------------------------------------------
def upsert_relation(
    tenant: str,
    project: str,
    user: str,
    subject_name: str,
    predicate: str,
    object_name: str,
    subject_type: Optional[str] = None,
    object_type: Optional[str] = None,
    confidence: Optional[float] = None,
    source_text: Optional[str] = None,
    allow_multiple: bool = False,
) -> int:
    """
    Inserts a new fact, automatically retiring any contradicting
    active fact first.

    Contradiction rule: within the given scope, if there is already an
    ACTIVE relation with the same (SubjectEntityID, PredicateType) but
    a DIFFERENT ObjectEntityID, it is considered outdated/contradicted.
    That row is soft-retired (IsActive=0, ValidTo=now) before the new
    fact is inserted.

    If `allow_multiple=True`, the contradiction check is skipped --
    useful for naturally multi-valued predicates (e.g. KNOWS_LANGUAGE,
    where several can be true for the same subject at once).

    If the exact same (Subject, Predicate, Object) fact already exists
    and is active, this call is a no-op (idempotent) -- it will not
    create a duplicate row.

    Returns the RelationID of the (possibly newly-inserted) active
    relation.
    """
    predicate = predicate.strip().upper().replace(" ", "_")
    now = dt.datetime.utcnow()

    with get_connection() as conn:
        cursor = conn.cursor()

        subject_id = get_or_create_entity(cursor, tenant, project, user, subject_name, subject_type)
        object_id = get_or_create_entity(cursor, tenant, project, user, object_name, object_type)

        # 1. Look for an existing IDENTICAL active fact -> idempotent no-op.
        cursor.execute(
            """
            SELECT RelationID FROM dbo.Relations
            WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
              AND SubjectEntityID = ? AND PredicateType = ? AND ObjectEntityID = ?
              AND IsActive = 1
            """,
            (tenant, project, user, subject_id, predicate, object_id),
        )
        existing_identical = cursor.fetchone()
        if existing_identical:
            logger.debug(
                f"Fact ({subject_name} -{predicate}-> {object_name}) already active; "
                f"skipping duplicate insert."
            )
            return existing_identical.RelationID

        # 2. Unless contradictions are explicitly allowed for this
        #    predicate, retire any other active fact that shares this
        #    Subject + Predicate (this IS the "React -> Python" case).
        if not allow_multiple:
            cursor.execute(
                """
                UPDATE dbo.Relations
                SET IsActive = 0,
                    ValidTo = ?
                WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
                  AND SubjectEntityID = ? AND PredicateType = ?
                  AND IsActive = 1
                """,
                (now, tenant, project, user, subject_id, predicate),
            )
            if cursor.rowcount > 0:
                logger.info(
                    f"Retired {cursor.rowcount} contradicting fact(s) for "
                    f"({subject_name} -{predicate}-> ...) in scope {tenant}/{project}/{user}."
                )

        # 3. Insert the new fact as the current source of truth.
        cursor.execute(
            """
            INSERT INTO dbo.Relations (
                TenantID, ProjectID, UserID,
                SubjectEntityID, PredicateType, ObjectEntityID,
                Confidence, SourceText,
                IsActive, ValidFrom
            )
            OUTPUT INSERTED.RelationID
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                tenant, project, user,
                subject_id, predicate, object_id,
                confidence, source_text,
                now,
            ),
        )
        new_relation_id = cursor.fetchone().RelationID
        logger.info(
            f"Inserted new fact (RelationID={new_relation_id}): "
            f"{subject_name} -{predicate}-> {object_name}"
        )
        return new_relation_id


# ----------------------------------------------------------------------
# Retire path (soft delete)
# ----------------------------------------------------------------------
def retire_relation(
    tenant: str,
    project: str,
    user: str,
    subject_name: str,
    predicate: str,
    object_name: str,
) -> int:
    """
    Soft-retires a specific active fact by setting IsActive=0 and
    ValidTo=now. Returns the number of rows retired (0 if the fact
    was not found or was already retired).
    """
    predicate = predicate.strip().upper().replace(" ", "_")
    now = dt.datetime.utcnow()

    with get_connection() as conn:
        cursor = conn.cursor()

        # resolve subject entity
        cursor.execute(
            """
            SELECT EntityID FROM dbo.Entities
            WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
              AND EntityName = ? AND IsActive = 1
            """,
            (tenant, project, user, subject_name.strip()),
        )
        subject_row = cursor.fetchone()
        if not subject_row:
            logger.info(f"retire_relation: subject '{subject_name}' not found")
            return 0

        # resolve object entity
        cursor.execute(
            """
            SELECT EntityID FROM dbo.Entities
            WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
              AND EntityName = ? AND IsActive = 1
            """,
            (tenant, project, user, object_name.strip()),
        )
        object_row = cursor.fetchone()
        if not object_row:
            logger.info(f"retire_relation: object '{object_name}' not found")
            return 0

        # retire the matching active relation
        cursor.execute(
            """
            UPDATE dbo.Relations
            SET IsActive = 0, ValidTo = ?
            WHERE TenantID = ? AND ProjectID = ? AND UserID = ?
              AND SubjectEntityID = ? AND PredicateType = ? AND ObjectEntityID = ?
              AND IsActive = 1
            """,
            (now, tenant, project, user, subject_row.EntityID, predicate, object_row.EntityID),
        )
        retired_count = cursor.rowcount
        logger.info(
            f"Retired {retired_count} fact(s): "
            f"{subject_name} -{predicate}-> {object_name} in {tenant}/{project}/{user}"
        )
        return retired_count


# ----------------------------------------------------------------------
# Timeline query (active + retired history for one entity)
# ----------------------------------------------------------------------
def get_entity_timeline(
    tenant: str,
    project: str,
    user: str,
    entity_name: str,
) -> List[Dict[str, Any]]:
    """
    Returns all relations (active AND retired) where the given entity
    appears as either subject or object, ordered by ValidFrom ascending.
    This gives a full chronological audit trail for a single entity.
    """
    query = """
        SELECT
            r.RelationID,
            s.EntityName  AS SubjectName,
            s.EntityType  AS SubjectType,
            r.PredicateType,
            o.EntityName  AS ObjectName,
            o.EntityType  AS ObjectType,
            r.Confidence,
            r.IsActive,
            r.ValidFrom,
            r.ValidTo,
            r.SourceText
        FROM dbo.Relations r
        INNER JOIN dbo.Entities s ON s.EntityID = r.SubjectEntityID
        INNER JOIN dbo.Entities o ON o.EntityID = r.ObjectEntityID
        WHERE r.TenantID = ? AND r.ProjectID = ? AND r.UserID = ?
          AND (s.EntityName = ? OR o.EntityName = ?)
        ORDER BY r.ValidFrom ASC;
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, (tenant, project, user, entity_name.strip(), entity_name.strip()))
        rows = cursor.fetchall()

        return [
            {
                "relation_id": row.RelationID,
                "subject": row.SubjectName,
                "subject_type": row.SubjectType,
                "predicate": row.PredicateType,
                "object": row.ObjectName,
                "object_type": row.ObjectType,
                "confidence": row.Confidence,
                "is_active": bool(row.IsActive),
                "valid_from": row.ValidFrom,
                "valid_to": row.ValidTo,
                "source_text": row.SourceText,
            }
            for row in rows
        ]


# ----------------------------------------------------------------------
# Search query (filter active relations by search term)
# ----------------------------------------------------------------------
def query_relations(
    tenant: str,
    project: str,
    user: str,
    search_term: str,
) -> List[Dict[str, Any]]:
    """
    Returns all active relations where the subject name, predicate,
    or object name contains the search term (case insensitive).
    """
    search_pattern = f"%{search_term.strip()}%"

    query = """
        SELECT
            r.RelationID,
            s.EntityName  AS SubjectName,
            s.EntityType  AS SubjectType,
            r.PredicateType,
            o.EntityName  AS ObjectName,
            o.EntityType  AS ObjectType,
            r.Confidence,
            r.ValidFrom
        FROM dbo.Relations r
        INNER JOIN dbo.Entities s ON s.EntityID = r.SubjectEntityID
        INNER JOIN dbo.Entities o ON o.EntityID = r.ObjectEntityID
        WHERE r.TenantID = ? AND r.ProjectID = ? AND r.UserID = ?
          AND r.IsActive = 1
          AND (
              s.EntityName LIKE ?
              OR r.PredicateType LIKE ?
              OR o.EntityName LIKE ?
          )
        ORDER BY r.ValidFrom DESC;
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, (tenant, project, user, search_pattern, search_pattern, search_pattern))
        rows = cursor.fetchall()

        return [
            {
                "relation_id": row.RelationID,
                "subject": row.SubjectName,
                "subject_type": row.SubjectType,
                "predicate": row.PredicateType,
                "object": row.ObjectName,
                "object_type": row.ObjectType,
                "confidence": row.Confidence,
                "valid_from": row.ValidFrom,
            }
            for row in rows
        ]


# ----------------------------------------------------------------------
# Manual smoke test (only runs when this file is executed directly)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    initialize_database()

    TENANT, PROJECT, USER = "acme_corp", "internal_bot", "user_42"

    upsert_relation(TENANT, PROJECT, USER, "User", "uses_language", "React", source_text="I use React")
    print("Context after fact #1:", get_active_context(TENANT, PROJECT, USER))

    # This should retire the React fact and become the new active one.
    upsert_relation(TENANT, PROJECT, USER, "User", "uses_language", "Python", source_text="I use Python now")
    print("Context after fact #2:", get_active_context(TENANT, PROJECT, USER))

    # Test search
    print("Search for Python:", query_relations(TENANT, PROJECT, USER, "Python"))

    # Test timeline
    print("User timeline:", get_entity_timeline(TENANT, PROJECT, USER, "User"))

