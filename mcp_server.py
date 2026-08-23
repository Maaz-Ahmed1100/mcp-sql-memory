import logging
import traceback
from typing import Any

from fastmcp import FastMCP

import db_manager
import extractor

# setup logging
logger = logging.getLogger("memory_server.mcp")
logging.basicConfig(level=logging.INFO)

# start database
try:
    db_manager.initialize_database()
    logger.info("Database schema initialized successfully")
except Exception as exc:
    # log error if db fails
    logger.error(f"Failed to initialize database on startup {exc}")

# make mcp server
mcp = FastMCP("Dynamic Memory Server")

# get active memory for user
@mcp.resource("memory://{tenant}/{project}/{user}/active")
def get_active_memory(tenant: str, project: str, user: str) -> str:
    # try to get facts
    try:
        facts = db_manager.get_active_context(tenant, project, user)
    except Exception as exc:
        logger.error(f"Resource error for {tenant} {project} {user} {exc}")
        return f"Error retrieving memory context {exc} The database may be unavailable"

    # check if facts exist
    if not facts:
        return f"No active facts stored yet for scope {tenant} {project} {user}"

    # make list of facts
    lines: list[str] = [
        f"Active memory for scope {tenant} {project} {user}",
        f"Total facts {len(facts)}",
        ""
    ]

    # add each fact to list
    for fact in facts:
        confidence_str = (
            f"{fact['confidence']:.2f}" if fact.get("confidence") is not None else "na"
        )
        valid_from_str = (
            fact["valid_from"].strftime("%Y %m %d %H %M UTC")
            if fact.get("valid_from")
            else "unknown"
        )
        lines.append(
            f"Fact {fact['subject']} {fact['predicate']} {fact['object']} "
            f"confidence {confidence_str} since {valid_from_str}"
        )

    return "\n".join(lines)


# save new fact
@mcp.tool()
def remember_fact(text: str, tenant: str, project: str, user: str) -> str:
    # check if text is empty
    if not text or not text.strip():
        return "No text provided"
    
    # check if scope is missing
    if not all([tenant, project, user]):
        return "All scope parameters are required"

    # process text
    try:
        processor = extractor.MemoryProcessor()
        result = processor.process_message(
            text=text.strip(),
            tenant=tenant.strip(),
            project=project.strip(),
            user=user.strip(),
        )
    except Exception as exc:
        logger.error(f"remember_fact failed {traceback.format_exc()}")
        return f"An error occurred while processing the fact {exc}"

    # get results
    extracted = result.get("extracted", 0)
    persisted = result.get("persisted", 0)
    skipped = result.get("skipped", 0)
    relation_ids = result.get("relation_ids", [])

    # make summary
    summary_parts: list[str] = [
        f"Extraction complete for scope {tenant} {project} {user}",
        f"Facts extracted {extracted}",
        f"Facts saved {persisted}",
    ]

    # add skipped info
    if skipped:
        summary_parts.append(
            f"Facts skipped {skipped}"
        )

    # add relation ids
    if relation_ids:
        summary_parts.append(f"Relation IDs {relation_ids}")

    # add error or empty info
    if result.get("error"):
        summary_parts.append(
            f"Extraction error: {result['error']}"
        )
    elif extracted == 0:
        summary_parts.append(
            "No facts found in text"
        )

    return "\n".join(summary_parts)


# retire a specific fact
@mcp.tool()
def forget_fact(
    tenant: str,
    project: str,
    user: str,
    subject: str,
    predicate: str,
    object: str,
) -> str:
    # check if scope is missing
    if not all([tenant, project, user]):
        return "All scope parameters are required"
    if not all([subject, predicate, object]):
        return "Subject predicate and object are all required"

    try:
        retired_count = db_manager.retire_relation(
            tenant=tenant.strip(),
            project=project.strip(),
            user=user.strip(),
            subject_name=subject.strip(),
            predicate=predicate.strip(),
            object_name=object.strip(),
        )
    except Exception as exc:
        logger.error(f"forget_fact failed {traceback.format_exc()}")
        return f"An error occurred while retiring the fact {exc}"

    if retired_count == 0:
        return (
            f"No active fact found matching {subject} {predicate} {object} "
            f"in scope {tenant} {project} {user}"
        )

    return (
        f"Retired {retired_count} fact(s) {subject} {predicate} {object} "
        f"in scope {tenant} {project} {user}"
    )


# search active facts by keyword
@mcp.tool()
def search_memory(tenant: str, project: str, user: str, query: str) -> str:
    # check if scope is missing
    if not all([tenant, project, user]):
        return "All scope parameters are required"
    if not query or not query.strip():
        return "Search query is required"

    try:
        results = db_manager.query_relations(
            tenant=tenant.strip(),
            project=project.strip(),
            user=user.strip(),
            search_term=query.strip(),
        )
    except Exception as exc:
        logger.error(f"search_memory failed {traceback.format_exc()}")
        return f"An error occurred while searching memory {exc}"

    if not results:
        return f"No active facts matching '{query}' in scope {tenant} {project} {user}"

    lines: list[str] = [
        f"Search results for '{query}' in scope {tenant} {project} {user}",
        f"Matches found {len(results)}",
        "",
    ]

    for fact in results:
        confidence_str = (
            f"{fact['confidence']:.2f}" if fact.get("confidence") is not None else "na"
        )
        valid_from_str = (
            fact["valid_from"].strftime("%Y %m %d %H %M UTC")
            if fact.get("valid_from")
            else "unknown"
        )
        lines.append(
            f"Fact {fact['subject']} {fact['predicate']} {fact['object']} "
            f"confidence {confidence_str} since {valid_from_str}"
        )

    return "\n".join(lines)


# get full history for an entity
@mcp.tool()
def get_entity_history(tenant: str, project: str, user: str, entity_name: str) -> str:
    # check if scope is missing
    if not all([tenant, project, user]):
        return "All scope parameters are required"
    if not entity_name or not entity_name.strip():
        return "Entity name is required"

    try:
        timeline = db_manager.get_entity_timeline(
            tenant=tenant.strip(),
            project=project.strip(),
            user=user.strip(),
            entity_name=entity_name.strip(),
        )
    except Exception as exc:
        logger.error(f"get_entity_history failed {traceback.format_exc()}")
        return f"An error occurred while retrieving entity history {exc}"

    if not timeline:
        return f"No history found for entity '{entity_name}' in scope {tenant} {project} {user}"

    lines: list[str] = [
        f"History for entity '{entity_name}' in scope {tenant} {project} {user}",
        f"Total records {len(timeline)}",
        "",
    ]

    for record in timeline:
        status = "ACTIVE" if record.get("is_active") else "RETIRED"
        confidence_str = (
            f"{record['confidence']:.2f}" if record.get("confidence") is not None else "na"
        )
        valid_from_str = (
            record["valid_from"].strftime("%Y %m %d %H %M UTC")
            if record.get("valid_from")
            else "unknown"
        )
        valid_to_str = (
            record["valid_to"].strftime("%Y %m %d %H %M UTC")
            if record.get("valid_to")
            else "present"
        )
        lines.append(
            f"[{status}] {record['subject']} {record['predicate']} {record['object']} "
            f"confidence {confidence_str} from {valid_from_str} to {valid_to_str}"
        )

    return "\n".join(lines)


# run server
if __name__ == "__main__":
    mcp.run(transport="stdio")

