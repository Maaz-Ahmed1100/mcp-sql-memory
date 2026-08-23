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


# run server
if __name__ == "__main__":
    mcp.run(transport="stdio")
