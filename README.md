# MCP SQL Memory Server

A self hosted dynamic memory server that gives AI agents long term localized memory backed by SQL Server. Instead of dumping chat logs into a vector database this system maintains a living knowledge graph with temporal fact tracking and multi tenant isolation.

## How it works

User text goes through an LLM extraction engine that pulls out subject predicate object triples. Those facts get stored in SQL Server with scoping columns for tenant project and user. When a fact contradicts an older one the old fact gets retired automatically and the new one becomes active. Nothing ever gets deleted so you always have a full history.

## Project structure

```
mcp_server.py       # FastMCP server with resource and tool endpoints
db_manager.py       # SQL Server database layer with schema and CRUD
extractor.py        # LLM extraction engine using OpenAI
```

## Requirements

- Python 3.10+
- SQL Server with ODBC Driver 18
- OpenAI API key

```bash
pip install fastmcp pyodbc openai
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| MEMORY_DB_DRIVER | {ODBC Driver 18 for SQL Server} | ODBC driver name |
| MEMORY_DB_SERVER | localhost | SQL Server host |
| MEMORY_DB_NAME | AgentMemoryDB | Database name |
| MEMORY_DB_UID | None | SQL auth username or leave empty for Windows auth |
| MEMORY_DB_PWD | None | SQL auth password |
| MEMORY_DB_ENCRYPT | yes | Encrypt connection |
| MEMORY_DB_TRUST_SERVER_CERT | yes | Trust self signed certs |
| OPENAI_API_KEY | None | OpenAI API key (if using OpenAI) |
| GROQ_API_KEY | None | Groq API key (if using Groq) |
| MEMORY_EXTRACTION_MODEL | groq/compound-mini / gpt-4o-mini | Model used for fact extraction |

## Running the server

```bash
python mcp_server.py
```

The server runs over stdio transport which is what Claude Desktop and Cursor expect.

## Claude Desktop configuration

Add the following to your `claude_desktop_config.json` file located at `%APPDATA%\Claude\claude_desktop_config.json` on Windows or `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS.

```json
{
  "mcpServers": {
    "dynamic-memory-server": {
      "command": "/path/to/venv/bin/python",
      "args": [
        "/absolute/path/to/mcp-sql-memory/mcp_server.py"
      ],
      "env": {
        "MEMORY_DB_DRIVER": "{ODBC Driver 18 for SQL Server}",
        "MEMORY_DB_SERVER": "localhost",
        "MEMORY_DB_NAME": "AgentMemoryDB",
        "MEMORY_DB_UID": "your_sql_user",
        "MEMORY_DB_PWD": "your_sql_password",
        "MEMORY_DB_ENCRYPT": "yes",
        "MEMORY_DB_TRUST_SERVER_CERT": "yes",
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

Replace the placeholder paths and credentials with your actual values. A template file is also available at `claude_desktop_config.example.json`.

## MCP endpoints

### Resource

`memory://{tenant}/{project}/{user}/active` returns all currently active facts for a given scope as a readable list.

### Tool

`remember_fact` accepts raw user text plus tenant project and user then extracts facts and saves them to the database. Returns a summary of how many facts were extracted and saved.
