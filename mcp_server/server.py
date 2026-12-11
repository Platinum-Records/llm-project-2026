"""Standalone stdio entry point: python -m mcp_server.server."""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .syllable_counter import syllable_counter
from .rhyme_checker import rhyme_checker
from .retrieve_context import retrieve_context
from .toxicity_check import toxicity_check
from .ingest_dataset import ingest_dataset
from .dialect_lookup import dialect_lookup
from .meaning_check import meaning_check


server = MCPServer("Transylvanian Folk & Rap")
for tool in (syllable_counter, rhyme_checker, retrieve_context, dialect_lookup, meaning_check, toxicity_check):
    server.tool(
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
        structured_output=True,
    )(tool)
# ingest_dataset writes data/raw/ and data/processed/ (and Qdrant with index=true);
# it never overwrites or deletes a file, and dry_run is the default.
server.tool(
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                idempotent_hint=False, open_world_hint=False),
    structured_output=True,
)(ingest_dataset)


if __name__ == "__main__":
    server.run(transport="stdio")
