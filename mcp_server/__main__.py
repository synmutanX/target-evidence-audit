"""Run the snapshot-backed MCP server over stdio."""

from __future__ import annotations

import argparse
from pathlib import Path

from mcp_server.server import create_server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Serve the pinned snapshot as MCP tools over stdio."
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Snapshot directory (defaults to data/snapshot).",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Optional JSONL path for tool-call traces.",
    )
    args = parser.parse_args(argv)
    server = create_server(args.snapshot_dir, trace_path=args.trace)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
