"""CLI entry point for the web dashboard."""

from __future__ import annotations

import argparse

from .config import BotConfig
from .dashboard import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="LMSR Bot Web Dashboard")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5050, help="Port (default: 5050)")
    parser.add_argument("--db", default=None, help="Path to SQLite database file")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")

    args = parser.parse_args()
    config = BotConfig()
    app = create_app(config=config, db_path=args.db)

    print(f"\n  LMSR Bot Dashboard running at http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
