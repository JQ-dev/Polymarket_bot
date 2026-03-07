"""CLI entry point for the LMSR trading bot."""

from __future__ import annotations

import argparse
import sys

import structlog

from .bot import LMSRBot
from .config import BotConfig

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polymarket LMSR Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry run on a specific market
  lmsr-bot --market 0x1234...abcd --dry-run

  # Live trading with quarter Kelly
  lmsr-bot --market 0x1234...abcd --kelly 0.25

  # Multiple markets
  lmsr-bot --market 0xaaa...111 --market 0xbbb...222
        """,
    )
    parser.add_argument(
        "--market",
        action="append",
        dest="markets",
        help="Condition ID of a market to trade (can specify multiple times)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Simulate orders without submitting (default: True)",
    )
    parser.add_argument(
        "--kelly",
        type=float,
        default=None,
        help="Kelly fraction (default: 0.25, NEVER use 1.0 on fast markets)",
    )
    parser.add_argument(
        "--bankroll",
        type=float,
        default=None,
        help="Available bankroll in USDC",
    )
    parser.add_argument(
        "--max-position",
        type=float,
        default=None,
        help="Maximum position size in USDC",
    )
    parser.add_argument(
        "--max-daily-loss",
        type=float,
        default=None,
        help="Maximum daily loss in USDC",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Seconds between polling cycles (default: 5.0)",
    )
    parser.add_argument(
        "--min-edge",
        type=float,
        default=None,
        help="Minimum edge (EV) required to trade (default: 0.03)",
    )
    parser.add_argument(
        "--liquidity-b",
        type=float,
        default=None,
        help="LMSR liquidity parameter b (default: 100000)",
    )

    args = parser.parse_args()

    # Build config from env + CLI overrides
    config = BotConfig()

    if args.dry_run is not None:
        config.dry_run = args.dry_run
    if args.kelly is not None:
        config.kelly_fraction = args.kelly
    if args.bankroll is not None:
        config.bankroll_usdc = args.bankroll
    if args.max_position is not None:
        config.max_position_usdc = args.max_position
    if args.max_daily_loss is not None:
        config.max_daily_loss_usdc = args.max_daily_loss
    if args.poll_interval is not None:
        config.poll_interval_seconds = args.poll_interval
    if args.min_edge is not None:
        config.min_edge = args.min_edge
    if args.liquidity_b is not None:
        config.lmsr_liquidity_b = args.liquidity_b
    if args.markets:
        config.markets = args.markets

    if not config.markets:
        logger.error("no_markets", msg="Provide at least one --market <condition_id>")
        sys.exit(1)

    if config.kelly_fraction >= 1.0:
        logger.warning(
            "full_kelly_warning",
            msg="NEVER full Kelly on 5min markets! Consider --kelly 0.25",
        )

    # Initialize and run
    bot = LMSRBot(config)
    for cid in config.markets:
        bot.add_market(cid)

    logger.info(
        "config_summary",
        dry_run=config.dry_run,
        kelly=config.kelly_fraction,
        bankroll=config.bankroll_usdc,
        max_position=config.max_position_usdc,
        max_daily_loss=config.max_daily_loss_usdc,
        min_edge=config.min_edge,
        liquidity_b=config.lmsr_liquidity_b,
        n_markets=len(config.markets),
    )

    bot.run()


if __name__ == "__main__":
    main()
