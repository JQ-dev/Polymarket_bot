"""Bot configuration loaded from environment variables."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class BotConfig(BaseModel):
    """Configuration for the LMSR trading bot."""

    # Polymarket API
    api_key: str = Field(default_factory=lambda: os.getenv("POLYMARKET_API_KEY", ""))
    api_secret: str = Field(default_factory=lambda: os.getenv("POLYMARKET_API_SECRET", ""))
    api_passphrase: str = Field(
        default_factory=lambda: os.getenv("POLYMARKET_API_PASSPHRASE", "")
    )
    private_key: str = Field(default_factory=lambda: os.getenv("PRIVATE_KEY", ""))
    chain_id: int = Field(default_factory=lambda: int(os.getenv("CHAIN_ID", "137")))
    clob_api_url: str = Field(
        default_factory=lambda: os.getenv("CLOB_API_URL", "https://clob.polymarket.com")
    )
    dry_run: bool = Field(default_factory=lambda: os.getenv("DRY_RUN", "true").lower() == "true")

    # LMSR parameters
    lmsr_liquidity_b: float = Field(default=100_000.0)

    # Bayesian processor
    bayesian_decay_half_life: float | None = Field(default=None)

    # Position sizing
    bankroll_usdc: float = Field(
        default_factory=lambda: float(os.getenv("MAX_POSITION_USDC", "100.0"))
    )
    max_position_usdc: float = Field(
        default_factory=lambda: float(os.getenv("MAX_POSITION_USDC", "100.0"))
    )
    max_daily_loss_usdc: float = Field(
        default_factory=lambda: float(os.getenv("MAX_DAILY_LOSS_USDC", "50.0"))
    )
    kelly_fraction: float = Field(
        default_factory=lambda: float(os.getenv("KELLY_FRACTION", "0.25"))
    )
    min_edge: float = Field(default=0.03)

    # Bot loop
    poll_interval_seconds: float = Field(default=5.0)
    markets: list[str] = Field(default_factory=list)
