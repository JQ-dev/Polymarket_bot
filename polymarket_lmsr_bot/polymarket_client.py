"""
Polymarket CLOB API client.

Wraps the py-clob-client SDK for order placement, market data retrieval,
and position management on Polymarket's Central Limit Order Book.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from enum import Enum

import structlog

logger = structlog.get_logger()


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class MarketInfo:
    """Snapshot of a Polymarket binary market."""

    condition_id: str
    question: str
    outcome_yes_token: str
    outcome_no_token: str
    yes_price: float
    no_price: float
    volume_24h: float
    liquidity: float
    end_date: str
    active: bool


@dataclass
class OrderResult:
    """Result from placing an order."""

    order_id: str
    status: str
    filled_size: float
    avg_price: float
    timestamp: float


class PolymarketClient:
    """Client for interacting with Polymarket's CLOB API.

    Parameters
    ----------
    api_key : str or None
        CLOB API key (defaults to POLYMARKET_API_KEY env var).
    api_secret : str or None
        CLOB API secret.
    api_passphrase : str or None
        CLOB API passphrase.
    chain_id : int
        Polygon chain ID (137 for mainnet).
    base_url : str
        CLOB API base URL.
    dry_run : bool
        If True, simulate orders without submitting.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        api_passphrase: str | None = None,
        private_key: str | None = None,
        chain_id: int = 137,
        base_url: str = "https://clob.polymarket.com",
        dry_run: bool = True,
    ) -> None:
        self.api_key = api_key or os.getenv("POLYMARKET_API_KEY", "")
        self.api_secret = api_secret or os.getenv("POLYMARKET_API_SECRET", "")
        self.api_passphrase = api_passphrase or os.getenv("POLYMARKET_API_PASSPHRASE", "")
        self.private_key = private_key or os.getenv("PRIVATE_KEY", "")
        self.chain_id = chain_id
        self.base_url = base_url
        self.dry_run = dry_run
        self._client = None

    def connect(self) -> None:
        """Initialize the py-clob-client connection."""
        try:
            from py_clob_client.client import ClobClient

            self._client = ClobClient(
                self.base_url,
                key=self.api_key,
                chain_id=self.chain_id,
                signature_type=2,  # POLY_GNOSIS_SAFE
                funder=self.private_key,
            )
            # Derive API creds if not provided
            if not self.api_key:
                logger.warning("no_api_key", msg="Running without API credentials")
            logger.info("clob_connected", base_url=self.base_url, dry_run=self.dry_run)
        except ImportError:
            logger.warning(
                "py_clob_client_not_installed",
                msg="Install py-clob-client for live trading. Running in offline mode.",
            )
            self._client = None

    def get_market(self, condition_id: str) -> MarketInfo | None:
        """Fetch market info by condition ID."""
        if self._client is None:
            logger.error("client_not_connected")
            return None
        try:
            market = self._client.get_market(condition_id)
            tokens = market.get("tokens", [])
            yes_token = tokens[0] if tokens else {}
            no_token = tokens[1] if len(tokens) > 1 else {}
            return MarketInfo(
                condition_id=condition_id,
                question=market.get("question", ""),
                outcome_yes_token=yes_token.get("token_id", ""),
                outcome_no_token=no_token.get("token_id", ""),
                yes_price=float(yes_token.get("price", 0)),
                no_price=float(no_token.get("price", 0)),
                volume_24h=float(market.get("volume_num_24hr", 0)),
                liquidity=float(market.get("liquidity_num", 0)),
                end_date=market.get("end_date_iso", ""),
                active=market.get("active", False),
            )
        except Exception:
            logger.exception("get_market_failed", condition_id=condition_id)
            return None

    def get_orderbook(self, token_id: str) -> dict:
        """Fetch the order book for a token."""
        if self._client is None:
            return {"bids": [], "asks": []}
        try:
            return self._client.get_order_book(token_id)
        except Exception:
            logger.exception("get_orderbook_failed", token_id=token_id)
            return {"bids": [], "asks": []}

    def get_midpoint(self, token_id: str) -> float | None:
        """Get the midpoint price from the order book."""
        if self._client is None:
            return None
        try:
            mid = self._client.get_midpoint(token_id)
            return float(mid) if mid is not None else None
        except Exception:
            logger.exception("get_midpoint_failed", token_id=token_id)
            return None

    def place_order(
        self,
        token_id: str,
        side: Side,
        size: float,
        price: float,
    ) -> OrderResult | None:
        """Place a limit order on the CLOB.

        Parameters
        ----------
        token_id : str
            The outcome token to trade.
        side : Side
            BUY or SELL.
        size : float
            Number of shares.
        price : float
            Limit price (0-1 range for binary outcomes).
        """
        log = logger.bind(
            token_id=token_id, side=side.value, size=size, price=price, dry_run=self.dry_run
        )

        if self.dry_run:
            log.info("dry_run_order")
            return OrderResult(
                order_id="DRY_RUN",
                status="SIMULATED",
                filled_size=size,
                avg_price=price,
                timestamp=time.time(),
            )

        if self._client is None:
            log.error("client_not_connected")
            return None

        try:
            from py_clob_client.order_builder.constants import BUY as CLOB_BUY
            from py_clob_client.order_builder.constants import SELL as CLOB_SELL

            clob_side = CLOB_BUY if side == Side.BUY else CLOB_SELL

            order_args = {
                "token_id": token_id,
                "price": price,
                "size": size,
                "side": clob_side,
            }

            signed_order = self._client.create_order(order_args)
            result = self._client.post_order(signed_order)

            log.info("order_placed", result=result)
            return OrderResult(
                order_id=result.get("orderID", ""),
                status=result.get("status", "UNKNOWN"),
                filled_size=size,
                avg_price=price,
                timestamp=time.time(),
            )
        except Exception:
            log.exception("order_failed")
            return None

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order."""
        if self._client is None or self.dry_run:
            return True
        try:
            self._client.cancel(order_id)
            return True
        except Exception:
            logger.exception("cancel_failed", order_id=order_id)
            return False

    def get_positions(self) -> list[dict]:
        """Get current open positions."""
        if self._client is None:
            return []
        try:
            # This depends on the specific py-clob-client version
            return []  # Implement based on API version
        except Exception:
            logger.exception("get_positions_failed")
            return []
