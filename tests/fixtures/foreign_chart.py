"""Fully fictional Yahoo foreign-chart payloads for offline tests."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any


def foreign_chart(
    symbol: str,
    observations: tuple[tuple[datetime, float | int | None], ...],
    *,
    currency: str,
    timezone: str | None = None,
    financial_currency: str | None = None,
    regular_market_time: int | None = None,
    events: dict[str, Any] | None = None,
) -> bytes:
    """Serialize fictional Yahoo chart observations with explicit metadata."""
    result: dict[str, Any] = {
        "meta": {
            "symbol": symbol,
            "currency": currency,
            "financialCurrency": financial_currency,
            "exchangeTimezoneName": timezone,
        },
        "timestamp": [int(instant.timestamp()) for instant, _ in observations],
        "indicators": {
            "quote": [{"close": [close for _, close in observations]}],
        },
    }
    if regular_market_time is not None:
        result["meta"]["regularMarketTime"] = regular_market_time
    if events is not None:
        result["events"] = events
    return json.dumps({"chart": {"result": [result], "error": None}}).encode()
