"""Yahoo foreign-market closes and London-fix FX bars in immutable vintages."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import NoReturn, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from exchange_calendars import ExchangeCalendar, get_calendar

from etf_monitor.holdings.foreign_symbols import (
    ForeignExchangeConfig,
    ForeignSymbolError,
    normalize_sedol,
    validate_yahoo_quote_metadata,
)
from etf_monitor.holdings.vintage import (
    VintageError,
    read_vintage_dir,
    sha256_hex,
    write_vintage_dir,
)
from etf_monitor.providers.transport import (
    IntervalChartTransport,
    ProviderTransportError,
)
from etf_monitor.xnys import assert_calendar_pin, xnys_sessions

FOREIGN_MARKET_VINTAGE_FORMAT_VERSION = 1
FOREIGN_PRICE_COLUMNS = (
    "symbol",
    "session_date",
    "local_currency",
    "provider_currency",
    "raw_close",
    "minor_unit_factor",
    "exchange_timezone",
    "calendar",
)
FOREIGN_FX_COLUMNS = (
    "currency",
    "date",
    "symbol",
    "raw_close",
    "financial_currency",
    "quote_currency",
    "usd_per_local",
    "inverted",
)
_LONDON = ZoneInfo("Europe/London")


class ForeignPriceError(ValueError):
    """Indicate malformed Yahoo price, FX, or market-calendar data."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True, slots=True)
class ForeignSplitEvent:
    """One split at the open of a foreign exchange-local session."""

    symbol: str
    session_date: date
    numerator: int
    denominator: int

    @property
    def ratio(self) -> Decimal:
        """Return new shares per old share without binary rounding."""
        return Decimal(self.numerator) / Decimal(self.denominator)


@dataclass(frozen=True, slots=True)
class ForeignDividendEvent:
    """One Yahoo cash-dividend event on the security's local calendar."""

    symbol: str
    ex_date: date
    amount: float


@dataclass(frozen=True, slots=True)
class ForeignMarketStatus:
    """Outcome of one Yahoo component or FX request."""

    kind: str
    symbol: str
    currency: str
    status: str
    reason_code: str | None
    detail: str | None
    exchange_timezone: str | None
    calendar: str | None
    retrieved_at: datetime
    raw_path: str | None
    raw_sha256: str | None
    row_count: int


@dataclass(frozen=True, slots=True)
class ForeignMarketBatch:
    """Foreign closes, London-fix FX rows, events, statuses, and raw payloads."""

    batch_id: str
    started_at: datetime
    start: date
    end_exclusive: date
    exchange_config_sha256: str
    statuses: tuple[ForeignMarketStatus, ...]
    prices: pd.DataFrame
    fx: pd.DataFrame
    splits: tuple[ForeignSplitEvent, ...]
    dividends: tuple[ForeignDividendEvent, ...]
    raw_payloads: Mapping[str, bytes]
    source_started_at: str | None = None


@dataclass(frozen=True, slots=True)
class ForeignMarketVintage:
    """Verified foreign price and FX rows re-derived from raw chart payloads."""

    path: Path
    manifest: dict[str, object]
    prices: pd.DataFrame
    fx: pd.DataFrame
    splits: tuple[ForeignSplitEvent, ...]
    dividends: tuple[ForeignDividendEvent, ...]
    statuses: tuple[ForeignMarketStatus, ...]


@dataclass(frozen=True, slots=True)
class _ParsedChart:
    frame: pd.DataFrame
    splits: tuple[ForeignSplitEvent, ...]
    dividends: tuple[ForeignDividendEvent, ...]


@dataclass(frozen=True, slots=True)
class _ChartMeta:
    result: dict[str, object]
    meta: dict[str, object]
    timestamps: list[int]
    closes: list[object]


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard JSON numeric constant {token!r}")


def _chart_meta(raw: bytes, requested_symbol: str) -> _ChartMeta:
    try:
        payload = json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ForeignPriceError(
            "malformed_payload", f"Yahoo response is not strict JSON: {error}."
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("chart"), dict):
        raise ForeignPriceError("malformed_payload", "Yahoo response lacks chart data.")
    chart = payload["chart"]
    if chart.get("error") is not None:
        raise ForeignPriceError(
            "provider_error", "Yahoo chart reports a provider error."
        )
    results = chart.get("result")
    if (
        not isinstance(results, list)
        or len(results) != 1
        or not isinstance(results[0], dict)
    ):
        raise ForeignPriceError(
            "malformed_payload", "Yahoo chart must contain exactly one result."
        )
    result = cast(dict[str, object], results[0])
    meta_value = result.get("meta")
    if not isinstance(meta_value, dict):
        raise ForeignPriceError("identity_missing", "Yahoo chart has no metadata.")
    meta = cast(dict[str, object], meta_value)
    returned_symbol = meta.get("symbol")
    if returned_symbol != requested_symbol:
        raise ForeignPriceError(
            "provider_symbol_mismatch",
            f"Yahoo returned {returned_symbol!r}, not requested {requested_symbol!r}.",
        )
    timestamp_values = result.get("timestamp", [])
    if timestamp_values is None:
        timestamp_values = []
    if not isinstance(timestamp_values, list) or any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in timestamp_values
    ):
        raise ForeignPriceError(
            "malformed_payload", "Yahoo timestamps must be integer epochs."
        )
    indicators = result.get("indicators")
    if not isinstance(indicators, dict):
        if timestamp_values:
            raise ForeignPriceError(
                "malformed_payload", "Yahoo chart lacks quote indicators."
            )
        return _ChartMeta(result, meta, [], [])
    quote_blocks = indicators.get("quote")
    if (
        not isinstance(quote_blocks, list)
        or len(quote_blocks) != 1
        or not isinstance(quote_blocks[0], dict)
    ):
        raise ForeignPriceError(
            "malformed_payload", "Yahoo chart must contain one quote block."
        )
    closes = quote_blocks[0].get("close")
    if not isinstance(closes, list) or len(closes) != len(timestamp_values):
        raise ForeignPriceError(
            "malformed_payload", "Yahoo close values must match timestamps."
        )
    return _ChartMeta(result, meta, timestamp_values, closes)


def _read_positive_price(value: object, symbol: str, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ForeignPriceError(
            "invalid_price", f"{symbol} {field} must be a finite positive number."
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ForeignPriceError(
            "invalid_price", f"{symbol} {field} must be a finite positive number."
        )
    return number


@cache
def _calendar(calendar_code: str) -> ExchangeCalendar:
    assert_calendar_pin()
    try:
        return get_calendar(calendar_code)
    except (KeyError, ValueError) as error:
        raise ForeignPriceError(
            "unknown_calendar", f"Unsupported exchange calendar {calendar_code!r}."
        ) from error


def _local_date(epoch: int, timezone: str, symbol: str) -> date:
    try:
        return datetime.fromtimestamp(epoch, UTC).astimezone(ZoneInfo(timezone)).date()
    except (OverflowError, OSError, ValueError, ZoneInfoNotFoundError) as error:
        raise ForeignPriceError(
            "malformed_timestamp", f"{symbol} has an unsupported timestamp."
        ) from error


def _timezone_matches_exchange(
    provider_timezone: object, exchange_timezone: str, timestamps: Sequence[int]
) -> bool:
    if provider_timezone == exchange_timezone:
        return True
    if not isinstance(provider_timezone, str):
        return False
    try:
        provider_zone = ZoneInfo(provider_timezone)
        exchange_zone = ZoneInfo(exchange_timezone)
        for epoch in timestamps:
            instant = datetime.fromtimestamp(epoch, UTC)
            provider_time = instant.astimezone(provider_zone)
            exchange_time = instant.astimezone(exchange_zone)
            if (
                provider_time.utcoffset() != exchange_time.utcoffset()
                or provider_time.date() != exchange_time.date()
            ):
                return False
    except (OverflowError, OSError, ValueError, ZoneInfoNotFoundError):
        return False
    return True


def _is_exchange_session(day: date, calendar_code: str) -> bool:
    try:
        return bool(_calendar(calendar_code).is_session(pd.Timestamp(day)))
    except (KeyError, ValueError) as error:
        raise ForeignPriceError(
            "calendar_error",
            f"Cannot resolve {day} on exchange calendar {calendar_code!r}.",
        ) from error


def _event_date(event: object, symbol: str, timezone: str, calendar_code: str) -> date:
    if not isinstance(event, dict):
        raise ForeignPriceError("malformed_event", f"{symbol} event must be an object.")
    epoch = event.get("date")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ForeignPriceError(
            "malformed_event", f"{symbol} event has no integer date."
        )
    session_date = _local_date(epoch, timezone, symbol)
    if not _is_exchange_session(session_date, calendar_code):
        raise ForeignPriceError(
            "non_session_event",
            f"{symbol} event is dated on non-session {session_date}.",
        )
    return session_date


def _positive_integer(value: object, symbol: str, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ForeignPriceError(
            "malformed_split", f"{symbol} split {label} must be a positive integer."
        )
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ForeignPriceError(
            "malformed_split", f"{symbol} split {label} must be a positive integer."
        ) from error
    if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
        raise ForeignPriceError(
            "malformed_split", f"{symbol} split {label} must be a positive integer."
        )
    return int(value)


def _parse_events(
    result: Mapping[str, object],
    symbol: str,
    timezone: str,
    calendar_code: str,
) -> tuple[tuple[ForeignSplitEvent, ...], tuple[ForeignDividendEvent, ...]]:
    events_value = result.get("events", {})
    if events_value is None:
        events_value = {}
    if not isinstance(events_value, dict):
        raise ForeignPriceError(
            "malformed_event", f"{symbol} events must be an object."
        )
    splits_value = events_value.get("splits", {})
    dividends_value = events_value.get("dividends", {})
    if splits_value is None:
        splits_value = {}
    if dividends_value is None:
        dividends_value = {}
    if not isinstance(splits_value, dict) or not isinstance(dividends_value, dict):
        raise ForeignPriceError(
            "malformed_event", f"{symbol} event maps are malformed."
        )
    splits_by_date: dict[date, ForeignSplitEvent] = {}
    for event_value in splits_value.values():
        event_date = _event_date(event_value, symbol, timezone, calendar_code)
        event = cast(dict[str, object], event_value)
        if event_date in splits_by_date:
            raise ForeignPriceError(
                "duplicate_split", f"{symbol} has duplicate splits on {event_date}."
            )
        splits_by_date[event_date] = ForeignSplitEvent(
            symbol,
            event_date,
            _positive_integer(event.get("numerator"), symbol, "numerator"),
            _positive_integer(event.get("denominator"), symbol, "denominator"),
        )
    dividends_by_date: dict[date, ForeignDividendEvent] = {}
    for event_value in dividends_value.values():
        event_date = _event_date(event_value, symbol, timezone, calendar_code)
        event = cast(dict[str, object], event_value)
        amount = _read_positive_price(event.get("amount"), symbol, "dividend amount")
        if amount is None:
            raise ForeignPriceError(
                "malformed_dividend", f"{symbol} dividend amount is missing."
            )
        previous = dividends_by_date.get(event_date)
        if previous is not None and previous.amount != amount:
            raise ForeignPriceError(
                "conflicting_dividend", f"{symbol} has conflicting dividends."
            )
        dividends_by_date[event_date] = ForeignDividendEvent(symbol, event_date, amount)
    return (
        tuple(splits_by_date[day] for day in sorted(splits_by_date)),
        tuple(dividends_by_date[day] for day in sorted(dividends_by_date)),
    )


def parse_foreign_component_payload(
    raw: bytes,
    symbol: str,
    local_currency: str,
    start: date,
    end_exclusive: date,
    exchange_timezone: str,
    calendar_code: str,
) -> _ParsedChart:
    """Validate a Yahoo daily chart and retain close, currency, and local session.

    Yahoo's ``close`` field is used instead of ``adjclose``. Split events are
    retained so basket calculations can restore the relevant as-traded basis.

    Raises:
        ForeignPriceError: If provider identity, currency, timezone, calendar,
            prices, or events violate the requested contract.
    """
    if start >= end_exclusive:
        raise ValueError("start must be earlier than end_exclusive.")
    chart = _chart_meta(raw, symbol)
    provider_timezone = chart.meta.get("exchangeTimezoneName")
    if not _timezone_matches_exchange(
        provider_timezone, exchange_timezone, chart.timestamps
    ):
        raise ForeignPriceError(
            "unexpected_timezone",
            f"Yahoo timezone {provider_timezone!r} is not equivalent to configured "
            f"{exchange_timezone!r} over the returned sessions.",
        )
    try:
        minor_unit_factor = validate_yahoo_quote_metadata(
            chart.meta, symbol, local_currency
        )
    except ForeignSymbolError as error:
        raise ForeignPriceError(error.reason_code, str(error)) from error
    rows: list[dict[str, object]] = []
    seen_dates: dict[date, float | None] = {}
    regular_market_time = chart.meta.get("regularMarketTime")
    if isinstance(regular_market_time, bool) or not isinstance(
        regular_market_time, int
    ):
        regular_market_time = None
    provider_currency = chart.meta["currency"]
    for epoch, raw_close in zip(chart.timestamps, chart.closes, strict=True):
        session_date = _local_date(epoch, exchange_timezone, symbol)
        if session_date < start or session_date >= end_exclusive:
            raise ForeignPriceError(
                "date_outside_request",
                f"Yahoo returned {session_date} outside [{start}, {end_exclusive}).",
            )
        close = _read_positive_price(raw_close, symbol, "close")
        if session_date in seen_dates:
            if epoch == regular_market_time and close == seen_dates[session_date]:
                continue
            raise ForeignPriceError(
                "duplicate_session", f"Yahoo returned {symbol} twice on {session_date}."
            )
        seen_dates[session_date] = close
        if not _is_exchange_session(session_date, calendar_code):
            raise ForeignPriceError(
                "non_session_date",
                f"Yahoo returned {symbol} on non-session {session_date}.",
            )
        if close is None:
            continue
        rows.append(
            {
                "symbol": symbol,
                "session_date": pd.Timestamp(session_date),
                "local_currency": local_currency,
                "provider_currency": provider_currency,
                "raw_close": close,
                "minor_unit_factor": minor_unit_factor,
                "exchange_timezone": exchange_timezone,
                "calendar": calendar_code,
            }
        )
    price_frame = _price_frame(rows)
    splits, dividends = _parse_events(
        chart.result, symbol, exchange_timezone, calendar_code
    )
    return _ParsedChart(price_frame, splits, dividends)


def _fx_frame(records: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(FOREIGN_FX_COLUMNS))
    for column in ("currency", "symbol", "financial_currency", "quote_currency"):
        frame[column] = frame[column].astype("string")
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    for column in ("raw_close", "usd_per_local"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    frame["inverted"] = frame["inverted"].astype("bool")
    return frame


def _price_frame(records: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=list(FOREIGN_PRICE_COLUMNS))
    for column in (
        "symbol",
        "local_currency",
        "provider_currency",
        "exchange_timezone",
        "calendar",
    ):
        frame[column] = frame[column].astype("string")
    frame["session_date"] = pd.to_datetime(frame["session_date"]).astype(
        "datetime64[ns]"
    )
    for column in ("raw_close", "minor_unit_factor"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    return frame


def empty_foreign_price_frame() -> pd.DataFrame:
    """Return an empty foreign component frame with canonical dtypes."""
    return _price_frame([])


def empty_foreign_fx_frame() -> pd.DataFrame:
    """Return an empty London-fix FX frame with canonical dtypes."""
    return _fx_frame([])


def parse_london_fix_payload(
    raw: bytes,
    symbol: str,
    local_currency: str,
    start: date,
    end_exclusive: date,
) -> pd.DataFrame:
    """Select each London 15:00 hourly bar and normalize to USD per local unit.

    The Yahoo ``financialCurrency`` and ``currency`` metadata establish quote
    direction. A local-per-USD quote is inverted; unknown direction is rejected.

    Raises:
        ForeignPriceError: If identity, quote direction, timestamps, or prices
            violate the FX contract.
    """
    if start >= end_exclusive:
        raise ValueError("start must be earlier than end_exclusive.")
    chart = _chart_meta(raw, symbol)
    financial_currency = chart.meta.get("financialCurrency")
    quote_currency = chart.meta.get("currency")
    if not isinstance(quote_currency, str) or (
        financial_currency is not None and not isinstance(financial_currency, str)
    ):
        raise ForeignPriceError(
            "fx_direction_unknown",
            f"Yahoo FX metadata for {symbol} lacks a valid quote currency.",
        )
    if financial_currency is None:
        if symbol == f"{local_currency}USD=X" and quote_currency == "USD":
            financial_currency = local_currency
            inverted = False
        elif symbol == f"USD{local_currency}=X" and quote_currency == local_currency:
            financial_currency = "USD"
            inverted = True
        else:
            raise ForeignPriceError(
                "fx_currency_mismatch",
                f"Yahoo symbol {symbol} and quote currency {quote_currency} do not "
                f"establish {local_currency} against USD.",
            )
    elif financial_currency == local_currency and quote_currency == "USD":
        inverted = False
    elif financial_currency == "USD" and quote_currency == local_currency:
        inverted = True
    else:
        raise ForeignPriceError(
            "fx_currency_mismatch",
            f"Yahoo metadata {financial_currency}/{quote_currency} does not quote "
            f"{local_currency} against USD.",
        )

    rows: list[dict[str, object]] = []
    seen_dates: set[date] = set()
    for epoch, raw_close in zip(chart.timestamps, chart.closes, strict=True):
        try:
            london_instant = datetime.fromtimestamp(epoch, UTC).astimezone(_LONDON)
        except (OverflowError, OSError, ValueError) as error:
            raise ForeignPriceError(
                "malformed_timestamp", f"{symbol} has an unsupported timestamp."
            ) from error
        session_date = london_instant.date()
        if session_date < start or session_date >= end_exclusive:
            raise ForeignPriceError(
                "date_outside_request",
                f"Yahoo returned {session_date} outside [{start}, {end_exclusive}).",
            )
        if london_instant.timetz().replace(tzinfo=None) != time(15, 0):
            continue
        if session_date in seen_dates:
            raise ForeignPriceError(
                "duplicate_fix_bar",
                f"Yahoo returned two London 15:00 bars for {session_date}.",
            )
        seen_dates.add(session_date)
        raw_rate = _read_positive_price(raw_close, symbol, "FX close")
        if raw_rate is None:
            continue
        usd_per_local = 1.0 / raw_rate if inverted else raw_rate
        if not math.isfinite(usd_per_local) or usd_per_local <= 0:
            raise ForeignPriceError(
                "invalid_fx_rate", f"Yahoo FX rate for {symbol} is invalid."
            )
        rows.append(
            {
                "currency": local_currency,
                "date": pd.Timestamp(session_date),
                "symbol": symbol,
                "raw_close": raw_rate,
                "financial_currency": financial_currency,
                "quote_currency": quote_currency,
                "usd_per_local": usd_per_local,
                "inverted": inverted,
            }
        )
    return _fx_frame(rows)


def _exchange_midnight(day: date, timezone: str) -> int:
    try:
        return int(datetime.combine(day, time(), tzinfo=ZoneInfo(timezone)).timestamp())
    except (OverflowError, OSError, ValueError, ZoneInfoNotFoundError) as error:
        raise ForeignPriceError(
            "invalid_request_window", f"Cannot resolve {day} in {timezone}."
        ) from error


def _usd_fx_frame(start: date, end_exclusive: date) -> pd.DataFrame:
    sessions = xnys_sessions(start, date.fromordinal(end_exclusive.toordinal() - 1))
    return _fx_frame(
        [
            {
                "currency": "USD",
                "date": day,
                "symbol": "USD",
                "raw_close": 1.0,
                "financial_currency": "USD",
                "quote_currency": "USD",
                "usd_per_local": 1.0,
                "inverted": False,
            }
            for day in sessions
        ]
    )


def _raw_path(kind: str, symbol: str) -> str:
    digest = hashlib.sha256(symbol.encode()).hexdigest()
    return f"raw/{kind}/{digest}.json"


def _validate_mapping_frame(
    frame: pd.DataFrame, exchanges: ForeignExchangeConfig
) -> None:
    required = {
        "sedol",
        "currency",
        "yahoo_symbol",
        "exch_code",
        "mapping_rule",
        "exchange_timezone",
        "calendar",
        "status",
        "reason",
    }
    if not required.issubset(frame.columns):
        raise ValueError("Symbol mapping frame is missing required columns.")
    seen_keys: set[tuple[str, str]] = set()
    for record in frame.to_dict(orient="records"):
        sedol = record.get("sedol")
        currency = record.get("currency")
        status = record.get("status")
        rule = record.get("mapping_rule")
        if not isinstance(sedol, str):
            raise ValueError("Symbol mapping SEDOL keys must be text.")
        try:
            sedol = normalize_sedol(sedol)
        except ForeignSymbolError as error:
            raise ValueError("Symbol mapping SEDOL key is invalid.") from error
        if (
            not isinstance(currency, str)
            or len(currency) != 3
            or not currency.isalpha()
            or currency != currency.upper()
        ):
            raise ValueError(
                "Symbol mapping currency keys must be uppercase ISO codes."
            )
        key = (sedol, currency)
        if key in seen_keys:
            raise ValueError("Symbol mapping frame has duplicate SEDOL/currency keys.")
        seen_keys.add(key)
        if currency not in exchanges.listings:
            raise ValueError("Symbol mapping currency is absent from exchange config.")
        if not isinstance(status, str) or not isinstance(rule, str):
            raise ValueError("Symbol mapping status and rule must be text.")
        if status == "unmapped":
            symbol_value = record.get("yahoo_symbol")
            missing_symbol = (
                symbol_value is None
                or symbol_value is pd.NA
                or (isinstance(symbol_value, float) and math.isnan(symbol_value))
            )
            if rule != "unmapped" or not missing_symbol:
                raise ValueError("Unmapped symbol rows must not have a Yahoo symbol.")
            continue
        if status != "mapped" or rule not in {
            "unique",
            "first_of_n",
            "override",
            "yahoo_search",
        }:
            raise ValueError("Symbol mapping status or selection rule is invalid.")
        symbol = record.get("yahoo_symbol")
        exchange_code = record.get("exch_code")
        timezone = record.get("exchange_timezone")
        calendar = record.get("calendar")
        if not all(
            isinstance(value, str) and value
            for value in (symbol, exchange_code, timezone, calendar)
        ):
            raise ValueError("Mapped symbol rows require symbol and exchange code.")
        listing = exchanges.listings.get(currency, {}).get(str(exchange_code))
        if (
            listing is None
            or timezone != listing.timezone
            or calendar != listing.calendar
        ):
            raise ValueError("Mapped symbol exchange metadata differs from config.")


def _combine_prices(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return empty_foreign_price_frame()
    records = cast(
        list[Mapping[str, object]],
        pd.concat(frames, ignore_index=True).to_dict(orient="records"),
    )
    return (
        _price_frame(records)
        .sort_values(["symbol", "local_currency", "session_date"], kind="mergesort")
        .reset_index(drop=True)
    )


def _combine_fx(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return empty_foreign_fx_frame()
    records = cast(
        list[Mapping[str, object]],
        pd.concat(frames, ignore_index=True).to_dict(orient="records"),
    )
    return (
        _fx_frame(records)
        .sort_values(["currency", "date"], kind="mergesort")
        .reset_index(drop=True)
    )


def _status_record(status: ForeignMarketStatus) -> dict[str, object]:
    return {
        "kind": status.kind,
        "symbol": status.symbol,
        "currency": status.currency,
        "status": status.status,
        "reason_code": status.reason_code,
        "detail": status.detail,
        "exchange_timezone": status.exchange_timezone,
        "calendar": status.calendar,
        "retrieved_at": status.retrieved_at.isoformat(),
        "raw_path": status.raw_path,
        "raw_sha256": status.raw_sha256,
        "row_count": status.row_count,
    }


def _validate_prices(frame: pd.DataFrame) -> None:
    if tuple(frame.columns) != FOREIGN_PRICE_COLUMNS:
        raise ForeignPriceError("invalid_schema", "Foreign price columns differ.")
    if frame.duplicated(["symbol", "local_currency", "session_date"]).any():
        raise ForeignPriceError(
            "duplicate_price", "Duplicate symbol/currency/date row."
        )
    if frame["session_date"].isna().any():
        raise ForeignPriceError("invalid_date", "Foreign session dates cannot be null.")
    for column in ("raw_close", "minor_unit_factor"):
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ForeignPriceError(
                "invalid_price", f"Foreign price column {column} must be positive."
            )
    if frame.empty:
        return
    if frame["local_currency"].isna().any() or frame["provider_currency"].isna().any():
        raise ForeignPriceError(
            "invalid_currency", "Foreign price currencies cannot be null."
        )
    for (symbol, timezone, calendar_code), rows in frame.groupby(
        ["symbol", "exchange_timezone", "calendar"], sort=True
    ):
        dates = pd.to_datetime(rows["session_date"]).dt.date
        if not all(_is_exchange_session(day, str(calendar_code)) for day in dates):
            raise ForeignPriceError(
                "non_session_date",
                f"Stored {symbol} price contains a non-session date for {timezone}.",
            )


def _validate_fx(frame: pd.DataFrame) -> None:
    if tuple(frame.columns) != FOREIGN_FX_COLUMNS:
        raise ForeignPriceError("invalid_schema", "Foreign FX columns differ.")
    if frame.duplicated(["currency", "date"]).any():
        raise ForeignPriceError("duplicate_fx", "Duplicate currency/date FX row.")
    if frame["date"].isna().any():
        raise ForeignPriceError("invalid_date", "FX dates cannot be null.")
    for column in ("raw_close", "usd_per_local"):
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ForeignPriceError(
                "invalid_fx_rate", f"FX column {column} must be positive."
            )


def fetch_foreign_market_data(
    mappings: pd.DataFrame,
    currencies: Collection[str],
    start: date,
    end_exclusive: date,
    transport: IntervalChartTransport,
    exchanges: ForeignExchangeConfig,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ForeignMarketBatch:
    """Fetch mapped foreign closes and London 16:00 proxy FX bars sequentially.

    Args:
        mappings: Canonical SEDOL/currency selections from a mapping vintage.
        currencies: Local currencies used by securities and cash lines.
        start: Inclusive local price/fix date.
        end_exclusive: Exclusive local price/fix date.
        transport: Yahoo adapter supporting daily and hourly intervals.
        exchanges: Exchange metadata used to validate local sessions.
        clock: UTC timestamp source resolved once for this request batch.

    Returns:
        Raw payloads, statuses, prices, FX, and captured corporate-action events.

    Raises:
        ValueError: If the interval, input schema, or batch timestamp is invalid.
    """
    if start >= end_exclusive:
        raise ValueError("start must be earlier than end_exclusive.")
    _validate_mapping_frame(mappings, exchanges)
    started_at = clock()
    if started_at.tzinfo is None or started_at.utcoffset() is None:
        raise ValueError("clock() must return a timezone-aware datetime.")
    started_at = started_at.astimezone(UTC)
    batch_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    retrieved_at = started_at
    statuses: list[ForeignMarketStatus] = []
    prices: list[pd.DataFrame] = []
    fx_frames: list[pd.DataFrame] = []
    splits: list[ForeignSplitEvent] = []
    dividends: list[ForeignDividendEvent] = []
    raw_payloads: dict[str, bytes] = {}

    mapped = mappings.loc[
        mappings["status"].eq("mapped").fillna(False) & mappings["yahoo_symbol"].notna()
    ]
    metadata_by_symbol: dict[str, set[tuple[str, str]]] = {}
    currencies_by_symbol: dict[str, set[str]] = {}
    for row in mapped.itertuples(index=False):
        symbol = str(row.yahoo_symbol)
        currency = str(row.currency)
        timezone = str(row.exchange_timezone)
        calendar_code = str(row.calendar)
        metadata_by_symbol.setdefault(symbol, set()).add((timezone, calendar_code))
        currencies_by_symbol.setdefault(symbol, set()).add(currency)
    for symbol in sorted(currencies_by_symbol):
        metadata = metadata_by_symbol[symbol]
        local_currencies = sorted(currencies_by_symbol[symbol])
        if len(metadata) != 1:
            for currency in local_currencies:
                statuses.append(
                    ForeignMarketStatus(
                        "component",
                        symbol,
                        currency,
                        "failed",
                        "mapping_metadata_conflict",
                        "One Yahoo symbol maps to multiple exchange calendars.",
                        None,
                        None,
                        retrieved_at,
                        None,
                        None,
                        0,
                    )
                )
            continue
        timezone, calendar_code = next(iter(metadata))
        raw_path = _raw_path("components", symbol)
        try:
            raw = transport.fetch_interval(
                symbol,
                _exchange_midnight(start, timezone),
                _exchange_midnight(end_exclusive, timezone),
                "1d",
            )
        except ProviderTransportError as error:
            for currency in local_currencies:
                statuses.append(
                    ForeignMarketStatus(
                        "component",
                        symbol,
                        currency,
                        "failed",
                        "transport",
                        str(error),
                        timezone,
                        calendar_code,
                        retrieved_at,
                        None,
                        None,
                        0,
                    )
                )
            continue
        raw_payloads[raw_path] = raw
        digest = sha256_hex(raw)
        events_added = False
        for currency in local_currencies:
            try:
                parsed = parse_foreign_component_payload(
                    raw,
                    symbol,
                    currency,
                    start,
                    end_exclusive,
                    timezone,
                    calendar_code,
                )
            except ForeignPriceError as error:
                statuses.append(
                    ForeignMarketStatus(
                        "component",
                        symbol,
                        currency,
                        "failed",
                        error.reason_code,
                        str(error),
                        timezone,
                        calendar_code,
                        retrieved_at,
                        raw_path,
                        digest,
                        0,
                    )
                )
                continue
            if parsed.frame.empty:
                statuses.append(
                    ForeignMarketStatus(
                        "component",
                        symbol,
                        currency,
                        "failed",
                        "empty_component_prices",
                        "Yahoo returned no non-null close observations.",
                        timezone,
                        calendar_code,
                        retrieved_at,
                        raw_path,
                        digest,
                        0,
                    )
                )
                continue
            _validate_prices(parsed.frame)
            prices.append(parsed.frame)
            if not events_added:
                splits.extend(parsed.splits)
                dividends.extend(parsed.dividends)
                events_added = True
            statuses.append(
                ForeignMarketStatus(
                    "component",
                    symbol,
                    currency,
                    "success",
                    None,
                    None,
                    timezone,
                    calendar_code,
                    retrieved_at,
                    raw_path,
                    digest,
                    len(parsed.frame),
                )
            )

    requested_currencies = sorted(
        {
            str(currency)
            for currency in currencies
            if isinstance(currency, str) and len(currency) == 3 and currency.isalpha()
        }
    )
    for currency in requested_currencies:
        if currency == "USD":
            fx_frames.append(_usd_fx_frame(start, end_exclusive))
            statuses.append(
                ForeignMarketStatus(
                    "fx",
                    "USD",
                    "USD",
                    "success",
                    "usd_identity_rate",
                    None,
                    "Europe/London",
                    None,
                    retrieved_at,
                    None,
                    None,
                    len(fx_frames[-1]),
                )
            )
            continue
        symbol = f"{currency}USD=X"
        raw_path = _raw_path("fx", symbol)
        try:
            raw = transport.fetch_interval(
                symbol,
                _exchange_midnight(start, "Europe/London"),
                _exchange_midnight(end_exclusive, "Europe/London"),
                "1h",
            )
        except ProviderTransportError as error:
            statuses.append(
                ForeignMarketStatus(
                    "fx",
                    symbol,
                    currency,
                    "failed",
                    "transport",
                    str(error),
                    "Europe/London",
                    None,
                    retrieved_at,
                    None,
                    None,
                    0,
                )
            )
            continue
        raw_payloads[raw_path] = raw
        digest = sha256_hex(raw)
        try:
            frame = parse_london_fix_payload(
                raw, symbol, currency, start, end_exclusive
            )
        except ForeignPriceError as error:
            statuses.append(
                ForeignMarketStatus(
                    "fx",
                    symbol,
                    currency,
                    "failed",
                    error.reason_code,
                    str(error),
                    "Europe/London",
                    None,
                    retrieved_at,
                    raw_path,
                    digest,
                    0,
                )
            )
            continue
        if frame.empty:
            statuses.append(
                ForeignMarketStatus(
                    "fx",
                    symbol,
                    currency,
                    "failed",
                    "missing_fix_bar",
                    "Yahoo returned no London 15:00 hourly bars.",
                    "Europe/London",
                    None,
                    retrieved_at,
                    raw_path,
                    digest,
                    0,
                )
            )
            continue
        _validate_fx(frame)
        fx_frames.append(frame)
        statuses.append(
            ForeignMarketStatus(
                "fx",
                symbol,
                currency,
                "success",
                None,
                None,
                "Europe/London",
                None,
                retrieved_at,
                raw_path,
                digest,
                len(frame),
            )
        )
    price_frame, fx_frame = _combine_prices(prices), _combine_fx(fx_frames)
    _validate_prices(price_frame)
    _validate_fx(fx_frame)
    return ForeignMarketBatch(
        batch_id,
        started_at,
        start,
        end_exclusive,
        exchanges.sha256,
        tuple(statuses),
        price_frame,
        fx_frame,
        tuple(
            sorted(set(splits), key=lambda event: (event.symbol, event.session_date))
        ),
        tuple(
            sorted(
                set(dividends),
                key=lambda event: (event.symbol, event.ex_date, event.amount),
            )
        ),
        raw_payloads,
        started_at.isoformat(),
    )


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    stream = BytesIO()
    frame.to_parquet(stream, index=False)
    return stream.getvalue()


def _normalize_loaded_price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    records = cast(list[Mapping[str, object]], frame.to_dict(orient="records"))
    return _price_frame(records)


def _normalize_loaded_fx_frame(frame: pd.DataFrame) -> pd.DataFrame:
    records = cast(list[Mapping[str, object]], frame.to_dict(orient="records"))
    return _fx_frame(records)


def write_foreign_market_vintage(
    batch: ForeignMarketBatch, root: Path, exchanges: ForeignExchangeConfig
) -> Path:
    """Persist raw Yahoo payloads and re-derived price/FX rows as a new vintage."""
    if batch.exchange_config_sha256 != exchanges.sha256:
        raise VintageError("Foreign-market batch uses a different exchange config.")
    files = dict(batch.raw_payloads)
    files["derived/components.parquet"] = _parquet_bytes(batch.prices)
    files["derived/fx.parquet"] = _parquet_bytes(batch.fx)
    final = write_vintage_dir(
        root / f"foreign-market-{batch.batch_id}",
        files,
        {
            "format_version": FOREIGN_MARKET_VINTAGE_FORMAT_VERSION,
            "batch_id": batch.batch_id,
            "started_at": batch.started_at.isoformat(),
            "source_started_at": batch.source_started_at,
            "start": batch.start.isoformat(),
            "end_exclusive": batch.end_exclusive.isoformat(),
            "exchange_config_sha256": batch.exchange_config_sha256,
            "statuses": [_status_record(status) for status in batch.statuses],
            "price_row_count": len(batch.prices),
            "fx_row_count": len(batch.fx),
        },
    )
    load_foreign_market_vintage(final, exchanges)
    return final


def _status_from_record(record: Mapping[str, object]) -> ForeignMarketStatus:
    try:
        retrieved_at = datetime.fromisoformat(str(record["retrieved_at"]))
        row_value = record["row_count"]
        if isinstance(row_value, bool) or not isinstance(row_value, int):
            raise TypeError
        row_count = row_value
    except (KeyError, TypeError, ValueError) as error:
        raise VintageError("Foreign-market status record is malformed.") from error
    if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None or row_count < 0:
        raise VintageError("Foreign-market status timestamp or count is invalid.")
    for field in ("kind", "symbol", "currency", "status"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise VintageError(f"Foreign-market status field {field!r} is invalid.")
    return ForeignMarketStatus(
        kind=str(record["kind"]),
        symbol=str(record["symbol"]),
        currency=str(record["currency"]),
        status=str(record["status"]),
        reason_code=None
        if record.get("reason_code") is None
        else str(record["reason_code"]),
        detail=None if record.get("detail") is None else str(record["detail"]),
        exchange_timezone=None
        if record.get("exchange_timezone") is None
        else str(record["exchange_timezone"]),
        calendar=None if record.get("calendar") is None else str(record["calendar"]),
        retrieved_at=retrieved_at.astimezone(UTC),
        raw_path=None if record.get("raw_path") is None else str(record["raw_path"]),
        raw_sha256=None
        if record.get("raw_sha256") is None
        else str(record["raw_sha256"]),
        row_count=row_count,
    )


def load_foreign_market_vintage(
    path: Path, exchanges: ForeignExchangeConfig
) -> ForeignMarketVintage:
    """Verify hashes, re-parse successful Yahoo payloads, and compare Parquet rows.

    Raises:
        VintageError: If raw files, statuses, configuration, or serialized
            canonical rows fail their immutable-vintage contract.
    """
    manifest, payloads = read_vintage_dir(path, FOREIGN_MARKET_VINTAGE_FORMAT_VERSION)
    if manifest.get("exchange_config_sha256") != exchanges.sha256:
        raise VintageError("Foreign-market vintage uses a different exchange config.")
    try:
        start = date.fromisoformat(str(manifest["start"]))
        end_exclusive = date.fromisoformat(str(manifest["end_exclusive"]))
    except (KeyError, ValueError) as error:
        raise VintageError("Foreign-market date range is malformed.") from error
    status_values = manifest.get("statuses")
    if not isinstance(status_values, list) or start >= end_exclusive:
        raise VintageError("Foreign-market statuses or date range are malformed.")
    statuses: list[ForeignMarketStatus] = []
    price_frames: list[pd.DataFrame] = []
    fx_frames: list[pd.DataFrame] = []
    splits: list[ForeignSplitEvent] = []
    dividends: list[ForeignDividendEvent] = []
    seen_requests: set[tuple[str, str, str]] = set()
    consumed_raw_paths: set[str] = set()
    for value in status_values:
        if not isinstance(value, dict):
            raise VintageError("Foreign-market status is not a mapping.")
        status = _status_from_record(value)
        key = (status.kind, status.symbol, status.currency)
        if key in seen_requests:
            raise VintageError("Foreign-market manifest repeats a request status.")
        seen_requests.add(key)
        if status.status not in {"success", "failed"}:
            raise VintageError("Foreign-market status must be success or failed.")
        if status.kind not in {"component", "fx"}:
            raise VintageError(f"Unknown foreign-market status kind {status.kind!r}.")
        if status.raw_path is not None:
            expected_prefix = (
                "raw/components/" if status.kind == "component" else "raw/fx/"
            )
            if (
                not status.raw_path.startswith(expected_prefix)
                or status.raw_path not in payloads
                or status.raw_sha256 is None
                or sha256_hex(payloads[status.raw_path]) != status.raw_sha256
            ):
                raise VintageError(f"Raw digest/path mismatch for {status.symbol}.")
            consumed_raw_paths.add(status.raw_path)
        elif status.raw_sha256 is not None:
            raise VintageError("Foreign-market raw digest has no payload path.")
        statuses.append(status)
        if status.status != "success":
            continue
        if status.kind == "fx" and status.currency == "USD":
            if status.symbol != "USD" or status.raw_path is not None:
                raise VintageError("USD identity FX status is malformed.")
            frame = _usd_fx_frame(start, end_exclusive)
            fx_frames.append(frame)
            if len(frame) != status.row_count:
                raise VintageError("USD identity FX rows differ from the manifest.")
            continue
        if status.raw_path is None or status.raw_path not in payloads:
            raise VintageError(
                "Successful foreign-market status lacks its raw payload."
            )
        raw = payloads[status.raw_path]
        if status.kind == "component":
            if status.exchange_timezone is None or status.calendar is None:
                raise VintageError("Foreign component status lacks exchange metadata.")
            parsed = parse_foreign_component_payload(
                raw,
                status.symbol,
                status.currency,
                start,
                end_exclusive,
                status.exchange_timezone,
                status.calendar,
            )
            if len(parsed.frame) != status.row_count:
                raise VintageError(f"{status.symbol} rows differ from the manifest.")
            price_frames.append(parsed.frame)
            splits.extend(parsed.splits)
            dividends.extend(parsed.dividends)
        elif status.kind == "fx":
            frame = parse_london_fix_payload(
                raw, status.symbol, status.currency, start, end_exclusive
            )
            if len(frame) != status.row_count:
                raise VintageError(f"{status.symbol} FX rows differ from the manifest.")
            fx_frames.append(frame)
        else:
            raise VintageError(f"Unknown foreign-market data kind {status.kind!r}.")
    expected_files = consumed_raw_paths | {
        "derived/components.parquet",
        "derived/fx.parquet",
    }
    if set(payloads) != expected_files:
        raise VintageError(
            "Foreign-market vintage contains unreferenced payload files."
        )
    prices = _combine_prices(price_frames)
    fx = _combine_fx(fx_frames)
    try:
        _validate_prices(prices)
        _validate_fx(fx)
        stored_prices = _normalize_loaded_price_frame(
            pd.read_parquet(BytesIO(payloads["derived/components.parquet"]))
        )
        stored_fx = _normalize_loaded_fx_frame(
            pd.read_parquet(BytesIO(payloads["derived/fx.parquet"]))
        )
    except (KeyError, OSError, ValueError, TypeError) as error:
        raise VintageError(
            f"Cannot reload foreign-market derived rows: {error}"
        ) from error
    if not prices.equals(stored_prices) or not fx.equals(stored_fx):
        raise VintageError("Re-derived foreign-market rows differ from Parquet files.")
    if len(prices) != manifest.get("price_row_count") or len(fx) != manifest.get(
        "fx_row_count"
    ):
        raise VintageError("Foreign-market row counts differ from the manifest.")
    return ForeignMarketVintage(
        path,
        manifest,
        prices,
        fx,
        tuple(
            sorted(set(splits), key=lambda event: (event.symbol, event.session_date))
        ),
        tuple(
            sorted(
                set(dividends),
                key=lambda event: (event.symbol, event.ex_date, event.amount),
            )
        ),
        tuple(statuses),
    )
