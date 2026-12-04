"""International holdings-basket fair value using local closes and London-fix FX."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from functools import cache
from numbers import Integral, Real
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from exchange_calendars import ExchangeCalendar, get_calendar

from etf_monitor.arbitrage.holdings_deduplication import (
    deduplicate_identical_as_of_frames,
)
from etf_monitor.holdings.foreign_prices import (
    ForeignMarketStatus,
    ForeignSplitEvent,
)
from etf_monitor.holdings.foreign_symbols import (
    ForeignExchangeConfig,
    ForeignSymbolError,
    normalize_sedol,
    validate_yahoo_quote_metadata,
)
from etf_monitor.xnys import (
    assert_calendar_pin,
    is_session,
    next_session,
    session_offset,
)

FOREIGN_BASKET_COLUMNS = (
    "ticker",
    "holdings_as_of",
    "valuation_date",
    "alignment",
    "basket_value_usd",
    "nav_x_so_usd",
    "tna_usd",
    "gap_bps",
    "gap_vs_tna_bps",
    "priced_vs_file_weight_bps",
    "file_weight_sum_pct",
    "priced_weight_pct",
    "unpriced_weight_pct",
    "carried_weight_pct",
    "unmapped_lines",
    "so_change_vs_prior",
    "status",
)
_ALIGNMENTS = ("same_session", "next_session")
_FUTURES_NAME = re.compile(r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2}$")
_CURRENCY_NAME_TOKENS: Mapping[str, tuple[str, ...]] = {
    "AUD": ("AUSTRALIAN DOLLAR",),
    "CAD": ("CANADIAN DOLLAR",),
    "CHF": ("SWISS FRANC",),
    "CNH": ("YUAN", "RENMINBI"),
    "CZK": ("CZECH KORUNA",),
    "DKK": ("DANISH KRONE",),
    "EUR": ("EURO",),
    "GBP": ("POUND", "STERLING"),
    "HKD": ("HONG KONG DOLLAR",),
    "ILS": ("ISRAELI SHEQEL", "ISRAELI SHEKEL"),
    "JPY": ("YEN",),
    "KRW": ("KOREAN WON", "SOUTH KOREAN WON"),
    "NOK": ("NORWEGIAN KRONE",),
    "NZD": ("NEW ZEALAND DOLLAR",),
    "RUB": ("RUSSIAN RUBLE", "RUSSIAN ROUBLE"),
    "SEK": ("SWEDISH KRONA",),
    "SGD": ("SINGAPORE DOLLAR",),
    "USD": ("DOLLAR",),
    "ZAR": ("SOUTH AFRICAN RAND",),
}


class ForeignBasketError(ValueError):
    """Indicate malformed international holdings, prices, FX, or NAV inputs."""


@dataclass(frozen=True, slots=True)
class ForeignIdentityCheck:
    """Summary of the same-session candidate identity gate."""

    accepted: bool
    identity_unchecked: bool
    ratio: Decimal | None
    reason: str | None
    observations: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class _IdentityLine:
    ticker: str
    as_of: date
    name: str
    file_weight: Decimal
    quantity: Decimal | None


@dataclass(frozen=True, slots=True)
class _ForeignIdentityContext:
    """Prevalidated holdings, NAV, and FX indexes reused across candidates."""

    holdings: Mapping[tuple[str, str], tuple[_IdentityLine, ...]]
    nav_rows: Mapping[
        tuple[str, date], tuple[Decimal | None, int | None, Decimal | None]
    ]
    fx_rows: Mapping[tuple[str, date], Decimal]


def _missing(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, Real):
        try:
            return math.isnan(float(value))
        except OverflowError:
            return False
    if isinstance(value, (str, bytes, date, Decimal, pd.Timestamp, np.datetime64)):
        return False
    raise ForeignBasketError("Financial inputs must be scalar values.")


def _decimal(value: object, label: str) -> Decimal | None:
    if _missing(value):
        return None
    if isinstance(value, bool):
        raise ForeignBasketError(f"{label} cannot be boolean.")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, Integral):
        number = Decimal(int(value))
    elif isinstance(value, Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ForeignBasketError(f"{label} must be finite.")
        number = Decimal(str(numeric))
    elif isinstance(value, str):
        try:
            number = Decimal(value)
        except InvalidOperation as error:
            raise ForeignBasketError(f"{label} must be decimal text.") from error
    else:
        raise ForeignBasketError(f"{label} has an unsupported numeric type.")
    if not number.is_finite():
        raise ForeignBasketError(f"{label} must be finite.")
    return number


def _exact_integer(value: object, label: str) -> int | None:
    if _missing(value):
        return None
    if isinstance(value, bool):
        raise ForeignBasketError(f"{label} cannot be boolean.")
    if isinstance(value, Integral):
        integer = int(value)
    elif isinstance(value, Real):
        numeric = float(value)
        if (
            not math.isfinite(numeric)
            or abs(numeric) > 2**53
            or not numeric.is_integer()
        ):
            raise ForeignBasketError(f"{label} is not exactly represented.")
        integer = int(numeric)
    else:
        raise ForeignBasketError(f"{label} must be an integer scalar.")
    if integer < 0 or integer > 2**63 - 1:
        raise ForeignBasketError(f"{label} is outside the signed 64-bit range.")
    return integer


def _session_date(value: object, label: str) -> date:
    if _missing(value):
        raise ForeignBasketError(f"{label} cannot be missing.")
    if not isinstance(value, (str, date, pd.Timestamp, np.datetime64)):
        raise ForeignBasketError(f"{label} is not a valid date.")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ForeignBasketError(f"{label} is not a valid date.") from error
    if pd.isna(stamp):
        raise ForeignBasketError(f"{label} cannot be missing.")
    return stamp.date()


@cache
def _exchange_calendar(code: str) -> ExchangeCalendar:
    assert_calendar_pin()
    try:
        return get_calendar(code)
    except (KeyError, ValueError) as error:
        raise ForeignBasketError(f"Unsupported exchange calendar {code!r}.") from error


def _capture_at_or_after_exchange_close(
    captured_at: object | None, session: date, calendar_code: str
) -> bool:
    if not isinstance(captured_at, (str, datetime)):
        return False
    try:
        captured = pd.Timestamp(captured_at)
    except (TypeError, ValueError):
        return False
    if pd.isna(captured) or captured.tzinfo is None:
        return False
    calendar = _exchange_calendar(calendar_code)
    label = pd.Timestamp(session).normalize()
    if not calendar.is_session(label):
        previous_sessions = calendar.sessions_in_range(
            label - pd.Timedelta(days=20),
            label - pd.Timedelta(days=1),
        )
        if previous_sessions.empty:
            return False
        label = pd.Timestamp(previous_sessions[-1])
    close = pd.Timestamp(calendar.session_close(label)).tz_convert("UTC")
    return captured.tz_convert("UTC") >= close + pd.Timedelta(minutes=30)


def _capture_at_or_after_london_fx_bar_end(
    captured_at: object | None, session: date
) -> bool:
    if not isinstance(captured_at, (str, datetime)):
        return False
    try:
        captured = pd.Timestamp(captured_at)
    except (TypeError, ValueError):
        return False
    if pd.isna(captured) or captured.tzinfo is None:
        return False
    bar_end = pd.Timestamp(
        datetime.combine(
            session, time(16, 0), tzinfo=ZoneInfo("Europe/London")
        )
    ).tz_convert("UTC")
    return captured.tz_convert("UTC") >= bar_end + pd.Timedelta(minutes=30)


def _is_currency_line(name: str, currency: str) -> bool:
    text = name.upper()
    if "CURRENCY" in text or "CASH" in text:
        return True
    return any(token in text for token in _CURRENCY_NAME_TOKENS.get(currency, ()))


def _line_kind(row: Mapping[str, object]) -> str:
    name = str(row["name"]).strip().upper()
    sedol = row.get("sedol")
    ticker = row.get("security_ticker")
    currency = row.get("local_currency")
    if sedol is not None and not _missing(sedol):
        return "security"
    if _FUTURES_NAME.search(name) or "FUTURE" in name:
        return "future"
    if "MONEY MARKET" in name and currency == "USD":
        return "usd_money_market"
    if isinstance(currency, str) and _is_currency_line(name, currency):
        return "cash"
    if ticker is not None and not _missing(ticker):
        return "unpriced"
    return "unpriced"


def _mapping_index(
    mappings: pd.DataFrame, exchanges: ForeignExchangeConfig
) -> dict[tuple[str, str], dict[str, object]]:
    required = {
        "sedol",
        "currency",
        "yahoo_symbol",
        "exch_code",
        "mapping_rule",
        "status",
        "reason",
        "exchange_timezone",
        "calendar",
    }
    if not required.issubset(mappings.columns):
        raise ForeignBasketError("Foreign-symbol mapping schema is incomplete.")
    result: dict[tuple[str, str], dict[str, object]] = {}
    mapping_records = cast(list[dict[str, object]], mappings.to_dict(orient="records"))
    for record in mapping_records:
        sedol, currency = record.get("sedol"), record.get("currency")
        if not isinstance(sedol, str) or not isinstance(currency, str):
            raise ForeignBasketError("Mapping keys must be non-null text.")
        try:
            normalized_sedol = normalize_sedol(sedol)
        except ForeignSymbolError as error:
            raise ForeignBasketError("Mapping contains an invalid SEDOL.") from error
        key = (normalized_sedol, currency)
        if key in result:
            raise ForeignBasketError(f"Duplicate foreign-symbol mapping key {key}.")
        status, rule = record.get("status"), record.get("mapping_rule")
        if not isinstance(status, str) or status not in {"mapped", "unmapped"}:
            raise ForeignBasketError("Mapping status must be mapped or unmapped.")
        if status == "unmapped":
            if rule != "unmapped" or not _missing(record.get("yahoo_symbol")):
                raise ForeignBasketError("Unmapped lines cannot have a Yahoo symbol.")
            reason = record.get("reason")
            if not isinstance(reason, str) or not reason:
                raise ForeignBasketError("Unmapped lines require a reason.")
        else:
            if rule not in {"unique", "first_of_n", "override", "yahoo_search"}:
                raise ForeignBasketError("Mapped lines have an invalid mapping rule.")
            if currency not in exchanges.listings:
                raise ForeignBasketError(
                    f"Mapping contains unconfigured currency {currency}."
                )
            symbol = record.get("yahoo_symbol")
            exchange_code = record.get("exch_code")
            if not isinstance(symbol, str) or not symbol:
                raise ForeignBasketError("Mapped lines require a Yahoo symbol.")
            if not isinstance(exchange_code, str):
                raise ForeignBasketError("Mapped lines require an exchange code.")
            listing = exchanges.listings.get(currency, {}).get(exchange_code)
            if (
                listing is None
                or record.get("exchange_timezone") != listing.timezone
                or record.get("calendar") != listing.calendar
            ):
                raise ForeignBasketError(
                    "Mapped exchange metadata differs from the packaged config."
                )
        result[key] = record
    return result


def _component_index(
    prices: pd.DataFrame,
    mapping_rows: Mapping[tuple[str, str], Mapping[str, object]],
) -> dict[str, dict[date, Mapping[str, object]]]:
    required = {
        "symbol",
        "session_date",
        "local_currency",
        "raw_close",
        "minor_unit_factor",
        "exchange_timezone",
        "calendar",
    }
    expected_columns = (
        "symbol",
        "session_date",
        "local_currency",
        "provider_currency",
        "raw_close",
        "minor_unit_factor",
        "exchange_timezone",
        "calendar",
    )
    if tuple(prices.columns) != expected_columns or not required.issubset(
        prices.columns
    ):
        raise ForeignBasketError("Foreign component-price schema is incomplete.")
    expected_metadata: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for record in mapping_rows.values():
        if record.get("status") != "mapped":
            continue
        symbol, currency = record.get("yahoo_symbol"), record.get("currency")
        timezone, calendar_code = (
            record.get("exchange_timezone"),
            record.get("calendar"),
        )
        if (
            isinstance(symbol, str)
            and isinstance(currency, str)
            and isinstance(timezone, str)
            and isinstance(calendar_code, str)
        ):
            expected_metadata.setdefault((symbol, currency), set()).add(
                (timezone, calendar_code)
            )
    result: dict[str, dict[date, Mapping[str, object]]] = {}
    seen: set[tuple[str, str, date]] = set()
    price_records = cast(list[dict[str, object]], prices.to_dict(orient="records"))
    for record in price_records:
        symbol, currency = record.get("symbol"), record.get("local_currency")
        if not isinstance(symbol, str) or not isinstance(currency, str):
            raise ForeignBasketError("Component-price keys must be non-null text.")
        day = _session_date(record.get("session_date"), "component session date")
        key = (symbol, currency, day)
        if key in seen:
            raise ForeignBasketError(f"Duplicate component-price key {key}.")
        seen.add(key)
        close = _decimal(record.get("raw_close"), f"{symbol} raw close")
        factor = _decimal(
            record.get("minor_unit_factor"), f"{symbol} minor-unit factor"
        )
        if close is None or close <= 0 or factor is None or factor <= 0:
            raise ForeignBasketError(f"{symbol} price or factor must be positive.")
        provider_currency = record.get("provider_currency")
        if not isinstance(provider_currency, str):
            raise ForeignBasketError(f"{symbol} provider currency is missing.")
        try:
            expected_factor = validate_yahoo_quote_metadata(
                {"symbol": symbol, "currency": provider_currency}, symbol, currency
            )
        except ForeignSymbolError as error:
            raise ForeignBasketError(
                f"{symbol} provider currency does not match its mapping."
            ) from error
        if factor != Decimal(str(expected_factor)):
            raise ForeignBasketError(f"{symbol} minor-unit factor is inconsistent.")
        metadata = expected_metadata.get((symbol, currency), set())
        timezone, calendar_code = (
            record.get("exchange_timezone"),
            record.get("calendar"),
        )
        if len(metadata) != 1 or (timezone, calendar_code) not in metadata:
            raise ForeignBasketError(
                f"{symbol} exchange metadata differs from its mapping."
            )
        if not _exchange_calendar(str(calendar_code)).is_session(pd.Timestamp(day)):
            raise ForeignBasketError(
                f"{symbol} price date {day} is not an exchange session."
            )
        result.setdefault(symbol, {})[day] = record
    return result


def _fx_index(fx: pd.DataFrame) -> dict[tuple[str, date], Decimal]:
    required = {
        "currency",
        "date",
        "raw_close",
        "financial_currency",
        "quote_currency",
        "usd_per_local",
        "inverted",
    }
    expected_columns = (
        "currency",
        "date",
        "symbol",
        "raw_close",
        "financial_currency",
        "quote_currency",
        "usd_per_local",
        "inverted",
    )
    if tuple(fx.columns) != expected_columns or not required.issubset(fx.columns):
        raise ForeignBasketError("Foreign FX schema is incomplete.")
    result: dict[tuple[str, date], Decimal] = {}
    fx_records = cast(list[dict[str, object]], fx.to_dict(orient="records"))
    for record in fx_records:
        currency = record.get("currency")
        if not isinstance(currency, str):
            raise ForeignBasketError("FX currency keys must be text.")
        if len(currency) != 3 or not currency.isalpha() or currency != currency.upper():
            raise ForeignBasketError("FX currency keys must be uppercase ISO codes.")
        day = _session_date(record.get("date"), "FX date")
        key = (currency, day)
        if key in result:
            raise ForeignBasketError(f"Duplicate FX key {key}.")
        rate = _decimal(record.get("usd_per_local"), f"{currency} FX rate")
        if rate is None or rate <= 0:
            raise ForeignBasketError(f"{currency} FX rate must be positive.")
        raw_close = _decimal(record.get("raw_close"), f"{currency} raw FX close")
        if raw_close is None or raw_close <= 0:
            raise ForeignBasketError(f"{currency} raw FX close must be positive.")
        inverted = record.get("inverted")
        base = record.get("financial_currency")
        quote = record.get("quote_currency")
        symbol = record.get("symbol")
        if symbol != ("USD" if currency == "USD" else f"{currency}USD=X"):
            raise ForeignBasketError(f"{currency} FX symbol identity is invalid.")
        if not isinstance(inverted, (bool, np.bool_)):
            raise ForeignBasketError(f"{currency} FX inversion flag is invalid.")
        inverted = bool(inverted)
        if currency == "USD":
            if (
                base != "USD"
                or quote != "USD"
                or inverted is not False
                or rate != Decimal(1)
            ):
                raise ForeignBasketError("USD FX identity row is malformed.")
        elif base == currency and quote == "USD" and inverted is False:
            if rate != raw_close:
                raise ForeignBasketError(
                    f"{currency} FX rate direction is inconsistent."
                )
        elif base == "USD" and quote == currency and inverted is True:
            expected_inverse = Decimal(str(1.0 / float(raw_close)))
            if rate != expected_inverse:
                raise ForeignBasketError(f"{currency} inverse FX rate is inconsistent.")
        else:
            raise ForeignBasketError(f"{currency} FX quote direction is invalid.")
        result[key] = rate
    return result


def _nav_index(
    nav: pd.DataFrame,
) -> dict[tuple[str, date], tuple[Decimal | None, int | None, Decimal | None]]:
    required = {"ticker", "date", "nav", "shares_outstanding", "total_net_assets"}
    if not required.issubset(nav.columns):
        raise ForeignBasketError("Issuer NAV schema is incomplete.")
    result: dict[
        tuple[str, date], tuple[Decimal | None, int | None, Decimal | None]
    ] = {}
    nav_records = cast(list[dict[str, object]], nav.to_dict(orient="records"))
    for record in nav_records:
        ticker = record.get("ticker")
        if not isinstance(ticker, str):
            raise ForeignBasketError("NAV ticker keys must be text.")
        day = _session_date(record.get("date"), "NAV date")
        key = (ticker, day)
        if key in result:
            raise ForeignBasketError(f"Duplicate NAV key {key}.")
        nav_value = _decimal(record.get("nav"), f"{ticker} NAV")
        shares = _exact_integer(record.get("shares_outstanding"), f"{ticker} shares")
        tna = _decimal(record.get("total_net_assets"), f"{ticker} TNA")
        if nav_value is not None and nav_value <= 0:
            raise ForeignBasketError(f"{ticker} NAV must be positive.")
        if tna is not None and tna < 0:
            raise ForeignBasketError(f"{ticker} TNA cannot be negative.")
        result[key] = (nav_value, shares, tna)
    return result


def validate_identity_weight(
    file_weight_pct: object, implied_weight_pct: object | None
) -> tuple[bool, bool, Decimal | None, str | None]:
    """Apply the loose same-session file-weight identity gate.

    The 25% tolerance screens candidate securities without requiring their
    market value to reproduce the reported basket weight exactly.
    """
    file_weight = _decimal(file_weight_pct, "file weight")
    if file_weight is None or file_weight < 0:
        raise ForeignBasketError("Identity file weight must be non-negative.")
    if file_weight < Decimal("0.001"):
        return True, True, None, None
    implied_weight = _decimal(implied_weight_pct, "implied weight")
    if implied_weight is None:
        return False, False, None, "identity_unavailable"
    ratio = implied_weight / file_weight
    if abs(ratio - Decimal(1)) <= Decimal("0.25"):
        return True, False, ratio, None
    return False, False, ratio, "identity_mismatch"


def candidate_identity_check(
    sedol: str,
    currency: str,
    symbol: str,
    holdings_snapshots: Sequence[pd.DataFrame],
    prices: pd.DataFrame,
    fx: pd.DataFrame,
    nav: pd.DataFrame,
    *,
    identity_context: _ForeignIdentityContext | None = None,
    split_events: Sequence[ForeignSplitEvent] = (),
) -> ForeignIdentityCheck:
    """Check a candidate against available same-session file weights.

    For file weights of at least 0.001%, every available same-session
    observation must fall within a 25% ratio of the reported weight. Missing
    observations do not reject a candidate if another eligible observation is
    available. Smaller lines are accepted on currency metadata alone and
    explicitly marked unchecked.
    """
    context = identity_context or build_foreign_identity_context(
        holdings_snapshots, fx, nav
    )
    nav_rows = context.nav_rows
    fx_rows = context.fx_rows
    price_rows = prices.loc[
        prices["symbol"].eq(symbol).fillna(False)
        & prices["local_currency"].eq(currency).fillna(False)
    ]
    observations: list[dict[str, object]] = []
    results: list[tuple[bool, bool, Decimal | None, str | None]] = []
    for line in context.holdings.get((sedol.upper(), currency), ()):
        if line.file_weight < Decimal("0.001"):
            continue
        candidates = price_rows.loc[
            price_rows["session_date"].eq(pd.Timestamp(line.as_of)).fillna(False)
        ]
        nav_record = nav_rows.get((line.ticker, line.as_of))
        fx_rate = fx_rows.get((currency, line.as_of))
        implied: Decimal | None = None
        if len(candidates) == 1 and nav_record is not None and fx_rate is not None:
            _, _, tna = nav_record
            quote = candidates.iloc[0]
            close = _decimal(quote.get("raw_close"), "component close")
            factor = _decimal(quote.get("minor_unit_factor"), "minor-unit factor")
            split_factor = _split_factor(symbol, line.as_of, split_events)
            if (
                tna is not None
                and tna > 0
                and line.quantity is not None
                and close is not None
                and factor is not None
            ):
                implied = (
                    line.quantity
                    * close
                    * factor
                    * split_factor
                    * fx_rate
                    / tna
                    * Decimal(100)
                )
        result = validate_identity_weight(line.file_weight, implied)
        results.append(result)
        observations.append(
            {
                "ticker": line.ticker,
                "as_of": line.as_of.isoformat(),
                "name": line.name,
                "sedol": sedol,
                "symbol": symbol,
                "file_weight": line.file_weight,
                "implied_weight": implied,
                "ratio": result[2],
            }
        )
    if not results:
        return ForeignIdentityCheck(True, True, None, None, ())
    latest_ratio = next(
        (result[2] for result in reversed(results) if result[2] is not None), None
    )
    available_results = [result for result in results if result[2] is not None]
    failed = next((result for result in available_results if not result[0]), None)
    if failed is not None:
        return ForeignIdentityCheck(
            False, False, latest_ratio, failed[3], tuple(observations)
        )
    if not available_results:
        return ForeignIdentityCheck(
            False, False, None, "identity_unavailable", tuple(observations)
        )
    return ForeignIdentityCheck(True, False, latest_ratio, None, tuple(observations))


def build_foreign_identity_context(
    holdings_snapshots: Sequence[pd.DataFrame],
    fx: pd.DataFrame,
    nav: pd.DataFrame,
) -> _ForeignIdentityContext:
    """Build validated holdings, NAV, and FX indexes for candidate checks.

    Args:
        holdings_snapshots: Same-session holdings frames to validate and index.
        fx: Canonical London-fix FX frame.
        nav: Canonical issuer NAV frame.

    Returns:
        Reusable indexes for identity checks across candidate symbols.
    """
    holdings: dict[tuple[str, str], list[_IdentityLine]] = {}
    for fund in _holdings_snapshots(holdings_snapshots):
        ticker = str(fund["ticker"].iloc[0])
        day = _session_date(fund["as_of"].iloc[0], "holdings as-of")
        for row in fund.to_dict(orient="records"):
            sedol = row.get("sedol")
            currency = row.get("local_currency")
            if _missing(sedol) or _missing(currency):
                continue
            file_weight = _decimal(row.get("weight_pct"), "file weight")
            if file_weight is None:
                raise ForeignBasketError("Identity file weight cannot be missing.")
            holdings.setdefault((str(sedol).upper(), str(currency)), []).append(
                _IdentityLine(
                    ticker,
                    day,
                    str(row["name"]),
                    file_weight,
                    _decimal(row.get("quantity_exact"), "holdings quantity"),
                )
            )
    return _ForeignIdentityContext(
        {key: tuple(lines) for key, lines in holdings.items()},
        _nav_index(nav),
        _fx_index(fx),
    )


def _so_change(
    ticker: str,
    day: date,
    nav_rows: Mapping[
        tuple[str, date], tuple[Decimal | None, int | None, Decimal | None]
    ],
) -> int | None:
    current = nav_rows.get((ticker, day))
    if current is None or current[1] is None:
        return None
    try:
        prior_day = session_offset(day, -1).date()
    except (IndexError, ValueError):
        return None
    prior = nav_rows.get((ticker, prior_day))
    if prior is None or prior[1] is None:
        return None
    return current[1] - prior[1]


def _split_factor(
    symbol: str, holdings_as_of: date, splits: Sequence[ForeignSplitEvent]
) -> Decimal:
    factor = Decimal(1)
    for event in splits:
        if event.symbol == symbol and event.session_date > holdings_as_of:
            factor *= event.ratio
    return factor


def _component_close(
    symbol: str,
    currency: str,
    valuation_date: date,
    component_rows: Mapping[str, Mapping[date, Mapping[str, object]]],
) -> tuple[Mapping[str, object] | None, bool, str | None]:
    rows = component_rows.get(symbol, {})
    direct = rows.get(valuation_date)
    if direct is not None and direct.get("local_currency") == currency:
        return direct, False, None
    candidates = [
        row
        for row in rows.values()
        if row.get("local_currency") == currency
        and _session_date(row.get("session_date"), "component session date")
        <= valuation_date
    ]
    if not candidates:
        return None, False, "missing_component_price"
    calendar_code = str(candidates[0].get("calendar"))
    try:
        if _exchange_calendar(calendar_code).is_session(pd.Timestamp(valuation_date)):
            return None, False, "missing_component_price"
        previous_sessions = _exchange_calendar(calendar_code).sessions_in_range(
            pd.Timestamp(valuation_date - timedelta(days=20)),
            pd.Timestamp(valuation_date - timedelta(days=1)),
        )
    except (KeyError, ValueError):
        return None, False, "unknown_exchange_calendar"
    allowed = {pd.Timestamp(session).date() for session in previous_sessions[-3:]}
    available = [
        (day, row)
        for day, row in rows.items()
        if day in allowed
        and day <= valuation_date
        and row.get("local_currency") == currency
    ]
    if not available:
        return None, False, "stale_component_price"
    latest_day, latest_row = max(available, key=lambda item: item[0])
    if latest_day > valuation_date:
        return None, False, "stale_component_price"
    return latest_row, True, None


def _fx_rate(
    currency: str,
    valuation_date: date,
    rates: Mapping[tuple[str, date], Decimal],
) -> Decimal | None:
    if currency == "USD":
        return Decimal(1)
    return rates.get((currency, valuation_date))


def _holdings_snapshots(
    snapshots: Sequence[pd.DataFrame],
) -> list[pd.DataFrame]:
    required = {
        "ticker",
        "as_of",
        "position",
        "name",
        "security_ticker",
        "sedol",
        "weight_pct",
        "quantity_exact",
        "local_currency",
        "layout",
    }
    validated: list[pd.DataFrame] = []
    for snapshot in snapshots:
        if not required.issubset(snapshot.columns):
            raise ForeignBasketError("Holdings snapshot schema is incomplete.")
        if snapshot.empty:
            continue
        for value in snapshot["ticker"].array:
            if not isinstance(value, str) or not value:
                raise ForeignBasketError("Holdings ticker keys must be non-empty text.")
        for value in snapshot["name"].array:
            if not isinstance(value, str) or not value:
                raise ForeignBasketError("Holdings line names must be non-empty text.")
        for value in snapshot["as_of"].array:
            day = _session_date(value, "holdings as-of")
            if not is_session(day):
                raise ForeignBasketError("Holdings as-of dates must be XNYS sessions.")
        for value in snapshot["position"].array:
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or int(value) <= 0
            ):
                raise ForeignBasketError(
                    "Holdings positions must be positive integers."
                )
        for column in ("sedol", "security_ticker", "local_currency"):
            for value in snapshot[column].array:
                if not _missing(value) and not isinstance(value, str):
                    raise ForeignBasketError(
                        f"Holdings {column} values must be text or missing."
                    )
        for value in snapshot["layout"].array:
            if not isinstance(value, str) or not value:
                raise ForeignBasketError("Holdings layouts must be non-empty text.")
        for value in snapshot["weight_pct"].array:
            if _decimal(value, "holdings file weight") is None:
                raise ForeignBasketError("Holdings file weights cannot be missing.")
        for value in snapshot["quantity_exact"].array:
            if not _missing(value) and not isinstance(value, str):
                raise ForeignBasketError("Exact holdings quantities must be text.")
        for ticker, fund in snapshot.groupby("ticker", sort=True):
            if not isinstance(ticker, str) or fund["as_of"].nunique(dropna=False) != 1:
                raise ForeignBasketError("Each holdings fund needs one as-of date.")
            if fund["layout"].nunique(dropna=False) != 1:
                raise ForeignBasketError("Each holdings fund needs one layout.")
            as_of = _session_date(fund["as_of"].iloc[0], "holdings as-of")
            if fund["position"].isna().any() or fund["position"].duplicated().any():
                raise ForeignBasketError(
                    "Holdings positions must be unique and non-null."
                )
        validated.append(snapshot.reset_index(drop=True))
    try:
        normalized, _ = deduplicate_identical_as_of_frames(
            validated,
            [Path(f"snapshot-{index}") for index in range(len(validated))],
            [None] * len(validated),
        )
    except ValueError as error:
        raise ForeignBasketError(str(error)) from error
    indexed: dict[tuple[str, date], pd.DataFrame] = {}
    for _, snapshot in normalized:
        for ticker, fund in snapshot.groupby("ticker", sort=True):
            if not isinstance(ticker, str):
                raise ForeignBasketError("Holdings fund tickers must be text.")
            as_of = _session_date(fund["as_of"].iloc[0], "holdings as-of")
            key = (ticker, as_of)
            if key in indexed:
                raise ForeignBasketError(f"Duplicate holdings snapshot {key}.")
            indexed[key] = fund.sort_values("position", kind="mergesort").reset_index(
                drop=True
            )
    return [
        indexed[key] for key in sorted(indexed, key=lambda item: (item[1], item[0]))
    ]


def _unmapped_description(name: str, reason: str) -> dict[str, str]:
    return {"name": name, "reason": reason}


def foreign_basket_history(
    holdings_snapshots: Sequence[pd.DataFrame],
    prices: pd.DataFrame,
    fx: pd.DataFrame,
    nav: pd.DataFrame,
    mappings: pd.DataFrame,
    splits: Sequence[ForeignSplitEvent],
    exchanges: ForeignExchangeConfig,
    *,
    market_statuses: Sequence[ForeignMarketStatus] = (),
    market_started_at: object | None = None,
    require_market_capture: bool = False,
) -> pd.DataFrame:
    """Value each holdings snapshot at both XNYS alignments.

    Securities are valued at exchange-local Yahoo closes, adjusted to the
    holdings share basis using captured split events, then converted to USD
    with the close of the London 15:00–16:00 hourly FX bar. An exchange holiday
    may use the last close from the prior three exchange sessions; an open
    session with a missing close is not carried. Missing London FX makes the
    whole basket value null, while unmapped or stale lines remain visible as
    unpriced weight in a partial result.

    Args:
        holdings_snapshots: Canonical point-in-time holdings vintages.
        prices: Validated foreign-market price rows.
        fx: Validated London-fix rows in USD per local currency unit.
        nav: Canonical SSGA NAV and shares-outstanding rows.
        mappings: Verified SEDOL-to-Yahoo selections.
        splits: Split events re-derived from the same Yahoo price vintage.
        exchanges: Exchange configuration used for holiday carry calendars.
        market_statuses: Per-request quote validation results.
        market_started_at: Capture timestamp from the market vintage manifest.
        require_market_capture: Whether to reject valuations when capture
            metadata is missing or less than 30 minutes after a component's
            listing-exchange close or the London FX bar end.

    Returns:
        One row per fund, holdings snapshot, and alignment.

    Raises:
        ForeignBasketError: If required schemas, keys, or numeric scalars are
            malformed or ambiguous.
    """
    mapping_rows = _mapping_index(mappings, exchanges)
    component_rows = _component_index(prices, mapping_rows)
    fx_rates = _fx_index(fx)
    nav_rows = _nav_index(nav)
    status_rows: dict[tuple[str, str], ForeignMarketStatus] = {}
    for status in market_statuses:
        if status.kind == "component":
            key = (status.symbol, status.currency)
            if key in status_rows:
                raise ForeignBasketError(f"Duplicate component status {key}.")
            status_rows[key] = status
    split_events = tuple(splits)
    records: list[dict[str, object]] = []
    for fund in _holdings_snapshots(holdings_snapshots):
        ticker = str(fund["ticker"].iloc[0])
        holdings_as_of = _session_date(fund["as_of"].iloc[0], "holdings as-of")
        for alignment in _ALIGNMENTS:
            valuation_timestamp = (
                pd.Timestamp(holdings_as_of)
                if alignment == "same_session"
                else next_session(holdings_as_of)
            )
            valuation_date = valuation_timestamp.date()
            capture_eligible = True
            total = Decimal(0)
            priced_line_value = Decimal(0)
            file_weight = Decimal(0)
            priced_weight = Decimal(0)
            priced_file_weight = Decimal(0)
            unpriced_weight = Decimal(0)
            carried_weight = Decimal(0)
            missing_fx = False
            unpriced_lines: list[dict[str, str]] = []
            fund_records = cast(list[dict[str, object]], fund.to_dict(orient="records"))
            for row in fund_records:
                name = str(row["name"])
                weight = _decimal(row["weight_pct"], f"{ticker} file weight")
                quantity = _decimal(row["quantity_exact"], f"{ticker} quantity")
                currency_value = row.get("local_currency")
                file_weight += weight or Decimal(0)
                kind = _line_kind(row)
                if weight is None or quantity is None:
                    unpriced_weight += weight or Decimal(0)
                    unpriced_lines.append(
                        _unmapped_description(name, "missing_weight_or_quantity")
                    )
                    continue
                if kind == "future":
                    priced_weight += weight
                    priced_file_weight += weight
                    continue
                if not isinstance(currency_value, str):
                    unpriced_weight += weight
                    unpriced_lines.append(
                        _unmapped_description(name, "unrecognized_or_missing_currency")
                    )
                    continue
                if kind == "unpriced":
                    unpriced_weight += weight
                    unpriced_lines.append(_unmapped_description(name, "missing_sedol"))
                    continue
                currency = currency_value
                fx_rate = _fx_rate(currency, valuation_date, fx_rates)
                if fx_rate is None:
                    missing_fx = True
                    unpriced_weight += weight
                    unpriced_lines.append(_unmapped_description(name, "missing_fx"))
                    continue
                if (
                    require_market_capture
                    and currency != "USD"
                    and not _capture_at_or_after_london_fx_bar_end(
                        market_started_at, valuation_date
                    )
                ):
                    capture_eligible = False
                if kind in {"cash", "usd_money_market"}:
                    line_value = quantity * fx_rate
                    total += line_value
                    priced_line_value += line_value
                    priced_weight += weight
                    priced_file_weight += weight
                    continue
                sedol_value = row.get("sedol")
                if not isinstance(sedol_value, str):
                    unpriced_weight += weight
                    unpriced_lines.append(_unmapped_description(name, "missing_sedol"))
                    continue
                mapping = mapping_rows.get((sedol_value.upper(), currency))
                if (
                    mapping is None
                    or mapping.get("status") != "mapped"
                    or not isinstance(mapping.get("yahoo_symbol"), str)
                ):
                    unpriced_weight += weight
                    reason_value = (
                        "unmapped_sedol"
                        if mapping is None
                        else str(mapping.get("reason") or "unmapped_sedol")
                    )
                    unpriced_lines.append(_unmapped_description(name, reason_value))
                    continue
                symbol = str(mapping["yahoo_symbol"])
                if require_market_capture and not _capture_at_or_after_exchange_close(
                    market_started_at,
                    valuation_date,
                    str(mapping.get("calendar")),
                ):
                    capture_eligible = False
                provider_status = status_rows.get((symbol, currency))
                if provider_status is not None and provider_status.status != "success":
                    unpriced_weight += weight
                    unpriced_lines.append(
                        _unmapped_description(
                            name, provider_status.reason_code or "provider_validation"
                        )
                    )
                    continue
                component, carried, missing_reason = _component_close(
                    symbol,
                    currency,
                    valuation_date,
                    component_rows,
                )
                if component is None:
                    unpriced_weight += weight
                    unpriced_lines.append(
                        _unmapped_description(
                            name, missing_reason or "missing_component_price"
                        )
                    )
                    continue
                local_close = _decimal(component.get("raw_close"), f"{symbol} close")
                minor_factor = _decimal(
                    component.get("minor_unit_factor"), f"{symbol} price factor"
                )
                if local_close is None or minor_factor is None:
                    unpriced_weight += weight
                    unpriced_lines.append(
                        _unmapped_description(name, "missing_component_price")
                    )
                    continue
                split_factor = _split_factor(symbol, holdings_as_of, split_events)
                line_value = (
                    quantity * local_close * minor_factor * split_factor * fx_rate
                )
                total += line_value
                priced_line_value += line_value
                priced_weight += weight
                priced_file_weight += weight
                if carried:
                    carried_weight += weight
            nav_row = nav_rows.get((ticker, valuation_date))
            nav_value: Decimal | None = None if nav_row is None else nav_row[0]
            shares: int | None = None if nav_row is None else nav_row[1]
            tna: Decimal | None = None if nav_row is None else nav_row[2]
            nav_x_so = (
                nav_value * shares
                if nav_value is not None and shares is not None and shares > 0
                else None
            )
            basket_value: Decimal | None = (
                None if missing_fx or not capture_eligible else total
            )
            gap_bps = (
                float((basket_value / nav_x_so - Decimal(1)) * Decimal(10_000))
                if basket_value is not None and nav_x_so is not None
                else None
            )
            gap_vs_tna = (
                float((basket_value / tna - Decimal(1)) * Decimal(10_000))
                if basket_value is not None and tna is not None and tna > 0
                else None
            )
            priced_vs_file_weight = (
                float(
                    (priced_line_value / tna - priced_file_weight / Decimal(100))
                    * Decimal(10_000)
                )
                if capture_eligible
                and alignment == "same_session"
                and tna is not None
                and tna > 0
                else None
            )
            if not capture_eligible:
                status_value = "components_captured_before_close"
            elif nav_value is None or shares is None or shares <= 0:
                status_value = "missing_nav"
            elif missing_fx:
                status_value = "missing_fx"
            elif unpriced_lines:
                status_value = "partial_unpriced"
            elif carried_weight != 0:
                status_value = "ok_with_carry"
            else:
                status_value = "ok"
            records.append(
                {
                    "ticker": ticker,
                    "holdings_as_of": pd.Timestamp(holdings_as_of),
                    "valuation_date": pd.Timestamp(valuation_date),
                    "alignment": alignment,
                    "basket_value_usd": None
                    if basket_value is None
                    else float(basket_value),
                    "nav_x_so_usd": None if nav_x_so is None else float(nav_x_so),
                    "tna_usd": None if tna is None else float(tna),
                    "gap_bps": gap_bps,
                    "gap_vs_tna_bps": gap_vs_tna,
                    "priced_vs_file_weight_bps": priced_vs_file_weight,
                    "file_weight_sum_pct": float(file_weight),
                    "priced_weight_pct": float(priced_weight),
                    "unpriced_weight_pct": float(unpriced_weight),
                    "carried_weight_pct": float(carried_weight),
                    "unmapped_lines": json.dumps(
                        unpriced_lines, ensure_ascii=False, sort_keys=True
                    ),
                    "so_change_vs_prior": _so_change(ticker, valuation_date, nav_rows),
                    "status": status_value,
                }
            )
    so_change_values: list[int | None] = [
        cast(int | None, record.pop("so_change_vs_prior")) for record in records
    ]
    output_columns = [
        column for column in FOREIGN_BASKET_COLUMNS if column != "so_change_vs_prior"
    ]
    output = pd.DataFrame.from_records(records, columns=output_columns)
    output.insert(
        FOREIGN_BASKET_COLUMNS.index("so_change_vs_prior"),
        "so_change_vs_prior",
        pd.Series(pd.array(so_change_values, dtype="Int64"), dtype="Int64"),
    )
    for column in ("ticker", "alignment", "unmapped_lines", "status"):
        output[column] = output[column].astype("string")
    for column in ("holdings_as_of", "valuation_date"):
        output[column] = pd.to_datetime(output[column]).astype("datetime64[ns]")
    for column in (
        "basket_value_usd",
        "nav_x_so_usd",
        "tna_usd",
        "gap_bps",
        "gap_vs_tna_bps",
        "priced_vs_file_weight_bps",
        "file_weight_sum_pct",
        "priced_weight_pct",
        "unpriced_weight_pct",
        "carried_weight_pct",
    ):
        output[column] = pd.to_numeric(output[column], errors="raise").astype("float64")
    alignment_order = pd.Categorical(
        output["alignment"], categories=_ALIGNMENTS, ordered=True
    )
    output = (
        output.assign(_alignment_order=alignment_order)
        .sort_values(["holdings_as_of", "ticker", "_alignment_order"], kind="mergesort")
        .drop(columns="_alignment_order")
        .reset_index(drop=True)
    )
    return output
