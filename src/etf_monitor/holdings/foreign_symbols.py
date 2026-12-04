"""OpenFIGI SEDOL resolution and immutable foreign-symbol mapping vintages."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from etf_monitor.configuration import load_yaml_bytes, read_config_bytes
from etf_monitor.holdings.vintage import (
    VintageError,
    read_vintage_dir,
    sha256_hex,
    write_vintage_dir,
)
from etf_monitor.providers.transport import OpenFigiTransport, ProviderTransportError

FOREIGN_SYMBOL_VINTAGE_FORMAT_VERSION = 1
FOREIGN_SYMBOL_COLUMNS = (
    "sedol",
    "currency",
    "yahoo_symbol",
    "exch_code",
    "mapping_rule",
    "exchange_timezone",
    "calendar",
    "status",
    "reason",
)
_SEDOL_PATTERN = re.compile(r"^[A-Z0-9]{7}$")
_CURRENCY_PATTERN = re.compile(r"^[A-Z]{3}$")
_OPENFIGI_JOBS_PER_REQUEST = 10
_OPENFIGI_MIN_SECONDS_BETWEEN_REQUESTS = 2.5
_OPENFIGI_MAX_429_RETRIES = 5
_MINOR_UNITS = {"GBP": ("GBp", 100.0), "ZAR": ("ZAc", 100.0), "ILS": ("ILA", 100.0)}


class ForeignSymbolError(ValueError):
    """Indicate invalid foreign-symbol configuration or provider metadata."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True, slots=True)
class ExchangeListing:
    """One allowed OpenFIGI exchange and its Yahoo/calendar metadata."""

    currency: str
    exch_code: str
    suffix: str
    timezone: str
    calendar: str


@dataclass(frozen=True, slots=True)
class ForeignExchangeConfig:
    """Validated currency-to-exchange configuration and source digest."""

    listings: Mapping[str, Mapping[str, ExchangeListing]]
    sha256: str


@dataclass(frozen=True, slots=True)
class SymbolOverride:
    """One reviewed SEDOL-to-Yahoo symbol override."""

    symbol: str
    exch_code: str
    reason: str


@dataclass(frozen=True, slots=True)
class ForeignSymbolOverrides:
    """Validated SEDOL overrides and source digest."""

    entries: Mapping[str, SymbolOverride]
    sha256: str


@dataclass(frozen=True, slots=True)
class OpenFigiJobResult:
    """One SEDOL's unmodified ordered FIGI listings or mapping error."""

    sedol: str
    listings: tuple[tuple[str, str], ...]
    error_code: str | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class OpenFigiBatch:
    """One OpenFIGI request batch and its raw response or terminal failure."""

    sedols: tuple[str, ...]
    raw_payload: bytes | None
    http_status: int | None
    error_code: str | None
    detail: str | None
    retry_count: int


@dataclass(frozen=True, slots=True)
class OpenFigiMappingBatch:
    """All OpenFIGI requests in one timestamped mapping run."""

    batch_id: str
    started_at: datetime
    requests: tuple[OpenFigiBatch, ...]


@dataclass(frozen=True, slots=True)
class ForeignSymbolVintage:
    """A verified SEDOL-to-Yahoo mapping vintage re-derived from raw responses."""

    path: Path
    manifest: dict[str, object]
    frame: pd.DataFrame
    requests: tuple[OpenFigiBatch, ...] = ()


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard JSON numeric constant {token!r}")


def _object(value: object, label: str) -> dict[object, object]:
    if not isinstance(value, dict):
        raise ForeignSymbolError("invalid_config", f"{label} must be a mapping.")
    return value


def load_foreign_exchange_config(
    path: Path | None = None,
) -> ForeignExchangeConfig:
    """Load validated exchange suffixes, timezones, and calendar identifiers.

    Args:
        path: Optional YAML path used by tests; package data is the default.

    Returns:
        Currency-to-exchange configuration with its exact source digest.

    Raises:
        ForeignSymbolError: If a currency, exchange, timezone, or calendar is
            malformed.
    """
    payload, source = read_config_bytes(path, "foreign_exchanges.yaml")
    parsed = load_yaml_bytes(payload, source=source)
    root = _object(parsed, source)
    listings: dict[str, dict[str, ExchangeListing]] = {}
    for currency_value, exchanges_value in root.items():
        currency = str(currency_value)
        if _CURRENCY_PATTERN.fullmatch(currency) is None:
            raise ForeignSymbolError(
                "invalid_config", f"Invalid local currency key {currency!r}."
            )
        exchanges = _object(exchanges_value, f"{source}:{currency}")
        listings[currency] = {}
        for exch_value, descriptor_value in exchanges.items():
            exch_code = str(exch_value)
            if not exch_code.isupper() or not exch_code.isalpha():
                raise ForeignSymbolError(
                    "invalid_config", f"Invalid exchange code {exch_code!r}."
                )
            descriptor = _object(descriptor_value, f"{source}:{currency}:{exch_code}")
            suffix = descriptor.get("suffix")
            timezone = descriptor.get("timezone")
            calendar = descriptor.get("calendar")
            if (
                not isinstance(suffix, str)
                or (suffix and not suffix.startswith("."))
                or not isinstance(timezone, str)
                or not isinstance(calendar, str)
                or not calendar
            ):
                raise ForeignSymbolError(
                    "invalid_config",
                    f"Exchange {exch_code!r} must define suffix, timezone, and calendar.",
                )
            try:
                ZoneInfo(timezone)
            except (ZoneInfoNotFoundError, ValueError) as error:
                raise ForeignSymbolError(
                    "invalid_config",
                    f"Exchange {exch_code!r} has unknown timezone {timezone!r}.",
                ) from error
            listings[currency][exch_code] = ExchangeListing(
                currency, exch_code, suffix, timezone, calendar
            )
    if "USD" not in listings or "US" not in listings["USD"]:
        raise ForeignSymbolError(
            "invalid_config", "USD must allow the US exchange with no suffix."
        )
    if listings["USD"]["US"].suffix != "":
        raise ForeignSymbolError("invalid_config", "The US Yahoo suffix must be empty.")
    return ForeignExchangeConfig(listings, sha256_hex(payload))


def load_foreign_symbol_overrides(
    path: Path | None = None,
) -> ForeignSymbolOverrides:
    """Load validated SEDOL-to-symbol overrides from YAML.

    Args:
        path: Optional YAML path used by tests; package data is the default.

    Returns:
        Override map and the exact source digest.

    Raises:
        ForeignSymbolError: If any override lacks a valid SEDOL, symbol,
            exchange code, or reason.
    """
    payload, source = read_config_bytes(path, "foreign_symbol_overrides.yaml")
    parsed = load_yaml_bytes(payload, source=source)
    root = _object(parsed, source)
    entries: dict[str, SymbolOverride] = {}
    for sedol_value, override_value in root.items():
        sedol = str(sedol_value).upper()
        if _SEDOL_PATTERN.fullmatch(sedol) is None:
            raise ForeignSymbolError("invalid_config", f"Invalid SEDOL {sedol!r}.")
        override = _object(override_value, f"{source}:{sedol}")
        symbol = override.get("symbol")
        exch_code = override.get("exch_code")
        reason = override.get("reason")
        if (
            not isinstance(symbol, str)
            or not symbol.strip()
            or not isinstance(exch_code, str)
            or not exch_code.isupper()
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ForeignSymbolError(
                "invalid_config",
                f"Override for {sedol} requires symbol, exch_code, and reason.",
            )
        entries[sedol] = SymbolOverride(symbol.strip(), exch_code, reason.strip())
    return ForeignSymbolOverrides(entries, sha256_hex(payload))


def normalize_sedol(value: object) -> str:
    """Validate and uppercase one SEDOL before it reaches OpenFIGI.

    Raises:
        ForeignSymbolError: If the value is not a seven-character identifier.
    """
    if not isinstance(value, str):
        raise ForeignSymbolError("invalid_sedol", "SEDOL must be text.")
    sedol = value.strip().upper()
    if _SEDOL_PATTERN.fullmatch(sedol) is None:
        raise ForeignSymbolError("invalid_sedol", f"Invalid SEDOL {value!r}.")
    return sedol


def yahoo_symbol_from_listing(ticker: str, suffix: str, currency: str) -> str:
    """Format an OpenFIGI ticker using Yahoo's space, slash, and HK conventions."""
    value = ticker.strip()
    if value.endswith("/"):
        value = value[:-1]
    formatted = re.sub(r"[ /]+", "-", value)
    if not formatted:
        raise ForeignSymbolError("invalid_listing", "OpenFIGI ticker is empty.")
    if currency == "HKD" and formatted.isdigit():
        formatted = formatted.zfill(4)
    return f"{formatted}{suffix}"


def yahoo_kosdaq_retry_symbol(symbol: str) -> str | None:
    """Return the Yahoo KOSDAQ suffix alternative for a `.KS` candidate."""
    return f"{symbol[:-3]}.KQ" if symbol.endswith(".KS") else None


def yahoo_search_queries(name: str) -> tuple[str, ...]:
    """Return the full, three-word, and two-word SSGA search queries in order."""
    words = name.split()
    candidates = (name.strip(), " ".join(words[:3]), " ".join(words[:2]))
    return tuple(dict.fromkeys(query for query in candidates if query))


def parse_yahoo_search_candidates(
    payload: bytes, currency: str, exchanges: ForeignExchangeConfig
) -> tuple[tuple[str, ExchangeListing], ...]:
    """Keep Yahoo search quote symbols ending in an allowed currency suffix."""
    try:
        raw = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ForeignSymbolError(
            "malformed_search_payload", "Yahoo search response is not valid JSON."
        ) from error
    if not isinstance(raw, dict) or not isinstance(raw.get("quotes"), list):
        raise ForeignSymbolError(
            "malformed_search_payload", "Yahoo search response lacks a quotes list."
        )
    allowed = exchanges.listings.get(currency, {})
    other_suffixes = {
        listing.suffix
        for listings in exchanges.listings.values()
        for listing in listings.values()
        if listing.suffix
    }
    candidates: list[tuple[str, ExchangeListing]] = []
    seen: set[str] = set()
    for quote in raw["quotes"]:
        if not isinstance(quote, dict):
            continue
        symbol = quote.get("symbol")
        if not isinstance(symbol, str) or not symbol or symbol in seen:
            continue
        listing = next(
            (
                candidate
                for candidate in allowed.values()
                if candidate.suffix and symbol.endswith(candidate.suffix)
            ),
            None,
        )
        if listing is None and "" in {item.suffix for item in allowed.values()}:
            if not any(symbol.endswith(suffix) for suffix in other_suffixes):
                listing = allowed["US"]
        if listing is not None:
            candidates.append((symbol, listing))
            seen.add(symbol)
    return tuple(candidates)


def validate_yahoo_quote_metadata(
    meta: Mapping[str, object], requested_symbol: str, local_currency: str
) -> float:
    """Validate Yahoo identity and currency, returning a minor-unit factor.

    Args:
        meta: Yahoo chart metadata for the requested symbol.
        requested_symbol: Exact Yahoo symbol sent to the provider.
        local_currency: Three-letter currency in the SSGA holdings line.

    Returns:
        A factor that converts Yahoo's raw close into local-currency units.

    Raises:
        ForeignSymbolError: If symbol identity or quote currency does not match.
    """
    returned_symbol = meta.get("symbol")
    if returned_symbol != requested_symbol:
        raise ForeignSymbolError(
            "provider_symbol_mismatch",
            f"Yahoo returned {returned_symbol!r}, not requested {requested_symbol!r}.",
        )
    provider_currency = meta.get("currency")
    if not isinstance(provider_currency, str):
        raise ForeignSymbolError(
            "missing_provider_currency", "Yahoo meta.currency is missing."
        )
    if provider_currency == local_currency:
        return 1.0
    minor_unit = _MINOR_UNITS.get(local_currency)
    if minor_unit is not None and provider_currency == minor_unit[0]:
        return 1.0 / minor_unit[1]
    raise ForeignSymbolError(
        "currency_mismatch",
        f"Yahoo currency {provider_currency!r} does not match "
        f"holdings currency {local_currency!r}.",
    )


def _retry_after(headers: Mapping[str, str], retry_count: int) -> float:
    raw_value = next(
        (value for key, value in headers.items() if key.lower() == "retry-after"),
        None,
    )
    try:
        seconds = float(raw_value) if raw_value is not None else 0.0
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds > 0 and seconds < float("inf"):
        return min(seconds, 300.0)
    return float(min(2**retry_count, 60))


def fetch_openfigi_mappings(
    sedols: Collection[str],
    transport: OpenFigiTransport,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    sleeper: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> OpenFigiMappingBatch:
    """Fetch SEDOLs in unauthenticated OpenFIGI batches with 429 backoff.

    The public mapping API permits 10 jobs per request and 25 requests per
    minute. Requests are spaced 2.5 seconds apart; HTTP 429 retries honor the
    documented ``Retry-After`` header, with bounded exponential fallback.

    Args:
        sedols: SEDOL identifiers to map; duplicates are requested once.
        transport: OpenFIGI HTTP adapter.
        clock: UTC timestamp source resolved once for the full batch.
        sleeper: Injected delay function for tests.
        monotonic: Injected clock for request spacing.

    Returns:
        Timestamped requests, including exact successful response bodies and
        terminal per-request failures.

    Raises:
        ValueError: If the batch clock is naive or an input SEDOL is invalid.
    """
    normalized = tuple(sorted({normalize_sedol(value) for value in sedols}))
    started_at = clock()
    if started_at.tzinfo is None or started_at.utcoffset() is None:
        raise ValueError("clock() must return a timezone-aware datetime.")
    started_at = started_at.astimezone(UTC)
    batch_id = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    request_results: list[OpenFigiBatch] = []
    last_request_start: float | None = None
    for offset in range(0, len(normalized), _OPENFIGI_JOBS_PER_REQUEST):
        jobs = normalized[offset : offset + _OPENFIGI_JOBS_PER_REQUEST]
        payload = json.dumps(
            [{"idType": "ID_SEDOL", "idValue": sedol} for sedol in jobs],
            separators=(",", ":"),
        ).encode()
        retry_count = 0
        raw_payload: bytes | None = None
        http_status: int | None = None
        error_code: str | None = None
        detail: str | None = None
        while True:
            now = monotonic()
            if last_request_start is not None:
                delay = _OPENFIGI_MIN_SECONDS_BETWEEN_REQUESTS - (
                    now - last_request_start
                )
                if delay > 0:
                    sleeper(delay)
            last_request_start = monotonic()
            try:
                http_status, headers, response = transport.post(payload)
            except ProviderTransportError as error:
                error_code, detail = "transport", str(error)
                break
            if http_status == 429 and retry_count < _OPENFIGI_MAX_429_RETRIES:
                sleeper(_retry_after(headers, retry_count))
                retry_count += 1
                continue
            if http_status == 200:
                raw_payload = response
            else:
                error_code = f"http_{http_status}"
                detail = f"OpenFIGI returned HTTP {http_status}."
                raw_payload = response
            break
        request_results.append(
            OpenFigiBatch(
                tuple(jobs),
                raw_payload,
                http_status,
                error_code,
                detail,
                retry_count,
            )
        )
    return OpenFigiMappingBatch(batch_id, started_at, tuple(request_results))


def openfigi_job_results(
    request: OpenFigiBatch,
) -> tuple[OpenFigiJobResult, ...]:
    """Parse one OpenFIGI response without misaligning partial job arrays."""
    if request.error_code is not None:
        return tuple(
            OpenFigiJobResult(sedol, (), request.error_code, request.detail)
            for sedol in request.sedols
        )
    if request.raw_payload is None:
        return tuple(
            OpenFigiJobResult(sedol, (), "missing_response", None)
            for sedol in request.sedols
        )
    try:
        payload = json.loads(request.raw_payload, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        detail = f"OpenFIGI response is not strict JSON: {error}."
        return tuple(
            OpenFigiJobResult(sedol, (), "malformed_response", detail)
            for sedol in request.sedols
        )
    if not isinstance(payload, list):
        code, detail = "malformed_response", "OpenFIGI response must be a list."
    elif not payload:
        code, detail = "empty_response", "OpenFIGI returned an empty response list."
    elif len(payload) != len(request.sedols):
        code, detail = (
            "partial_response",
            f"OpenFIGI returned {len(payload)} results for {len(request.sedols)} jobs.",
        )
    else:
        code, detail = "", ""
    if code:
        return tuple(
            OpenFigiJobResult(sedol, (), code, detail) for sedol in request.sedols
        )

    results: list[OpenFigiJobResult] = []
    for sedol, item in zip(request.sedols, payload, strict=True):
        if not isinstance(item, dict):
            results.append(
                OpenFigiJobResult(
                    sedol,
                    (),
                    "malformed_result",
                    "OpenFIGI job result is not an object.",
                )
            )
            continue
        data = item.get("data")
        if isinstance(data, list):
            listings: list[tuple[str, str]] = []
            malformed = False
            for listing in data:
                if not isinstance(listing, dict):
                    malformed = True
                    break
                ticker, exch_code = listing.get("ticker"), listing.get("exchCode")
                if not isinstance(ticker, str) or not isinstance(exch_code, str):
                    malformed = True
                    break
                listings.append((ticker, exch_code))
            if malformed:
                results.append(
                    OpenFigiJobResult(
                        sedol,
                        (),
                        "malformed_listing",
                        "OpenFIGI listing is missing ticker or exchCode.",
                    )
                )
            else:
                results.append(
                    OpenFigiJobResult(
                        sedol,
                        tuple(listings),
                        None if listings else "no_listing",
                        None if listings else "OpenFIGI returned no listings.",
                    )
                )
            continue
        provider_error = item.get("error")
        if isinstance(provider_error, str):
            results.append(OpenFigiJobResult(sedol, (), "no_match", provider_error))
        else:
            results.append(
                OpenFigiJobResult(
                    sedol,
                    (),
                    "malformed_result",
                    "OpenFIGI result contains neither data nor an error.",
                )
            )
    return tuple(results)


def select_symbol_mapping(
    sedol: str,
    currency: str,
    result: OpenFigiJobResult | None,
    exchanges: ForeignExchangeConfig,
    overrides: ForeignSymbolOverrides,
) -> dict[str, object]:
    """Select a Yahoo symbol using the configured currency-specific listing rule."""
    normalized = normalize_sedol(sedol)
    if _CURRENCY_PATTERN.fullmatch(currency) is None:
        raise ForeignSymbolError(
            "invalid_currency", f"Invalid local currency {currency!r}."
        )
    listings = exchanges.listings.get(currency, {})
    override = overrides.entries.get(normalized)
    if override is not None:
        exchange = listings.get(override.exch_code)
        if exchange is None:
            return _mapping_record(
                normalized,
                currency,
                None,
                override.exch_code,
                "unmapped",
                None,
                None,
                "unmapped",
                "override_exchange_not_allowed",
            )
        return _mapping_record(
            normalized,
            currency,
            override.symbol,
            override.exch_code,
            "override",
            exchange.timezone,
            exchange.calendar,
            "mapped",
            override.reason,
        )
    if result is None:
        return _mapping_record(
            normalized,
            currency,
            None,
            None,
            "unmapped",
            None,
            None,
            "unmapped",
            "missing_openfigi_result",
        )
    if result.error_code is not None:
        return _mapping_record(
            normalized,
            currency,
            None,
            None,
            "unmapped",
            None,
            None,
            "unmapped",
            result.error_code,
        )
    candidates: list[tuple[str, ExchangeListing]] = []
    for ticker, exch_code in result.listings:
        exchange = listings.get(exch_code)
        if exchange is not None and ticker.strip():
            candidates.append((ticker, exchange))
    if not candidates:
        return _mapping_record(
            normalized,
            currency,
            None,
            None,
            "unmapped",
            None,
            None,
            "unmapped",
            "no_allowed_listing",
        )
    ticker, exchange = candidates[0]
    rule = "unique" if len(candidates) == 1 else "first_of_n"
    return _mapping_record(
        normalized,
        currency,
        yahoo_symbol_from_listing(ticker, exchange.suffix, currency),
        exchange.exch_code,
        rule,
        exchange.timezone,
        exchange.calendar,
        "mapped",
        None,
    )


def _mapping_record(
    sedol: str,
    currency: str,
    symbol: str | None,
    exch_code: str | None,
    rule: str,
    exchange_timezone: str | None,
    calendar: str | None,
    status: str,
    reason: str | None,
) -> dict[str, object]:
    return {
        "sedol": sedol,
        "currency": currency,
        "yahoo_symbol": symbol,
        "exch_code": exch_code,
        "mapping_rule": rule,
        "exchange_timezone": exchange_timezone,
        "calendar": calendar,
        "status": status,
        "reason": reason,
    }


def build_symbol_mapping_frame(
    line_currencies: Mapping[str, Collection[str]],
    requests: Sequence[OpenFigiBatch],
    exchanges: ForeignExchangeConfig,
    overrides: ForeignSymbolOverrides,
) -> pd.DataFrame:
    """Build deterministic SEDOL/currency mappings from immutable responses."""
    results: dict[str, OpenFigiJobResult] = {}
    for request in requests:
        for result in openfigi_job_results(request):
            if result.sedol in results:
                raise ForeignSymbolError(
                    "duplicate_sedol_result",
                    f"OpenFIGI returned duplicate jobs for {result.sedol}.",
                )
            results[result.sedol] = result
    records = [
        select_symbol_mapping(sedol, currency, results.get(sedol), exchanges, overrides)
        for sedol in sorted(line_currencies)
        for currency in sorted(set(line_currencies[sedol]))
    ]
    frame = pd.DataFrame.from_records(records, columns=list(FOREIGN_SYMBOL_COLUMNS))
    for column in FOREIGN_SYMBOL_COLUMNS:
        frame[column] = frame[column].astype("string")
    return frame


def _mapping_digest(frame: pd.DataFrame) -> str:
    records = [
        {
            column: None if pd.isna(value) else str(value)
            for column, value in record.items()
        }
        for record in frame.to_dict(orient="records")
    ]
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_foreign_symbol_vintage(
    batch: OpenFigiMappingBatch,
    line_currencies: Mapping[str, Collection[str]],
    exchanges: ForeignExchangeConfig,
    overrides: ForeignSymbolOverrides,
    root: Path,
) -> Path:
    """Persist raw OpenFIGI batches as a write-once, SHA-256-verified vintage."""
    normalized_currencies = {
        normalize_sedol(sedol): sorted(set(currencies))
        for sedol, currencies in sorted(line_currencies.items())
    }
    mapping = build_symbol_mapping_frame(
        normalized_currencies, batch.requests, exchanges, overrides
    )
    files: dict[str, bytes] = {}
    requests: list[dict[str, object]] = []
    for position, request in enumerate(batch.requests):
        raw_path = None
        if request.raw_payload is not None:
            raw_path = f"raw/openfigi/batch-{position:04d}.json"
            files[raw_path] = request.raw_payload
        requests.append(
            {
                "sedols": list(request.sedols),
                "raw_path": raw_path,
                "http_status": request.http_status,
                "error_code": request.error_code,
                "detail": request.detail,
                "retry_count": request.retry_count,
            }
        )
    final = write_vintage_dir(
        root / f"foreign-symbols-{batch.batch_id}",
        files,
        {
            "format_version": FOREIGN_SYMBOL_VINTAGE_FORMAT_VERSION,
            "batch_id": batch.batch_id,
            "started_at": batch.started_at.isoformat(),
            "exchange_config_sha256": exchanges.sha256,
            "overrides_sha256": overrides.sha256,
            "line_currencies": normalized_currencies,
            "requests": requests,
            "mapping_row_count": len(mapping),
            "mapping_sha256": _mapping_digest(mapping),
        },
    )
    load_foreign_symbol_vintage(final, exchanges, overrides)
    return final


def write_foreign_symbol_resolution_vintage(
    base_path: Path,
    resolved_mappings: pd.DataFrame,
    search_payloads: Mapping[str, bytes],
    root: Path,
    *,
    search_statuses: Mapping[str, str] | None = None,
) -> Path:
    """Persist validated fallback selections beside their raw search responses."""
    manifest, files = read_vintage_dir(base_path, FOREIGN_SYMBOL_VINTAGE_FORMAT_VERSION)
    records = [
        {
            column: None if pd.isna(value) else str(value)
            for column, value in record.items()
        }
        for record in resolved_mappings.to_dict(orient="records")
    ]
    derived_path = "derived/resolved-mappings.json"
    files[derived_path] = json.dumps(
        records, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    statuses = dict(search_statuses or {})
    for query in search_payloads:
        statuses.setdefault(query, "success")
    search_requests: list[dict[str, str]] = []
    for query, status in sorted(statuses.items()):
        if (
            not isinstance(query, str)
            or not query
            or not isinstance(status, str)
            or status
            not in {
                "legacy",
                "malformed_result",
                "search_transport",
                "success",
            }
        ):
            raise VintageError("Yahoo search attempt status is invalid.")
        request = {"query": query, "status": status}
        payload = search_payloads.get(query)
        if payload is not None:
            raw_path = (
                f"raw/yahoo-search/{hashlib.sha256(query.encode()).hexdigest()}.json"
            )
            files[raw_path] = payload
            request["raw_path"] = raw_path
        elif status not in {"search_transport"}:
            raise VintageError("Yahoo search attempt is missing its response payload.")
        search_requests.append(request)
    created_at = datetime.now(UTC)
    resolution_manifest = dict(manifest)
    resolution_manifest.update(
        {
            "batch_id": created_at.strftime("%Y%m%dT%H%M%S%fZ"),
            "resolved_mapping_path": derived_path,
            "resolved_mapping_row_count": len(records),
            "resolved_mapping_sha256": _mapping_digest(resolved_mappings),
            "search_requests": search_requests,
        }
    )
    final = write_vintage_dir(
        root / f"foreign-symbols-resolved-{resolution_manifest['batch_id']}",
        files,
        resolution_manifest,
    )
    return final


def load_foreign_symbol_vintage(
    path: Path,
    exchanges: ForeignExchangeConfig,
    overrides: ForeignSymbolOverrides,
) -> ForeignSymbolVintage:
    """Verify a mapping vintage and re-derive mappings from every raw response.

    Args:
        path: Write-once foreign-symbol vintage directory.
        exchanges: The exact exchange configuration used for selection.
        overrides: The exact override configuration used for selection.

    Returns:
        Raw manifest and canonical mapping rows.

    Raises:
        VintageError: If files, manifests, configuration, or re-derived rows
            disagree.
    """
    manifest, payloads = read_vintage_dir(path, FOREIGN_SYMBOL_VINTAGE_FORMAT_VERSION)
    if manifest.get("exchange_config_sha256") != exchanges.sha256:
        raise VintageError("Foreign-symbol vintage uses a different exchange config.")
    if manifest.get("overrides_sha256") != overrides.sha256:
        raise VintageError("Foreign-symbol vintage uses different overrides.")
    line_currencies = manifest.get("line_currencies")
    request_records = manifest.get("requests")
    if not isinstance(line_currencies, dict) or not isinstance(request_records, list):
        raise VintageError("Foreign-symbol manifest is missing mapping inputs.")
    requests: list[OpenFigiBatch] = []
    for record_value in request_records:
        if not isinstance(record_value, dict):
            raise VintageError("Foreign-symbol request record is malformed.")
        sedols, raw_path = record_value.get("sedols"), record_value.get("raw_path")
        if not isinstance(sedols, list) or any(
            not isinstance(sedol, str) for sedol in sedols
        ):
            raise VintageError("Foreign-symbol request SEDOL list is malformed.")
        if raw_path is not None and not isinstance(raw_path, str):
            raise VintageError("Foreign-symbol response path is malformed.")
        try:
            http_status_value = record_value.get("http_status")
            if isinstance(http_status_value, bool):
                raise TypeError
            http_status = None if http_status_value is None else int(http_status_value)
            retry_value = record_value["retry_count"]
            if isinstance(retry_value, bool):
                raise TypeError
            retry_count = int(retry_value)
        except (KeyError, TypeError, ValueError) as error:
            raise VintageError("Foreign-symbol request status is malformed.") from error
        if retry_count < 0 or (
            http_status is not None and not 100 <= http_status <= 599
        ):
            raise VintageError("Foreign-symbol status or retry count is out of range.")
        if raw_path is not None and raw_path not in payloads:
            raise VintageError(
                "Foreign-symbol raw response is absent from the vintage."
            )
        if raw_path is None and http_status == 200:
            raise VintageError("Successful OpenFIGI response is missing its raw body.")
        requests.append(
            OpenFigiBatch(
                tuple(sedols),
                None if raw_path is None else payloads[raw_path],
                http_status,
                None
                if record_value.get("error_code") is None
                else str(record_value["error_code"]),
                None
                if record_value.get("detail") is None
                else str(record_value["detail"]),
                retry_count,
            )
        )
    typed_line_currencies: dict[str, list[str]] = {}
    for sedol, currencies in line_currencies.items():
        if (
            not isinstance(sedol, str)
            or not isinstance(currencies, list)
            or any(not isinstance(currency, str) for currency in currencies)
        ):
            raise VintageError("Foreign-symbol line currency map is malformed.")
        try:
            normalize_sedol(sedol)
        except ForeignSymbolError as error:
            raise VintageError(
                "Foreign-symbol manifest contains an invalid SEDOL."
            ) from error
        if any(
            _CURRENCY_PATTERN.fullmatch(currency) is None for currency in currencies
        ):
            raise VintageError("Foreign-symbol manifest contains an invalid currency.")
        typed_line_currencies[sedol] = currencies
    frame = build_symbol_mapping_frame(
        typed_line_currencies, requests, exchanges, overrides
    )
    if len(frame) != manifest.get("mapping_row_count") or _mapping_digest(
        frame
    ) != manifest.get("mapping_sha256"):
        raise VintageError("Foreign-symbol rows differ from the vintage manifest.")
    resolved_path = manifest.get("resolved_mapping_path")
    if resolved_path is not None:
        if not isinstance(resolved_path, str) or resolved_path not in payloads:
            raise VintageError("Resolved mapping file is absent from the vintage.")
        try:
            resolved_records = json.loads(payloads[resolved_path])
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise VintageError("Resolved mapping file is malformed.") from error
        if not isinstance(resolved_records, list) or any(
            not isinstance(record, dict) for record in resolved_records
        ):
            raise VintageError("Resolved mapping rows are malformed.")
        resolved = pd.DataFrame.from_records(resolved_records)
        required_columns = set(FOREIGN_SYMBOL_COLUMNS)
        if not required_columns.issubset(resolved.columns):
            raise VintageError("Resolved mappings have an incomplete schema.")
        for column in FOREIGN_SYMBOL_COLUMNS:
            resolved[column] = resolved[column].astype("string")
        if (
            len(resolved) != manifest.get("resolved_mapping_row_count")
            or _mapping_digest(resolved) != manifest.get("resolved_mapping_sha256")
            or set(zip(resolved["sedol"], resolved["currency"], strict=True))
            != set(zip(frame["sedol"], frame["currency"], strict=True))
        ):
            raise VintageError("Resolved mappings differ from the vintage manifest.")
        search_requests = manifest.get("search_requests")
        if not isinstance(search_requests, list):
            raise VintageError("Resolved mapping search requests are malformed.")
        searched_symbols: set[str] = set()
        for request in search_requests:
            if not isinstance(request, dict):
                raise VintageError("Resolved mapping search request is malformed.")
            query = request.get("query")
            if not isinstance(query, str) or not query:
                raise VintageError("Resolved mapping search query is malformed.")
            status = request.get("status", "legacy")
            if not isinstance(status, str) or status not in {
                "legacy",
                "malformed_result",
                "search_transport",
                "success",
            }:
                raise VintageError("Resolved mapping search status is malformed.")
            raw_path = request.get("raw_path")
            if raw_path is None and status == "search_transport":
                continue
            if not isinstance(raw_path, str) or raw_path not in payloads:
                raise VintageError("Resolved mapping search payload is missing.")
            expected_path = (
                f"raw/yahoo-search/{hashlib.sha256(query.encode()).hexdigest()}.json"
            )
            if raw_path != expected_path:
                raise VintageError("Resolved mapping search path does not match query.")
            if status in {"malformed_result", "search_transport"}:
                continue
            try:
                search_value = json.loads(payloads[raw_path])
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if status == "legacy":
                    continue
                raise VintageError(
                    "Resolved mapping search payload is malformed."
                ) from error
            if not isinstance(search_value, dict) or not isinstance(
                search_value.get("quotes"), list
            ):
                if status == "legacy":
                    continue
                raise VintageError("Successful Yahoo search payload is malformed.")
            searched_symbols.update(
                quote["symbol"]
                for quote in search_value["quotes"]
                if isinstance(quote, dict) and isinstance(quote.get("symbol"), str)
            )
        for record in resolved.to_dict(orient="records"):
            if (
                record.get("mapping_rule") == "yahoo_search"
                and record.get("yahoo_symbol") not in searched_symbols
            ):
                raise VintageError("Yahoo-search mapping is absent from raw results.")
        return ForeignSymbolVintage(path, manifest, resolved, tuple(requests))
    return ForeignSymbolVintage(path, manifest, frame, tuple(requests))
