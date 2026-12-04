"""Minimal urllib transports for Yahoo charts and issuer NAV-history files."""

from __future__ import annotations

from typing import Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ChartTransport(Protocol):
    """Fetch raw chart bytes for one provider symbol and date interval."""

    def fetch(self, symbol: str, period1: int, period2: int) -> bytes:
        """Return the exact response body for one chart request."""
        ...


class IntervalChartTransport(Protocol):
    """Fetch Yahoo chart bytes using a supported chart interval."""

    def fetch_interval(
        self, symbol: str, period1: int, period2: int, interval: str
    ) -> bytes:
        """Return the exact response body for one interval request."""
        ...


class OpenFigiTransport(Protocol):
    """Submit one OpenFIGI mapping request and return its HTTP response."""

    def post(self, payload: bytes) -> tuple[int, dict[str, str], bytes]:
        """Return status, response headers, and exact body bytes."""
        ...


class YahooSearchTransport(Protocol):
    """Fetch raw Yahoo finance-search response bytes for one query."""

    def search(self, query: str) -> bytes:
        """Return the exact search response body."""
        ...


class ProviderTransportError(RuntimeError):
    """Indicate that an HTTP chart request did not return a valid response."""


class UrllibOpenFigiTransport:
    """Submit unauthenticated OpenFIGI mapping jobs with stdlib urllib."""

    _URL = "https://api.openfigi.com/v3/mapping"
    _TIMEOUT_SECONDS = 30

    def __init__(self) -> None:
        """Create a stateless transport without opening a connection."""

    def post(self, payload: bytes) -> tuple[int, dict[str, str], bytes]:
        """Make one POST request and retain non-200 response bodies.

        Args:
            payload: Strict JSON list of OpenFIGI mapping jobs.

        Returns:
            HTTP status, normalized response headers, and exact response bytes.

        Raises:
            ProviderTransportError: If the request cannot reach the service.
        """
        request = Request(
            self._URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self._TIMEOUT_SECONDS) as response:
                return (
                    response.status,
                    {key.lower(): value for key, value in response.headers.items()},
                    response.read(),
                )
        except HTTPError as error:
            return (
                error.code,
                {key.lower(): value for key, value in error.headers.items()},
                error.read(),
            )
        except (URLError, OSError, TimeoutError) as error:
            raise ProviderTransportError(
                f"OpenFIGI mapping request failed: {error}"
            ) from error


class UrllibChartTransport:
    """Fetch Yahoo chart responses with stdlib urllib and no retry policy."""

    _BASE_URL = "https://query2.finance.yahoo.com/v8/finance/chart/"
    # Observed 2026-10-19: the full Chrome user-agent string receives HTTP 429
    # while the minimal token receives 200 for the same request.
    _USER_AGENT = "Mozilla/5.0"
    _TIMEOUT_SECONDS = 30

    def __init__(self) -> None:
        """Create a stateless HTTP transport without opening a connection."""

    def fetch(self, symbol: str, period1: int, period2: int) -> bytes:
        """Fetch the standard daily chart used by the U.S. price pipeline."""
        return self.fetch_interval(symbol, period1, period2, "1d")

    def fetch_interval(
        self, symbol: str, period1: int, period2: int, interval: str
    ) -> bytes:
        """Make one GET request and return its response body.

        Args:
            symbol: Exact Yahoo ticker or FX pair requested.
            period1: Inclusive epoch-second request start.
            period2: Exclusive epoch-second request end.
            interval: Yahoo chart interval, such as ``1d`` or ``1h``.

        Returns:
            Raw response bytes without decoding or transformation.

        Raises:
            ProviderTransportError: If the request fails or returns non-200.
        """
        if interval not in {"1d", "1h"}:
            raise ValueError("interval must be '1d' or '1h'.")
        parameters = urlencode(
            {
                "interval": interval,
                "includeAdjustedClose": "true",
                "events": "div|split",
                "period1": period1,
                "period2": period2,
            }
        )
        request = Request(
            f"{self._BASE_URL}{symbol}?{parameters}",
            headers={"User-Agent": self._USER_AGENT},
            method="GET",
        )
        try:
            with urlopen(request, timeout=self._TIMEOUT_SECONDS) as response:
                status = response.status
                body = response.read()
        except HTTPError as error:
            raise ProviderTransportError(
                f"Yahoo chart request for {symbol} returned HTTP {error.code}."
            ) from error
        except (URLError, OSError, TimeoutError) as error:
            raise ProviderTransportError(
                f"Yahoo chart request for {symbol} failed: {error}"
            ) from error
        if status != 200:
            raise ProviderTransportError(
                f"Yahoo chart request for {symbol} returned HTTP {status}."
            )
        return cast(bytes, body)


class UrllibYahooSearchTransport:
    """Fetch Yahoo search results with the project User-Agent convention."""

    _URL = "https://query2.finance.yahoo.com/v1/finance/search"
    _USER_AGENT = "Mozilla/5.0"
    _TIMEOUT_SECONDS = 30

    def search(self, query: str) -> bytes:
        """Request up to ten Yahoo quote matches without collecting news.

        Args:
            query: SSGA holding name or its truncated search form.

        Returns:
            Exact response bytes.

        Raises:
            ProviderTransportError: If Yahoo search is unavailable.
        """
        parameters = urlencode({"q": query, "quotesCount": 10, "newsCount": 0})
        request = Request(
            f"{self._URL}?{parameters}",
            headers={"User-Agent": self._USER_AGENT},
            method="GET",
        )
        try:
            with urlopen(request, timeout=self._TIMEOUT_SECONDS) as response:
                status = response.status
                body = response.read()
        except HTTPError as error:
            raise ProviderTransportError(
                f"Yahoo search for {query!r} returned HTTP {error.code}."
            ) from error
        except (URLError, OSError, TimeoutError) as error:
            raise ProviderTransportError(
                f"Yahoo search for {query!r} failed: {error}"
            ) from error
        if status != 200:
            raise ProviderTransportError(
                f"Yahoo search for {query!r} returned HTTP {status}."
            )
        return cast(bytes, body)


class IssuerFileTransport(Protocol):
    """Fetch one issuer-published file for one ETF ticker."""

    def fetch(self, ticker: str) -> bytes:
        """Return the exact response body for one issuer file request."""
        ...


class UrllibSsgaNavHistoryTransport:
    """Fetch SSGA daily NAV-history workbooks with stdlib urllib, no retries."""

    _URL_TEMPLATE = (
        "https://www.ssga.com/us/en/intermediary/library-content/products/"
        "fund-data/etfs/us/navhist-us-en-{ticker}.xlsx"
    )
    # Observed 2026-11-03: the URL answers HTTP 301 to a canonical
    # library-content path; urllib follows the redirect. The same minimal
    # user-agent token used for Yahoo received HTTP 200.
    _USER_AGENT = "Mozilla/5.0"
    _TIMEOUT_SECONDS = 60
    _LABEL = "NAV-history"

    def __init__(self) -> None:
        """Create a stateless HTTP transport without opening a connection."""

    def fetch(self, ticker: str) -> bytes:
        """Make one GET request and return the workbook bytes unchanged.

        Args:
            ticker: Exact ETF ticker requested; SSGA paths use lower case.

        Returns:
            Raw response bytes without decoding or transformation.

        Raises:
            ProviderTransportError: If the request fails or returns non-200.
        """
        request = Request(
            self._URL_TEMPLATE.format(ticker=ticker.lower()),
            headers={"User-Agent": self._USER_AGENT},
            method="GET",
        )
        try:
            with urlopen(request, timeout=self._TIMEOUT_SECONDS) as response:
                status = response.status
                body = response.read()
        except HTTPError as error:
            raise ProviderTransportError(
                f"SSGA {self._LABEL} request for {ticker} returned HTTP {error.code}."
            ) from error
        except (URLError, OSError, TimeoutError) as error:
            raise ProviderTransportError(
                f"SSGA {self._LABEL} request for {ticker} failed: {error}"
            ) from error
        if status != 200:
            raise ProviderTransportError(
                f"SSGA {self._LABEL} request for {ticker} returned HTTP {status}."
            )
        return cast(bytes, body)


class UrllibSsgaHoldingsTransport(UrllibSsgaNavHistoryTransport):
    """Fetch SSGA daily holdings workbooks (latest snapshot only), no retries."""

    # Observed 2026-11-03: same redirect and user-agent behavior as the
    # NAV-history files; the response is the latest published snapshot.
    _URL_TEMPLATE = (
        "https://www.ssga.com/us/en/intermediary/library-content/products/"
        "fund-data/etfs/us/holdings-daily-us-en-{ticker}.xlsx"
    )
    _LABEL = "holdings"
