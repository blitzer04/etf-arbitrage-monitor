"""Offline Yahoo foreign close, London-fix, and immutable-vintage tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from etf_monitor.holdings import foreign_prices
from etf_monitor.holdings.foreign_prices import (
    ForeignMarketBatch,
    ForeignPriceError,
    fetch_foreign_market_data,
    load_foreign_market_vintage,
    parse_foreign_component_payload,
    parse_london_fix_payload,
    write_foreign_market_vintage,
)
from etf_monitor.holdings.foreign_symbols import (
    OpenFigiJobResult,
    load_foreign_exchange_config,
    load_foreign_symbol_overrides,
    select_symbol_mapping,
)
from tests.fixtures.foreign_chart import foreign_chart

NOW = datetime(2024, 7, 5, 12, tzinfo=UTC)


def _instant(day: date, hour: int, timezone: str) -> datetime:
    return datetime.combine(
        day, datetime.min.time(), tzinfo=ZoneInfo(timezone)
    ).replace(hour=hour)


def test_component_gbp_price_uses_gbp_conversion_and_validates_meta() -> None:
    raw = foreign_chart(
        "XYZ.L",
        ((_instant(date(2024, 7, 3), 9, "Europe/London"), 1234.0),),
        currency="GBp",
        timezone="Europe/London",
    )

    parsed = parse_foreign_component_payload(
        raw,
        "XYZ.L",
        "GBP",
        date(2024, 7, 1),
        date(2024, 7, 5),
        "Europe/London",
        "XLON",
    )

    assert parsed.frame.iloc[0]["raw_close"] == 1234.0
    assert parsed.frame.iloc[0]["minor_unit_factor"] == 0.01


def test_component_accepts_timezone_alias_with_identical_offsets() -> None:
    raw = foreign_chart(
        "AAA.VI",
        ((_instant(date(2024, 7, 3), 9, "Europe/Amsterdam"), 10.0),),
        currency="EUR",
        timezone="Europe/Amsterdam",
    )

    parsed = parse_foreign_component_payload(
        raw,
        "AAA.VI",
        "EUR",
        date(2024, 7, 1),
        date(2024, 7, 5),
        "Europe/Vienna",
        "XWBO",
    )

    assert parsed.frame.iloc[0]["session_date"] == pd.Timestamp("2024-07-03")
    assert parsed.frame.iloc[0]["exchange_timezone"] == "Europe/Vienna"


def test_component_rejects_non_equivalent_provider_timezone() -> None:
    raw = foreign_chart(
        "AAA.VI",
        ((_instant(date(2024, 7, 3), 9, "Europe/London"), 10.0),),
        currency="EUR",
        timezone="Europe/London",
    )

    with pytest.raises(ForeignPriceError) as error:
        parse_foreign_component_payload(
            raw,
            "AAA.VI",
            "EUR",
            date(2024, 7, 1),
            date(2024, 7, 5),
            "Europe/Vienna",
            "XWBO",
        )
    assert error.value.reason_code == "unexpected_timezone"


@pytest.mark.parametrize(
    ("symbol", "local_currency", "provider_symbol", "provider_currency", "reason"),
    [
        ("XYZ.L", "GBP", "OTHER.L", "GBp", "provider_symbol_mismatch"),
        ("XYZ.L", "GBP", "XYZ.L", "EUR", "currency_mismatch"),
    ],
)
def test_component_symbol_and_currency_mismatches_are_rejected(
    symbol: str,
    local_currency: str,
    provider_symbol: str,
    provider_currency: str,
    reason: str,
) -> None:
    raw = foreign_chart(
        provider_symbol,
        ((_instant(date(2024, 7, 3), 9, "Europe/London"), 100.0),),
        currency=provider_currency,
        timezone="Europe/London",
    )

    with pytest.raises(ForeignPriceError) as error:
        parse_foreign_component_payload(
            raw,
            symbol,
            local_currency,
            date(2024, 7, 1),
            date(2024, 7, 5),
            "Europe/London",
            "XLON",
        )
    assert error.value.reason_code == reason


def test_component_collapses_only_an_identical_regular_market_quote() -> None:
    session = date(2024, 7, 3)
    close_time = datetime(2024, 7, 3, 16, 40, tzinfo=ZoneInfo("Europe/London"))
    raw = foreign_chart(
        "XYZ.L",
        (
            (_instant(session, 9, "Europe/London"), 100.0),
            (close_time, 100.0),
        ),
        currency="GBP",
        timezone="Europe/London",
        regular_market_time=int(close_time.timestamp()),
    )

    parsed = parse_foreign_component_payload(
        raw,
        "XYZ.L",
        "GBP",
        date(2024, 7, 1),
        date(2024, 7, 5),
        "Europe/London",
        "XLON",
    )

    assert parsed.frame["session_date"].dt.date.tolist() == [session]
    assert parsed.frame["raw_close"].tolist() == [100.0]

    conflicting = foreign_chart(
        "XYZ.L",
        (
            (_instant(session, 9, "Europe/London"), 100.0),
            (close_time, 101.0),
        ),
        currency="GBP",
        timezone="Europe/London",
        regular_market_time=int(close_time.timestamp()),
    )
    with pytest.raises(ForeignPriceError) as error:
        parse_foreign_component_payload(
            conflicting,
            "XYZ.L",
            "GBP",
            date(2024, 7, 1),
            date(2024, 7, 5),
            "Europe/London",
            "XLON",
        )
    assert error.value.reason_code == "duplicate_session"


def test_fx_inversion_and_london_1500_bar_across_dst() -> None:
    raw = foreign_chart(
        "JPYUSD=X",
        (
            (datetime(2024, 3, 29, 14, tzinfo=UTC), 149.0),
            (datetime(2024, 3, 29, 15, tzinfo=UTC), 150.0),
            (datetime(2024, 4, 2, 14, tzinfo=UTC), 151.0),
            (datetime(2024, 4, 2, 15, tzinfo=UTC), 152.0),
        ),
        currency="JPY",
        financial_currency="USD",
    )

    frame = parse_london_fix_payload(
        raw, "JPYUSD=X", "JPY", date(2024, 3, 29), date(2024, 4, 3)
    )

    assert frame["date"].dt.date.tolist() == [date(2024, 3, 29), date(2024, 4, 2)]
    assert frame["raw_close"].tolist() == [150.0, 151.0]
    assert frame["inverted"].tolist() == [True, True]
    assert frame["usd_per_local"].iloc[0] == pytest.approx(1 / 150)


def test_fx_symbol_and_quote_currency_establish_direction_when_base_is_omitted() -> (
    None
):
    raw = foreign_chart(
        "EURUSD=X",
        ((datetime(2024, 7, 3, 14, tzinfo=UTC), 1.08),),
        currency="USD",
    )

    frame = parse_london_fix_payload(
        raw, "EURUSD=X", "EUR", date(2024, 7, 3), date(2024, 7, 4)
    )

    assert frame["financial_currency"].tolist() == ["EUR"]
    assert frame["quote_currency"].tolist() == ["USD"]
    assert frame["inverted"].tolist() == [False]
    assert frame["usd_per_local"].tolist() == [1.08]


def test_fx_reverse_symbol_and_quote_currency_establish_inversion() -> None:
    raw = foreign_chart(
        "USDEUR=X",
        ((datetime(2024, 7, 3, 14, tzinfo=UTC), 1 / 1.08),),
        currency="EUR",
    )

    frame = parse_london_fix_payload(
        raw, "USDEUR=X", "EUR", date(2024, 7, 3), date(2024, 7, 4)
    )

    assert frame["financial_currency"].tolist() == ["USD"]
    assert frame["quote_currency"].tolist() == ["EUR"]
    assert frame["inverted"].tolist() == [True]
    assert frame["usd_per_local"].iloc[0] == pytest.approx(1.08)


def test_fx_quote_currency_mismatch_is_rejected_when_base_is_omitted() -> None:
    raw = foreign_chart(
        "EURUSD=X",
        ((datetime(2024, 7, 3, 14, tzinfo=UTC), 1.08),),
        currency="CAD",
    )

    with pytest.raises(ForeignPriceError) as error:
        parse_london_fix_payload(
            raw, "EURUSD=X", "EUR", date(2024, 7, 3), date(2024, 7, 4)
        )
    assert error.value.reason_code == "fx_currency_mismatch"


def test_market_vintage_round_trip_keeps_prices_fx_and_events(tmp_path: Path) -> None:
    exchanges = load_foreign_exchange_config()
    mapping = select_symbol_mapping(
        "1234567",
        "EUR",
        OpenFigiJobResult("1234567", (("AAA", "NA"),), None, None),
        exchanges,
        load_foreign_symbol_overrides(),
    )
    mappings = pd.DataFrame([mapping]).astype("string")
    event_epoch = int(_instant(date(2024, 7, 3), 9, "Europe/Amsterdam").timestamp())
    component = foreign_chart(
        "AAA.AS",
        ((_instant(date(2024, 7, 3), 9, "Europe/Amsterdam"), 10.0),),
        currency="EUR",
        timezone="Europe/Amsterdam",
        events={
            "splits": {
                "2024-07-03": {
                    "date": event_epoch,
                    "numerator": 2,
                    "denominator": 1,
                }
            }
        },
    )
    fx = foreign_chart(
        "EURUSD=X",
        ((datetime(2024, 7, 3, 14, tzinfo=UTC), 1.08),),
        currency="USD",
        financial_currency="EUR",
    )

    class FakeTransport:
        payloads = {"AAA.AS": component, "EURUSD=X": fx}

        def fetch_interval(
            self, symbol: str, period1: int, period2: int, interval: str
        ) -> bytes:
            assert interval == ("1d" if symbol == "AAA.AS" else "1h")
            return self.payloads[symbol]

    batch = fetch_foreign_market_data(
        mappings,
        {"EUR", "USD"},
        date(2024, 7, 1),
        date(2024, 7, 5),
        FakeTransport(),
        exchanges,
        clock=lambda: NOW,
    )
    path = write_foreign_market_vintage(batch, tmp_path, exchanges)
    loaded = load_foreign_market_vintage(path, exchanges)

    pd.testing.assert_frame_equal(loaded.prices, batch.prices)
    pd.testing.assert_frame_equal(loaded.fx, batch.fx)
    assert loaded.splits == batch.splits
    assert loaded.splits[0].numerator == 2


def test_foreign_market_vintage_records_source_started_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_at = datetime(2024, 7, 5, 14, 30, tzinfo=UTC)
    exchanges = load_foreign_exchange_config()
    batch = ForeignMarketBatch(
        batch_id="source-capture",
        started_at=started_at,
        start=date(2024, 7, 5),
        end_exclusive=date(2024, 7, 8),
        exchange_config_sha256=exchanges.sha256,
        statuses=(),
        prices=pd.DataFrame(),
        fx=pd.DataFrame(),
        splits=(),
        dividends=(),
        raw_payloads={"raw/cached.json": b"cached chart payload"},
        source_started_at=started_at.isoformat(),
    )
    monkeypatch.setattr(
        foreign_prices, "load_foreign_market_vintage", lambda *_args: None
    )

    path = write_foreign_market_vintage(batch, tmp_path, exchanges)

    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["source_started_at"] == started_at.isoformat()
