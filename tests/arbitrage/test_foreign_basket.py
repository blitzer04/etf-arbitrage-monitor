"""Hand-calculated foreign basket valuation and boundary tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from etf_monitor.arbitrage.foreign_basket import (
    FOREIGN_BASKET_COLUMNS,
    _holdings_snapshots,
    build_foreign_identity_context,
    candidate_identity_check,
    foreign_basket_history,
    validate_identity_weight,
)
from etf_monitor.arbitrage.holdings_deduplication import (
    deduplicate_identical_as_of_frames,
)
from etf_monitor.holdings.acquire import holdings_rows_from_payload
from etf_monitor.holdings.foreign_prices import (
    FOREIGN_FX_COLUMNS,
    FOREIGN_PRICE_COLUMNS,
    ForeignSplitEvent,
    empty_foreign_price_frame,
)
from etf_monitor.holdings.foreign_symbols import (
    FOREIGN_SYMBOL_COLUMNS,
    OpenFigiJobResult,
    load_foreign_exchange_config,
    load_foreign_symbol_overrides,
    select_symbol_mapping,
)
from tests.fixtures.ssga_holdings import build_holdings_workbook


def test_holdings_store_frame_is_accepted_by_foreign_basket() -> None:
    payload = build_holdings_workbook(
        "FEZ",
        (("Test Security", "ABC", "000000001", "1234567", 100.0, "-", 10.125, "GBP"),),
    )
    frame = holdings_rows_from_payload(payload, "FEZ", datetime(2024, 7, 4, tzinfo=UTC))

    normalized = _holdings_snapshots([frame])

    assert normalized[0]["quantity_exact"].tolist() == ["10.125"]


def _mapping(currency: str, ticker: str, exch_code: str) -> pd.DataFrame:
    exchanges = load_foreign_exchange_config()
    record = select_symbol_mapping(
        "1234567",
        currency,
        OpenFigiJobResult("1234567", ((ticker, exch_code),), None, None),
        exchanges,
        load_foreign_symbol_overrides(),
    )
    return pd.DataFrame([record]).astype("string")


def _holdings(
    as_of: str,
    *,
    currency: str = "GBP",
    sedol: str = "1234567",
    weight: float = 100.0,
    quantity: str = "10",
    name: str = "Test Security",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": pd.array(["FEZ"], dtype="string"),
            "as_of": pd.to_datetime([as_of]).astype("datetime64[ns]"),
            "position": pd.Series([1], dtype="int64"),
            "name": pd.array([name], dtype="string"),
            "security_ticker": pd.array(["ABC"], dtype="string"),
            "sedol": pd.array([sedol], dtype="string"),
            "weight_pct": pd.Series([weight], dtype="float64"),
            "quantity_exact": pd.array([quantity], dtype="string"),
            "local_currency": pd.array([currency], dtype="string"),
            "layout": pd.array(["equity"], dtype="string"),
        }
    )


def _prices(
    symbol: str,
    currency: str,
    provider_currency: str,
    factor: float,
    timezone: str,
    calendar: str,
    dates: tuple[str, ...],
    close: float = 1234.0,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": pd.array([symbol] * len(dates), dtype="string"),
            "session_date": pd.to_datetime(dates).astype("datetime64[ns]"),
            "local_currency": pd.array([currency] * len(dates), dtype="string"),
            "provider_currency": pd.array(
                [provider_currency] * len(dates), dtype="string"
            ),
            "raw_close": pd.Series([close] * len(dates), dtype="float64"),
            "minor_unit_factor": pd.Series([factor] * len(dates), dtype="float64"),
            "exchange_timezone": pd.array([timezone] * len(dates), dtype="string"),
            "calendar": pd.array([calendar] * len(dates), dtype="string"),
        },
        columns=list(FOREIGN_PRICE_COLUMNS),
    )


def _fx(currency: str, dates: tuple[str, ...], rate: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "currency": pd.array([currency] * len(dates), dtype="string"),
            "date": pd.to_datetime(dates).astype("datetime64[ns]"),
            "symbol": pd.array([f"{currency}USD=X"] * len(dates), dtype="string"),
            "raw_close": pd.Series([rate] * len(dates), dtype="float64"),
            "financial_currency": pd.array([currency] * len(dates), dtype="string"),
            "quote_currency": pd.array(["USD"] * len(dates), dtype="string"),
            "usd_per_local": pd.Series([rate] * len(dates), dtype="float64"),
            "inverted": pd.Series([False] * len(dates), dtype="bool"),
        },
        columns=list(FOREIGN_FX_COLUMNS),
    )


def _nav(
    as_of: str, next_day: str, value: float, shares: tuple[int, int]
) -> pd.DataFrame:
    prior_day = "2024-07-02" if as_of == "2024-07-03" else as_of
    rows = [
        ("FEZ", prior_day, 1.0, shares[0] - 2, 1.0),
        ("FEZ", as_of, value / shares[0], shares[0], value),
        ("FEZ", next_day, value / shares[1], shares[1], value),
    ]
    frame = pd.DataFrame(
        rows,
        columns=("ticker", "date", "nav", "shares_outstanding", "total_net_assets"),
    )
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    frame["shares_outstanding"] = frame["shares_outstanding"].astype("Int64")
    return frame


def test_gbp_pence_cash_value_and_exact_so_use_hand_calculated_totals() -> None:
    holdings = _holdings("2024-07-03")
    mappings = _mapping("GBP", "ABC", "LN")
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03", "2024-07-05"),
    )
    fx = _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8)
    nav = _nav(
        "2024-07-03",
        "2024-07-05",
        98.72,
        (2**53 + 1, 2**53 + 3),
    )

    result = foreign_basket_history(
        [holdings],
        prices,
        fx,
        nav,
        mappings,
        (),
        load_foreign_exchange_config(),
    )

    assert result["basket_value_usd"].tolist() == pytest.approx([98.72, 98.72])
    assert result["gap_bps"].tolist() == pytest.approx([0.0, 0.0], abs=1e-8)
    assert result["so_change_vs_prior"].tolist() == [2, 2]
    assert result["so_change_vs_prior"].dtype == pd.Int64Dtype()
    assert result["priced_weight_pct"].tolist() == [100.0, 100.0]


def test_so_change_keeps_large_python_integer_next_to_missing_value() -> None:
    holdings = _holdings("2024-07-03")
    mappings = _mapping("GBP", "ABC", "LN")
    prices = empty_foreign_price_frame()
    fx = _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8)
    large_shares = 2**53 + 1
    nav = pd.DataFrame(
        {
            "ticker": pd.array(["FEZ", "FEZ", "FEZ"], dtype="string"),
            "date": pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-05"]),
            "nav": pd.Series([1.0, 1.0, 1.0], dtype="float64"),
            "shares_outstanding": pd.Series([0, large_shares, pd.NA], dtype="Int64"),
            "total_net_assets": pd.Series([1.0, 80.0, 80.0], dtype="float64"),
        }
    )

    result = foreign_basket_history(
        [holdings],
        prices,
        fx,
        nav,
        mappings,
        (),
        load_foreign_exchange_config(),
    )
    changes = result.set_index("alignment")["so_change_vs_prior"]

    assert int(changes.loc["same_session"]) == large_shares
    assert pd.isna(changes.loc["next_session"])
    assert result["so_change_vs_prior"].dtype == pd.Int64Dtype()


def test_empty_foreign_basket_history_keeps_canonical_schema() -> None:
    result = foreign_basket_history(
        [],
        empty_foreign_price_frame(),
        _fx("GBP", (), 0.8),
        _nav("2024-07-03", "2024-07-05", 80.0, (100, 100)),
        _mapping("GBP", "ABC", "LN"),
        (),
        load_foreign_exchange_config(),
    )

    assert result.empty
    assert tuple(result.columns) == FOREIGN_BASKET_COLUMNS
    assert result["so_change_vs_prior"].dtype == pd.Int64Dtype()


def test_cash_money_market_and_futures_use_their_defined_values() -> None:
    lines = [
        ("EURO CURRENCY", "EUR", 50.0, "100", "EUR"),
        ("SSI US GOV MONEY MARKET CLASS", "USD", 20.0, "20", "SSGXX"),
        ("US DOLLAR", "USD", 30.0, "10", "USD"),
        ("EURO STOXX 50 DEC26", "EUR", 0.0, "0", "VGZ6"),
    ]
    holding_rows: list[pd.DataFrame] = []
    for position, (name, currency, weight, quantity, ticker) in enumerate(
        lines, start=1
    ):
        row = _holdings(
            "2024-07-03",
            currency=currency,
            weight=weight,
            quantity=quantity,
            name=name,
        )
        row["position"] = position
        row["sedol"] = pd.Series([pd.NA], dtype="string")
        row["security_ticker"] = pd.Series([ticker], dtype="string")
        holding_rows.append(row)
    holdings = pd.concat(holding_rows, ignore_index=True)
    mappings = pd.DataFrame(columns=list(FOREIGN_SYMBOL_COLUMNS)).astype("string")

    result = foreign_basket_history(
        [holdings],
        empty_foreign_price_frame(),
        _fx("EUR", ("2024-07-03", "2024-07-05"), 1.08),
        _nav("2024-07-03", "2024-07-05", 138.0, (100, 100)),
        mappings,
        (),
        load_foreign_exchange_config(),
    )

    assert result["basket_value_usd"].tolist() == pytest.approx([138.0, 138.0])
    assert result["priced_weight_pct"].tolist() == [100.0, 100.0]
    assert result["unpriced_weight_pct"].tolist() == [0.0, 0.0]
    assert result["file_weight_sum_pct"].tolist() == [100.0, 100.0]


def test_priced_vs_file_weight_uses_only_priced_lines() -> None:
    holdings = _holdings(
        "2024-07-03",
        currency="EUR",
        weight=75.0,
        quantity="10",
    )
    prices = _prices(
        "ABC.AS",
        "EUR",
        "EUR",
        1.0,
        "Europe/Amsterdam",
        "XAMS",
        ("2024-07-03", "2024-07-05"),
        close=7.0,
    )
    result = foreign_basket_history(
        [holdings],
        prices,
        _fx("EUR", ("2024-07-03", "2024-07-05"), 1.0),
        _nav("2024-07-03", "2024-07-05", 100.0, (100, 100)),
        _mapping("EUR", "ABC", "NA"),
        (),
        load_foreign_exchange_config(),
    )

    assert result.loc[0, "priced_vs_file_weight_bps"] == pytest.approx(-500.0)
    assert pd.isna(result.loc[1, "priced_vs_file_weight_bps"])


def test_foreign_basket_drops_identical_duplicate_fund_as_of() -> None:
    holdings = _holdings("2024-07-03")
    duplicate = holdings.copy()
    holdings["retrieved_at"] = "2024-07-04T10:00:00+00:00"
    duplicate["retrieved_at"] = "2024-07-05T10:00:00+00:00"
    holdings["source"] = "first"
    duplicate["source"] = "second"
    normalized, dropped = deduplicate_identical_as_of_frames(
        [holdings, duplicate],
        [Path("kept"), Path("dropped")],
        ["2024-07-04T10:00:00+00:00", "2024-07-05T10:00:00+00:00"],
    )

    assert len(normalized) == 1
    assert dropped == [
        {
            "ticker": "FEZ",
            "as_of": "2024-07-03",
            "kept_vintage": "kept",
            "dropped_vintage": "dropped",
        }
    ]


def test_foreign_basket_rejects_differing_duplicate_fund_as_of() -> None:
    holdings = _holdings("2024-07-03")
    duplicate = holdings.copy()
    duplicate["quantity_exact"] = pd.array(["11"], dtype="string")

    with pytest.raises(ValueError, match="same as_of label"):
        foreign_basket_history(
            [holdings, duplicate],
            _prices(
                "ABC.L",
                "GBP",
                "GBp",
                0.01,
                "Europe/London",
                "XLON",
                ("2024-07-03", "2024-07-05"),
            ),
            _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8),
            _nav("2024-07-03", "2024-07-05", 98.72, (100, 100)),
            _mapping("GBP", "ABC", "LN"),
            (),
            load_foreign_exchange_config(),
        )


def test_foreign_basket_capture_guard_requires_post_close_vintage() -> None:
    holdings = _holdings("2024-07-03")
    arguments = (
        [holdings],
        _prices(
            "ABC.L",
            "GBP",
            "GBp",
            0.01,
            "Europe/London",
            "XLON",
            ("2024-07-03", "2024-07-05"),
        ),
        _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8),
        _nav("2024-07-03", "2024-07-05", 98.72, (100, 100)),
        _mapping("GBP", "ABC", "LN"),
        (),
        load_foreign_exchange_config(),
    )
    before_close = foreign_basket_history(
        *arguments,
        market_started_at="2024-07-03T15:59:59Z",
        require_market_capture=True,
    )
    after_close = foreign_basket_history(
        *arguments,
        market_started_at="2024-07-05T16:00:00Z",
        require_market_capture=True,
    )
    missing_started_at = foreign_basket_history(
        *arguments,
        require_market_capture=True,
    )

    assert set(before_close["status"]) == {"components_captured_before_close"}
    assert before_close["basket_value_usd"].isna().all()
    assert before_close["priced_vs_file_weight_bps"].isna().all()
    assert set(after_close["status"]) == {"ok"}
    assert set(missing_started_at["status"]) == {"components_captured_before_close"}


def test_foreign_capture_guard_uses_listing_exchange_close_on_us_half_day() -> None:
    holdings = _holdings("2026-11-25", currency="CAD")
    result = foreign_basket_history(
        [holdings],
        _prices(
            "ABC.TO",
            "CAD",
            "CAD",
            1.0,
            "America/Toronto",
            "XTSE",
            ("2026-11-25", "2026-11-27"),
        ),
        _fx("CAD", ("2026-11-25", "2026-11-27"), 0.8),
        _nav("2026-11-25", "2026-11-27", 98.72, (100, 100)).drop_duplicates(
            ["ticker", "date"], keep="last"
        ),
        _mapping("CAD", "ABC", "CN"),
        (),
        load_foreign_exchange_config(),
        market_started_at="2026-11-27T18:45:00Z",
        require_market_capture=True,
    )
    next_session = result.loc[result["alignment"].eq("next_session")].iloc[0]

    assert next_session["status"] == "components_captured_before_close"
    assert pd.isna(next_session["basket_value_usd"])


def test_foreign_capture_guard_waits_for_london_fx_bar_after_asian_close() -> None:
    holdings = _holdings("2024-07-03", currency="JPY")
    arguments = (
        [holdings],
        _prices(
            "ABC.T",
            "JPY",
            "JPY",
            1.0,
            "Asia/Tokyo",
            "XTKS",
            ("2024-07-03", "2024-07-05"),
        ),
        _fx("JPY", ("2024-07-03", "2024-07-05"), 0.0067),
        _nav("2024-07-03", "2024-07-05", 98.72, (100, 100)),
        _mapping("JPY", "ABC", "JT"),
        (),
        load_foreign_exchange_config(),
    )
    before_fx_bar_end = foreign_basket_history(
        *arguments,
        market_started_at="2024-07-05T14:30:00Z",
        require_market_capture=True,
    )
    at_fx_bar_cutoff = foreign_basket_history(
        *arguments,
        market_started_at="2024-07-05T15:30:00Z",
        require_market_capture=True,
    )
    rejected = before_fx_bar_end.loc[
        before_fx_bar_end["alignment"].eq("next_session")
    ].iloc[0]
    accepted = at_fx_bar_cutoff.loc[
        at_fx_bar_cutoff["alignment"].eq("next_session")
    ].iloc[0]

    assert rejected["status"] == "components_captured_before_close"
    assert pd.isna(rejected["basket_value_usd"])
    assert accepted["status"] == "ok"


@pytest.mark.parametrize(
    ("implied", "accepted"),
    [(75.0, True), (125.0, True), (74.99, False), (125.01, False)],
)
def test_identity_check_uses_inclusive_25_percent_boundary(
    implied: float, accepted: bool
) -> None:
    result, unchecked, ratio, reason = validate_identity_weight(100.0, implied)

    assert result is accepted
    assert unchecked is False
    assert ratio is not None
    assert (reason is None) is accepted


def test_identity_check_exempts_tiny_file_weights() -> None:
    accepted, unchecked, ratio, reason = validate_identity_weight(0.0009, None)

    assert accepted
    assert unchecked
    assert ratio is None
    assert reason is None


def test_candidate_identity_check_uses_same_session_prices_fx_and_tna() -> None:
    holdings = _holdings("2024-07-03", weight=100.0, quantity="10")
    nav = _nav("2024-07-03", "2024-07-05", 80.0, (100, 100))
    fx = _fx("GBP", ("2024-07-03",), 1.0)
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03",),
        close=1000.0,
    )

    result = candidate_identity_check(
        "1234567", "GBP", "ABC.L", [holdings], prices, fx, nav
    )
    indexed_result = candidate_identity_check(
        "1234567",
        "GBP",
        "ABC.L",
        [holdings],
        prices,
        fx,
        nav,
        identity_context=build_foreign_identity_context([holdings], fx, nav),
    )

    assert result.accepted
    assert not result.identity_unchecked
    assert result.ratio == pytest.approx(1.25)
    assert indexed_result == result


def test_candidate_identity_check_applies_later_split_factor() -> None:
    holdings = _holdings("2024-07-03", weight=100.0, quantity="10")
    nav = _nav("2024-07-03", "2024-07-05", 80.0, (100, 100))
    fx = _fx("GBP", ("2024-07-03",), 1.0)
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03",),
        close=500.0,
    )
    split_events = (ForeignSplitEvent("ABC.L", date(2024, 7, 4), 2, 1),)

    result = candidate_identity_check(
        "1234567",
        "GBP",
        "ABC.L",
        [holdings],
        prices,
        fx,
        nav,
        split_events=split_events,
    )

    assert result.accepted
    assert result.ratio == pytest.approx(1.25)


def test_candidate_identity_check_uses_available_observations_when_one_is_missing() -> (
    None
):
    first = _holdings("2024-07-03", weight=100.0, quantity="10")
    second = _holdings("2024-07-05", weight=100.0, quantity="10")
    nav = _nav("2024-07-03", "2024-07-05", 80.0, (100, 100))
    fx = _fx("GBP", ("2024-07-03", "2024-07-05"), 1.0)
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03",),
        close=1000.0,
    )

    result = candidate_identity_check(
        "1234567", "GBP", "ABC.L", [first, second], prices, fx, nav
    )

    assert result.accepted
    assert not result.identity_unchecked
    assert result.reason is None
    assert result.ratio == pytest.approx(1.25)
    assert result.observations[1]["implied_weight"] is None


def test_candidate_identity_check_rejects_mismatch_with_other_date_missing() -> None:
    first = _holdings("2024-07-03", weight=100.0, quantity="10")
    second = _holdings("2024-07-05", weight=100.0, quantity="10")
    nav = _nav("2024-07-03", "2024-07-05", 80.0, (100, 100))
    fx = _fx("GBP", ("2024-07-03", "2024-07-05"), 1.0)
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03",),
        close=2000.0,
    )

    result = candidate_identity_check(
        "1234567", "GBP", "ABC.L", [first, second], prices, fx, nav
    )

    assert not result.accepted
    assert result.reason == "identity_mismatch"
    assert result.observations[1]["implied_weight"] is None


def test_candidate_identity_check_rejects_when_no_observation_is_available() -> None:
    holdings = _holdings("2024-07-03", weight=100.0, quantity="10")
    nav = _nav("2024-07-03", "2024-07-05", 80.0, (100, 100))
    fx = _fx("GBP", ("2024-07-03",), 1.0)

    result = candidate_identity_check(
        "1234567",
        "GBP",
        "ABC.L",
        [holdings],
        empty_foreign_price_frame(),
        fx,
        nav,
    )

    assert not result.accepted
    assert result.reason == "identity_unavailable"


def test_unmapped_line_is_reported_as_unpriced_weight() -> None:
    first = _holdings("2024-07-03", weight=75.0)
    second = _holdings(
        "2024-07-03",
        currency="EUR",
        sedol="2345678",
        weight=25.0,
        quantity="1",
        name="Unmapped security",
    )
    second["position"] = 2
    holdings = pd.concat([first, second], ignore_index=True)
    mappings = pd.concat(
        [
            _mapping("GBP", "ABC", "LN"),
            pd.DataFrame(
                [
                    select_symbol_mapping(
                        "2345678",
                        "EUR",
                        None,
                        load_foreign_exchange_config(),
                        load_foreign_symbol_overrides(),
                    )
                ]
            ).astype("string"),
        ],
        ignore_index=True,
    )
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-03", "2024-07-05"),
    )
    fx = pd.concat(
        [
            _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8),
            _fx("EUR", ("2024-07-03", "2024-07-05"), 1.08),
        ],
        ignore_index=True,
    )
    nav = _nav("2024-07-03", "2024-07-05", 74.04, (100, 100))

    result = foreign_basket_history(
        [holdings],
        prices,
        fx,
        nav,
        mappings,
        (),
        load_foreign_exchange_config(),
    )

    assert result["unpriced_weight_pct"].tolist() == [25.0, 25.0]
    assert result["status"].tolist() == ["partial_unpriced", "partial_unpriced"]
    assert (
        json.loads(result.iloc[0]["unmapped_lines"])[0]["name"] == "Unmapped security"
    )


def test_missing_sedol_with_known_currency_is_not_mislabeled_as_currency() -> None:
    holdings = _holdings("2024-07-03")
    holdings["sedol"] = pd.Series([pd.NA], dtype="string")
    holdings["security_ticker"] = pd.Series([pd.NA], dtype="string")
    result = foreign_basket_history(
        [holdings],
        empty_foreign_price_frame(),
        _fx("GBP", ("2024-07-03", "2024-07-05"), 0.8),
        _nav("2024-07-03", "2024-07-05", 80.0, (100, 100)),
        _mapping("GBP", "ABC", "LN"),
        (),
        load_foreign_exchange_config(),
    )

    reasons = [
        entry["reason"] for entry in json.loads(result.iloc[0]["unmapped_lines"])
    ]

    assert reasons == ["missing_sedol"]


def test_foreign_holiday_carries_only_within_three_exchange_sessions() -> None:
    exchanges = load_foreign_exchange_config()
    mappings = _mapping("EUR", "AAA", "NA")
    fx = _fx("EUR", ("2024-04-30", "2024-05-01"), 1.08)
    carry_result = foreign_basket_history(
        [_holdings("2024-04-30", currency="EUR")],
        _prices(
            "AAA.AS",
            "EUR",
            "EUR",
            1.0,
            "Europe/Amsterdam",
            "XAMS",
            ("2024-04-30",),
            close=10.0,
        ),
        fx,
        pd.DataFrame(
            [
                ("FEZ", "2024-04-30", 1.08, 100, 108.0),
                ("FEZ", "2024-05-01", 1.08, 100, 108.0),
            ],
            columns=("ticker", "date", "nav", "shares_outstanding", "total_net_assets"),
        )
        .assign(date=lambda frame: pd.to_datetime(frame["date"]))
        .astype({"shares_outstanding": "Int64"}),
        mappings,
        (),
        exchanges,
    )
    stale_result = foreign_basket_history(
        [_holdings("2024-12-24", currency="EUR")],
        _prices(
            "AAA.AS",
            "EUR",
            "EUR",
            1.0,
            "Europe/Amsterdam",
            "XAMS",
            ("2024-12-19",),
            close=10.0,
        ),
        _fx("EUR", ("2024-12-24", "2024-12-26"), 1.08),
        pd.DataFrame(
            [
                ("FEZ", "2024-12-24", 1.08, 100, 108.0),
                ("FEZ", "2024-12-26", 1.08, 100, 108.0),
            ],
            columns=("ticker", "date", "nav", "shares_outstanding", "total_net_assets"),
        )
        .assign(date=lambda frame: pd.to_datetime(frame["date"]))
        .astype({"shares_outstanding": "Int64"}),
        mappings,
        (),
        exchanges,
    )
    open_missing_result = foreign_basket_history(
        [_holdings("2024-07-03", currency="EUR")],
        _prices(
            "AAA.AS",
            "EUR",
            "EUR",
            1.0,
            "Europe/Amsterdam",
            "XAMS",
            ("2024-07-02",),
            close=10.0,
        ),
        _fx("EUR", ("2024-07-03", "2024-07-05"), 1.08),
        _nav("2024-07-03", "2024-07-05", 108.0, (100, 100)),
        mappings,
        (),
        exchanges,
    )

    assert carry_result.iloc[1]["carried_weight_pct"] == 100.0
    assert carry_result.iloc[1]["status"] == "ok_with_carry"
    assert stale_result.iloc[1]["unpriced_weight_pct"] == 100.0
    assert "stale_component_price" in stale_result.iloc[1]["unmapped_lines"]
    assert open_missing_result.iloc[0]["unpriced_weight_pct"] == 100.0
    assert "missing_component_price" in open_missing_result.iloc[0]["unmapped_lines"]


def test_missing_fx_makes_basket_missing_without_fill() -> None:
    result = foreign_basket_history(
        [_holdings("2024-07-03")],
        _prices(
            "ABC.L",
            "GBP",
            "GBp",
            0.01,
            "Europe/London",
            "XLON",
            ("2024-07-03",),
        ),
        _fx("GBP", ("2024-07-02",), 0.8),
        _nav("2024-07-03", "2024-07-05", 98.72, (100, 100)),
        _mapping("GBP", "ABC", "LN"),
        (),
        load_foreign_exchange_config(),
    )

    assert result.iloc[0]["status"] == "missing_fx"
    assert pd.isna(result.iloc[0]["basket_value_usd"])
    assert pd.isna(result.iloc[0]["gap_bps"])


def test_pyarrow_nullable_inputs_and_reversed_snapshots_are_stable(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pyarrow")
    first = _holdings("2024-07-02")
    second = _holdings("2024-07-03")
    first["quantity_exact"] = first["quantity_exact"].astype("string[pyarrow]")
    second["quantity_exact"] = second["quantity_exact"].astype("string[pyarrow]")
    nav = pd.DataFrame(
        [
            ("FEZ", "2024-07-01", 1.0, 2**53 - 1, 1.0),
            ("FEZ", "2024-07-02", 1.0, 2**53 + 1, 1.0),
            ("FEZ", "2024-07-03", 1.0, 2**53 + 3, 1.0),
            ("FEZ", "2024-07-05", 1.0, 2**53 + 5, 1.0),
        ],
        columns=("ticker", "date", "nav", "shares_outstanding", "total_net_assets"),
    )
    nav["date"] = pd.to_datetime(nav["date"]).astype("datetime64[ns]")
    nav["shares_outstanding"] = nav["shares_outstanding"].astype("int64[pyarrow]")
    nav_path = tmp_path / "nav.parquet"
    nav.to_parquet(nav_path, index=False)
    nav = pd.read_parquet(nav_path)
    assert nav["shares_outstanding"].iloc[1] == 2**53 + 1
    prices = _prices(
        "ABC.L",
        "GBP",
        "GBp",
        0.01,
        "Europe/London",
        "XLON",
        ("2024-07-02", "2024-07-03", "2024-07-05"),
    )
    fx = _fx("GBP", ("2024-07-02", "2024-07-03", "2024-07-05"), 0.8)
    arguments = (
        prices,
        fx,
        nav,
        _mapping("GBP", "ABC", "LN"),
        (),
        load_foreign_exchange_config(),
    )

    forward = foreign_basket_history([first, second], *arguments)
    reversed_order = foreign_basket_history([second, first], *arguments)

    pd.testing.assert_frame_equal(forward, reversed_order)
