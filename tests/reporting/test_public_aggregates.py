"""Tests for the strict public aggregate export."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd
import pytest

from etf_monitor.reporting.public_aggregates import (
    PublicAggregateSchemaError,
    build_public_aggregates,
    suppressed_cell_count,
    validate_public_aggregates,
    write_public_aggregates,
)

_PART_B_VALUES = (
    ("FEZ", 353, "2025-06-17", "2026-12-01", 49.95, 30.19, 0.143),
    ("GII", 353, "2025-06-17", "2026-12-01", 21.06, 16.60, -0.010),
    ("GNR", 353, "2025-06-17", "2026-12-01", 23.48, 25.72, -0.010),
    ("SPDW", 354, "2025-06-16", "2026-12-01", 53.04, 30.59, 0.187),
)


class _FixtureInputs(TypedDict):
    arbitrage_band: pd.DataFrame
    arbitrage_response: pd.DataFrame
    core_band: pd.DataFrame
    core_response: pd.DataFrame
    event_study: pd.DataFrame
    pre_post: pd.DataFrame
    basket_history: pd.DataFrame
    basket_summary: dict[str, object]
    fair_value_summary: dict[str, object]
    ap_pnl_summary: pd.DataFrame
    nav: pd.DataFrame
    asset_classes: dict[str, str]
    generated_at: datetime


def _fixture_inputs() -> _FixtureInputs:
    dates = pd.bdate_range("2025-01-02", periods=20)
    rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    for ticker, count, side, premium, positive_outcomes, stale_nav in (
        ("T19", 19, "premium", 20.05, 10, True),
        ("T20P", 20, "premium", 20.05, 12, False),
        ("T20I", 20, "inside", 5.05, 8, False),
    ):
        for index, stamp in enumerate(dates[:count]):
            rows.append(
                {
                    "ticker": ticker,
                    "date": stamp,
                    "premium_discount_bps": premium,
                    "side": side,
                    "stale_nav": stale_nav,
                    "status": "ok",
                }
            )
            response_rows.append(
                {
                    "ticker": ticker,
                    "date": stamp,
                    "side": side,
                    "stale_nav": stale_nav,
                    "forward_rel_change": (
                        0.01 if index < positive_outcomes else -0.01
                    ),
                }
            )

    arbitrage_tickers = {"T19", "T20P"}
    arbitrage_band = pd.DataFrame(
        [row for row in rows if row["ticker"] in arbitrage_tickers]
    )
    arbitrage_response = pd.DataFrame(
        [row for row in response_rows if row["ticker"] in arbitrage_tickers]
    )
    core_band = pd.DataFrame([row for row in rows if row["ticker"] == "T20I"])
    core_response = pd.DataFrame(
        [row for row in response_rows if row["ticker"] == "T20I"]
    )
    event_study = pd.DataFrame(
        [
            {
                "group": "us_bond",
                "side": "premium",
                "k": offset,
                "onsets": 636,
                "uplift": offset / 1000,
                "lo": -0.01,
                "hi": 0.02,
            }
            for offset in range(-5, 6)
        ]
    )
    pre_post = pd.DataFrame(
        [
            {
                "group": "us_bond",
                "side": "premium",
                "onsets": 636,
                "diff": 0.044,
                "lo": 0.019,
                "hi": 0.068,
            }
        ]
    )
    basket_history = pd.DataFrame(
        {
            "alignment": ["next_session"] * 198,
            "status": ["ok"] * 198,
            "basket_vs_nav_bps": [10.0] * 186 + [31.0] * 6 + [-32.0] * 6,
        }
    )
    basket_summary: dict[str, object] = {
        "status_counts": {"ok": 198},
        "ok_gap_abs_counts": {"le_30_bps": 186},
        "ex_dividend_ge_2_bps": {"median_abs_residual_bps": 0.5},
    }
    fair_value_summary: dict[str, object] = {
        "per_fund": [
            {
                "ticker": ticker,
                "n": count,
                "first_date": start,
                "last_date": end,
                "std_p_nav_bps": std_nav,
                "std_p_fv_bps": std_fv,
                "oos_r2_zero_mean": r_squared,
            }
            for (
                ticker,
                count,
                start,
                end,
                std_nav,
                std_fv,
                r_squared,
            ) in _PART_B_VALUES
        ]
    }
    ap_pnl_summary = pd.DataFrame(
        [
            {
                "asset_class": "us_high_yield_bond",
                "premium_basis": "selected",
                "period": "full_sample",
                "n": 20,
                "n_out_of_band": 2,
                "median_net_per_cu_usd": 1550.0,
                "matched_flow_share": 0.123456,
                "n_stale_nav_unadjusted": 0,
                "headline_included": True,
            }
        ]
    )
    nav = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-12-01")],
            "nav": [100.0],
        }
    )
    return {
        "arbitrage_band": arbitrage_band,
        "arbitrage_response": arbitrage_response,
        "core_band": core_band,
        "core_response": core_response,
        "event_study": event_study,
        "pre_post": pre_post,
        "basket_history": basket_history,
        "basket_summary": basket_summary,
        "fair_value_summary": fair_value_summary,
        "ap_pnl_summary": ap_pnl_summary,
        "nav": nav,
        "asset_classes": {
            "T19": "class19",
            "T20P": "class20_premium",
            "T20I": "class20_inside",
        },
        "generated_at": datetime(2026, 11, 22, 12, 0, tzinfo=UTC),
    }


def _build_fixture() -> dict[str, object]:
    return build_public_aggregates(**_fixture_inputs())


def test_minimum_support_suppression_and_rounding() -> None:
    payload = _build_fixture()
    rows = cast(list[dict[str, object]], payload["monthly_by_asset_class"])
    by_class = {str(row["asset_class"]): row for row in rows}

    nineteen = by_class["class19"]
    assert nineteen["n_fund_sessions"] == 19
    assert nineteen["basis"] == "nav_unadjusted"
    assert all(
        nineteen[field] is None
        for field in (
            "share_out_of_band",
            "median_abs_premium_bps",
            "net_creation_share_after_out_of_band_premium",
            "net_creation_share_after_in_band",
        )
    )

    premium = by_class["class20_premium"]
    assert premium["n_fund_sessions"] == 20
    assert premium["share_out_of_band"] == 1.0
    assert premium["median_abs_premium_bps"] == 20.1
    assert premium["net_creation_share_after_out_of_band_premium"] == 0.6
    assert premium["net_creation_share_after_in_band"] is None

    inside = by_class["class20_inside"]
    assert inside["n_fund_sessions"] == 20
    assert inside["share_out_of_band"] == 0.0
    assert inside["median_abs_premium_bps"] == 5.1
    assert inside["net_creation_share_after_out_of_band_premium"] is None
    assert inside["net_creation_share_after_in_band"] == 0.4
    assert suppressed_cell_count(payload) == 6


def test_golden_reproductions_match_the_settled_values() -> None:
    payload = _build_fixture()
    event_study = cast(dict[str, object], payload["event_study"])
    uplift = cast(dict[str, object], event_study["uplift"])
    assert uplift == {
        "post_window": "k=+1..+5",
        "pre_window": "k=-4..0",
        "estimate_pp": 4.4,
        "ci_low_pp": 1.9,
        "ci_high_pp": 6.8,
        "n_events": 636,
    }
    assert payload["basket_check"] == {
        "n_checks": 198,
        "n_within_30bps": 186,
        "alignment": "next_session",
        "exdiv_median_abs_residual_bps": 0.5,
    }
    fair_value_rows = cast(list[dict[str, object]], payload["intl_fair_value"])
    expected = {
        ticker: (
            count,
            start,
            end,
            std_nav,
            std_fv,
            r_squared,
        )
        for ticker, count, start, end, std_nav, std_fv, r_squared in _PART_B_VALUES
    }
    assert {
        str(row["fund"]): (
            row["n_oos"],
            row["sample_start"],
            row["sample_end"],
            row["std_premium_nav_bps"],
            row["std_premium_fv_bps"],
            row["oos_r2_zero_mean"],
        )
        for row in fair_value_rows
    } == expected


def test_mismatched_required_reproduction_stops_build() -> None:
    inputs = _fixture_inputs()
    pre_post = cast(pd.DataFrame, inputs["pre_post"]).copy()
    pre_post.loc[0, "diff"] = 0.04
    inputs["pre_post"] = pre_post
    with pytest.raises(ValueError, match="does not reproduce"):
        build_public_aggregates(**inputs)


def test_matching_null_band_and_response_dates_are_rejected() -> None:
    inputs = _fixture_inputs()
    band = cast(pd.DataFrame, inputs["arbitrage_band"]).copy()
    response = cast(pd.DataFrame, inputs["arbitrage_response"]).copy()
    band.loc[band.index[0], "date"] = pd.NaT
    response.loc[response.index[0], "date"] = pd.NaT
    inputs["arbitrage_band"] = band
    inputs["arbitrage_response"] = response

    with pytest.raises(
        ValueError,
        match=r"arbitrage band file arbitrage_band\.parquet contains 1 null date",
    ):
        build_public_aggregates(**inputs)


def test_null_response_dates_are_rejected() -> None:
    inputs = _fixture_inputs()
    response = cast(pd.DataFrame, inputs["arbitrage_response"]).copy()
    response.loc[response.index[0], "date"] = pd.NaT
    inputs["arbitrage_response"] = response

    with pytest.raises(
        ValueError,
        match=r"arbitrage response file forward_share_response\.parquet "
        r"contains 1 null date",
    ):
        build_public_aggregates(**inputs)


def test_null_nav_dates_are_rejected() -> None:
    inputs = _fixture_inputs()
    nav = cast(pd.DataFrame, inputs["nav"]).copy()
    nav.loc[nav.index[0], "date"] = pd.NaT
    inputs["nav"] = nav

    with pytest.raises(
        ValueError,
        match=r"NAV vintage nav\.parquet contains 1 null date",
    ):
        build_public_aggregates(**inputs)


def test_event_study_rejects_header_only_source() -> None:
    inputs = _fixture_inputs()
    inputs["event_study"] = cast(pd.DataFrame, inputs["event_study"]).iloc[:0]

    with pytest.raises(ValueError, match="sources must be non-empty"):
        build_public_aggregates(**inputs)


def test_event_study_rejects_truncation_after_one_complete_group() -> None:
    inputs = _fixture_inputs()
    pre_post = cast(pd.DataFrame, inputs["pre_post"]).copy()
    second_group = pre_post.iloc[0].copy()
    second_group["group"] = "us_equity"
    inputs["pre_post"] = pd.concat(
        [pre_post, pd.DataFrame([second_group])],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="curve groups must match"):
        build_public_aggregates(**inputs)


def test_event_study_rejects_extra_curve_group() -> None:
    inputs = _fixture_inputs()
    event_study = cast(pd.DataFrame, inputs["event_study"]).copy()
    extra_group = event_study.copy()
    extra_group["group"] = "us_equity"
    inputs["event_study"] = pd.concat(
        [event_study, extra_group],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="curve groups must match"):
        build_public_aggregates(**inputs)


def test_event_study_rejects_curve_missing_an_offset() -> None:
    inputs = _fixture_inputs()
    event_study = cast(pd.DataFrame, inputs["event_study"])
    inputs["event_study"] = event_study.loc[event_study["k"].ne(0)]

    with pytest.raises(ValueError, match="must cover k=-5..5"):
        build_public_aggregates(**inputs)


@pytest.mark.parametrize("offset", [1.9, float("inf"), float("nan")])
def test_event_study_rejects_nonfinite_or_fractional_offsets(
    offset: float,
) -> None:
    inputs = _fixture_inputs()
    event_study = cast(pd.DataFrame, inputs["event_study"]).copy()
    event_study["k"] = event_study["k"].astype(float)
    event_study.loc[event_study["k"].eq(1), "k"] = offset
    inputs["event_study"] = event_study

    with pytest.raises(ValueError, match="finite integral k offsets"):
        build_public_aggregates(**inputs)


def test_event_study_accepts_integral_float_offsets() -> None:
    inputs = _fixture_inputs()
    event_study = cast(pd.DataFrame, inputs["event_study"]).copy()
    event_study["k"] = event_study["k"].astype(float)
    inputs["event_study"] = event_study

    payload = build_public_aggregates(**inputs)

    event_study_payload = cast(dict[str, object], payload["event_study"])
    groups = cast(list[dict[str, object]], event_study_payload["groups"])
    points = cast(list[dict[str, object]], groups[0]["points"])
    assert [point["k"] for point in points] == list(range(-5, 6))


def test_event_study_rejects_nonfinite_curve_event_counts() -> None:
    inputs = _fixture_inputs()
    event_study = cast(pd.DataFrame, inputs["event_study"]).copy()
    event_study["onsets"] = float("inf")
    inputs["event_study"] = event_study

    with pytest.raises(ValueError, match="invalid event counts"):
        build_public_aggregates(**inputs)


def test_event_study_rejects_nonfinite_uplift_event_count() -> None:
    inputs = _fixture_inputs()
    pre_post = cast(pd.DataFrame, inputs["pre_post"]).copy()
    pre_post["onsets"] = float("inf")
    inputs["pre_post"] = pre_post

    with pytest.raises(ValueError, match="invalid event count"):
        build_public_aggregates(**inputs)


def test_schema_rejects_unknown_keys_before_write(tmp_path: Path) -> None:
    payload = _build_fixture()
    monthly = cast(list[dict[str, object]], payload["monthly_by_asset_class"])
    monthly[0]["ticker"] = "T19"
    destination = tmp_path / "public_aggregates.json"

    with pytest.raises(PublicAggregateSchemaError, match="unexpected"):
        write_public_aggregates(destination, payload)

    assert not destination.exists()


def test_export_contains_only_aggregate_shapes() -> None:
    payload = _build_fixture()
    validate_public_aggregates(payload)
    monthly = cast(list[dict[str, object]], payload["monthly_by_asset_class"])
    event_study = cast(dict[str, object], payload["event_study"])
    groups = cast(list[dict[str, object]], event_study["groups"])
    ap_pnl = cast(list[dict[str, object]], payload["ap_pnl"])
    fair_value = cast(list[dict[str, object]], payload["intl_fair_value"])

    assert set(payload) == {
        "schema_version",
        "meta",
        "monthly_by_asset_class",
        "event_study",
        "basket_check",
        "intl_fair_value",
        "ap_pnl",
    }
    assert all("ticker" not in row for row in monthly + groups + ap_pnl)
    assert len(fair_value) == 4
    assert len({row["fund"] for row in fair_value}) == 4
    assert all(
        set(row)
        == {
            "fund",
            "n_oos",
            "sample_start",
            "sample_end",
            "std_premium_nav_bps",
            "std_premium_fv_bps",
            "oos_r2_zero_mean",
        }
        for row in fair_value
    )
    assert "sum_flow_weighted_pnl_usd" not in str(payload)


def test_ap_pnl_rounds_to_nearest_ten_and_share_precision() -> None:
    payload = _build_fixture()
    ap_pnl = cast(list[dict[str, object]], payload["ap_pnl"])
    assert ap_pnl == [
        {
            "asset_class": "us_high_yield_bond",
            "basis": "selected",
            "n_sessions": 20,
            "n_out_of_band": 2,
            "median_net_per_cu_usd": 1550,
            "matched_flow_share": 0.1235,
        }
    ]


def test_treasury_bill_median_of_74_47_rounds_to_70() -> None:
    inputs = _fixture_inputs()
    ap_pnl_summary = inputs["ap_pnl_summary"].copy()
    ap_pnl_summary.loc[0, "asset_class"] = "us_treasury_bills"
    ap_pnl_summary.loc[0, "median_net_per_cu_usd"] = 74.47
    inputs["ap_pnl_summary"] = ap_pnl_summary

    payload = build_public_aggregates(**inputs)
    ap_pnl = cast(list[dict[str, object]], payload["ap_pnl"])

    assert ap_pnl[0]["asset_class"] == "us_treasury_bills"
    assert ap_pnl[0]["median_net_per_cu_usd"] == 70


def test_public_json_round_trip(tmp_path: Path) -> None:
    payload = _build_fixture()
    destination = tmp_path / "public_aggregates.json"

    assert write_public_aggregates(destination, payload) == destination
    loaded = json.loads(destination.read_text(encoding="utf-8"))

    assert loaded == payload
    assert destination.stat().st_size > 0
