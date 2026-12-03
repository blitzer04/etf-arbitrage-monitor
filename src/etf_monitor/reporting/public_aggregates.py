"""Build schema-limited aggregates for the public research dashboard."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

SOURCES = (
    "Issuer NAV/shares outstanding/holdings (SSGA)",
    "Yahoo Finance prices",
)

CAVEATS = (
    "Aggregates computed from issuer and Yahoo Finance data; no underlying provider data is redistributed.",
    "Net creations are inferred from changes in shares outstanding (a creation/redemption flow proxy), not reported fund flows.",
    "Results are consistent with AP arbitrage; they are not causal proof and not a trading signal.",
    "Cost-band inputs for basket cost and ETF half-spread are assumptions, not observations.",
)

_TARGET_FUNDS = ("FEZ", "GII", "GNR", "SPDW")
_REQUIRED_FAIR_VALUE = {
    "FEZ": (353, "2025-06-17", "2026-12-01", 49.95, 30.19, 0.143),
    "GII": (353, "2025-06-17", "2026-12-01", 21.06, 16.60, -0.010),
    "GNR": (353, "2025-06-17", "2026-12-01", 23.48, 25.72, -0.010),
    "SPDW": (354, "2025-06-16", "2026-12-01", 53.04, 30.59, 0.187),
}
_MONTHLY_VALUE_FIELDS = (
    "share_out_of_band",
    "median_abs_premium_bps",
    "net_creation_share_after_out_of_band_premium",
    "net_creation_share_after_in_band",
)
_MONTHLY_COLUMNS = (
    "month",
    "asset_class",
    "basis",
    "n_fund_sessions",
    *_MONTHLY_VALUE_FIELDS,
)


class PublicAggregateSchemaError(ValueError):
    """Indicate that a public aggregate does not match the strict export schema."""


def build_public_aggregates(
    *,
    arbitrage_band: pd.DataFrame,
    arbitrage_response: pd.DataFrame,
    core_band: pd.DataFrame,
    core_response: pd.DataFrame,
    event_study: pd.DataFrame,
    pre_post: pd.DataFrame,
    basket_history: pd.DataFrame,
    basket_summary: Mapping[str, object],
    fair_value_summary: Mapping[str, object],
    ap_pnl_summary: pd.DataFrame,
    nav: pd.DataFrame,
    asset_classes: Mapping[str, str],
    generated_at: datetime | None = None,
) -> dict[str, object]:
    """Build the export using cached analysis outputs and Gate 10 outcomes.

    Args:
        arbitrage_band: Cached arbitrage-universe band rows.
        arbitrage_response: Cached five-session share-change outcomes.
        core_band: Cached core-universe band rows.
        core_response: Cached five-session share-change outcomes.
        event_study: Existing AP-identification event-study rows.
        pre_post: Existing AP-identification pre/post uplift rows.
        basket_history: Existing basket-history session rows.
        basket_summary: Existing basket-history summary payload.
        fair_value_summary: Existing Part B summary payload.
        ap_pnl_summary: Existing AP P&L asset-class summary rows.
        nav: Loaded issuer NAV frame used to determine the coverage end date.
        asset_classes: Ticker-to-asset-class mapping from project configuration.
        generated_at: Optional UTC-aware export generation instant.

    Returns:
        A JSON-serializable object containing only public aggregate fields.
    """
    monthly_panel = _monthly_panel(
        arbitrage_band,
        arbitrage_response,
        core_band,
        core_response,
        asset_classes,
    )
    valid_nav = _valid_nav_dates(nav)
    sample_start = monthly_panel["date"].min().date()
    data_through = max(valid_nav)
    generated = generated_at or datetime.now(UTC)
    if generated.tzinfo is None or generated.utcoffset() is None:
        raise ValueError("generated_at must be timezone-aware.")
    generated_utc = generated.astimezone(UTC).isoformat().replace("+00:00", "Z")

    panel_tickers = {str(ticker) for ticker in monthly_panel["ticker"]}
    funds_by_asset_class: dict[str, set[str]] = {}
    for ticker in panel_tickers:
        funds_by_asset_class.setdefault(asset_classes[ticker], set()).add(ticker)

    payload: dict[str, object] = {
        "schema_version": 1,
        "meta": {
            "generated_at_utc": generated_utc,
            "data_through": data_through.isoformat(),
            "sample_start": sample_start.isoformat(),
            "asset_classes": [
                {
                    "asset_class": asset_class,
                    "n_funds": len(tickers),
                }
                for asset_class, tickers in sorted(funds_by_asset_class.items())
            ],
            "sources": list(SOURCES),
            "caveats": list(CAVEATS),
        },
        "monthly_by_asset_class": _monthly_rows(monthly_panel),
        "event_study": _event_study_payload(event_study, pre_post),
        "basket_check": _basket_check_payload(basket_history, basket_summary),
        "intl_fair_value": _fair_value_rows(fair_value_summary),
        "ap_pnl": _ap_pnl_rows(ap_pnl_summary),
    }
    validate_public_aggregates(payload)
    validate_required_reproductions(payload)
    return payload


def validate_required_reproductions(payload: Mapping[str, object]) -> None:
    """Check the required replay values against the settled results.

    Args:
        payload: Schema-limited export object.

    Raises:
        ValueError: If the event, basket-history, or Part B values differ.
    """
    event_study = cast(dict[str, object], payload["event_study"])
    uplift = cast(dict[str, object], event_study["uplift"])
    expected_uplift = {
        "estimate_pp": 4.4,
        "ci_low_pp": 1.9,
        "ci_high_pp": 6.8,
        "n_events": 636,
    }
    if any(uplift.get(key) != value for key, value in expected_uplift.items()):
        raise ValueError(
            "AP-identification uplift does not reproduce +4.4 pp "
            "[1.9, 6.8] across 636 events for the 2026-12-01 refresh."
        )

    basket = cast(dict[str, object], payload["basket_check"])
    if (
        basket.get("n_checks") != 198
        or basket.get("n_within_30bps") != 186
        or basket.get("exdiv_median_abs_residual_bps") != 0.5
    ):
        raise ValueError(
            "Basket-history output does not reproduce 186/198 within 30 bps "
            "and a 0.5 bps ex-dividend median absolute residual for the "
            "2026-12-01 refresh."
        )

    fair_value_rows = cast(list[dict[str, object]], payload["intl_fair_value"])
    observed_fair_value = {
        str(row["fund"]): (
            row["n_oos"],
            row["sample_start"],
            row["sample_end"],
            row["std_premium_nav_bps"],
            row["std_premium_fv_bps"],
            row["oos_r2_zero_mean"],
        )
        for row in fair_value_rows
    }
    if observed_fair_value != _REQUIRED_FAIR_VALUE:
        raise ValueError(
            "Part B public aggregates do not match the frozen 2026-12-01 values."
        )


def validate_public_aggregates(payload: object) -> None:
    """Validate the exact schema, value types, ranges, and aggregate-only shape.

    Args:
        payload: Candidate public aggregate document.

    Raises:
        PublicAggregateSchemaError: If any field or value violates the schema.
    """
    root = _record(
        payload,
        {
            "schema_version",
            "meta",
            "monthly_by_asset_class",
            "event_study",
            "basket_check",
            "intl_fair_value",
            "ap_pnl",
        },
        "root",
    )
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise PublicAggregateSchemaError("root.schema_version must equal 1.")

    meta = _record(
        root["meta"],
        {
            "generated_at_utc",
            "data_through",
            "sample_start",
            "asset_classes",
            "sources",
            "caveats",
        },
        "meta",
    )
    generated_at = _string(meta["generated_at_utc"], "meta.generated_at_utc")
    if not generated_at.endswith("Z"):
        raise PublicAggregateSchemaError("meta.generated_at_utc must use UTC Z.")
    try:
        datetime.fromisoformat(f"{generated_at[:-1]}+00:00")
    except ValueError as error:
        raise PublicAggregateSchemaError(
            "meta.generated_at_utc must be an ISO-8601 timestamp."
        ) from error
    data_through = _date(meta["data_through"], "meta.data_through")
    sample_start = _date(meta["sample_start"], "meta.sample_start")
    if sample_start > data_through:
        raise PublicAggregateSchemaError(
            "meta.sample_start must not follow meta.data_through."
        )
    class_rows = _list(meta["asset_classes"], "meta.asset_classes")
    class_names: list[str] = []
    for index, value in enumerate(class_rows):
        row = _record(value, {"asset_class", "n_funds"}, f"meta.asset_classes[{index}]")
        class_names.append(_string(row["asset_class"], "asset_class"))
        _integer(row["n_funds"], f"meta.asset_classes[{index}].n_funds")
    if len(class_names) != len(set(class_names)):
        raise PublicAggregateSchemaError("meta.asset_classes must be unique.")
    if _list(meta["sources"], "meta.sources") != list(SOURCES):
        raise PublicAggregateSchemaError("meta.sources does not match the export spec.")
    if _list(meta["caveats"], "meta.caveats") != list(CAVEATS):
        raise PublicAggregateSchemaError("meta.caveats does not match the export spec.")

    monthly_rows = _list(root["monthly_by_asset_class"], "monthly_by_asset_class")
    monthly_keys: list[tuple[str, str, str]] = []
    for index, value in enumerate(monthly_rows):
        name = f"monthly_by_asset_class[{index}]"
        row = _record(value, set(_MONTHLY_COLUMNS), name)
        month = _string(row["month"], f"{name}.month")
        if re.fullmatch(r"\d{4}-\d{2}", month) is None:
            raise PublicAggregateSchemaError(f"{name}.month must use YYYY-MM.")
        try:
            datetime.strptime(month, "%Y-%m")
        except ValueError as error:
            raise PublicAggregateSchemaError(f"{name}.month is invalid.") from error
        asset_class = _string(row["asset_class"], f"{name}.asset_class")
        basis = _string(row["basis"], f"{name}.basis")
        if basis not in {"nav", "nav_unadjusted"}:
            raise PublicAggregateSchemaError(f"{name}.basis is not allowed.")
        session_count = _integer(row["n_fund_sessions"], f"{name}.n_fund_sessions")
        _nullable_number(row["share_out_of_band"], f"{name}.share_out_of_band", 0, 1)
        _nullable_number(
            row["median_abs_premium_bps"],
            f"{name}.median_abs_premium_bps",
            0,
            None,
        )
        _nullable_number(
            row["net_creation_share_after_out_of_band_premium"],
            f"{name}.net_creation_share_after_out_of_band_premium",
            0,
            1,
        )
        _nullable_number(
            row["net_creation_share_after_in_band"],
            f"{name}.net_creation_share_after_in_band",
            0,
            1,
        )
        if session_count < 20 and any(
            row[field] is not None for field in _MONTHLY_VALUE_FIELDS
        ):
            raise PublicAggregateSchemaError(
                f"{name} must suppress every metric below 20 fund-sessions."
            )
        monthly_keys.append((month, asset_class, basis))
    if len(monthly_keys) != len(set(monthly_keys)):
        raise PublicAggregateSchemaError(
            "monthly_by_asset_class must have unique month/class/basis rows."
        )

    event_study = _record(
        root["event_study"],
        {"groups", "uplift"},
        "event_study",
    )
    group_rows = _list(event_study["groups"], "event_study.groups")
    group_names: list[str] = []
    for index, value in enumerate(group_rows):
        name = f"event_study.groups[{index}]"
        row = _record(value, {"group", "n_events", "points"}, name)
        group_names.append(_string(row["group"], f"{name}.group"))
        _integer(row["n_events"], f"{name}.n_events")
        points = _list(row["points"], f"{name}.points")
        offsets: list[int] = []
        for point_index, point_value in enumerate(points):
            point_name = f"{name}.points[{point_index}]"
            point = _record(
                point_value,
                {"k", "mean_pp", "ci_low_pp", "ci_high_pp"},
                point_name,
            )
            offsets.append(_integer(point["k"], f"{point_name}.k", minimum=-5))
            for field in ("mean_pp", "ci_low_pp", "ci_high_pp"):
                _nullable_number(point[field], f"{point_name}.{field}", None, None)
        if offsets != list(range(-5, 6)):
            raise PublicAggregateSchemaError(
                f"{name}.points must contain k=-5 through k=5 in order."
            )
    if len(group_names) != len(set(group_names)):
        raise PublicAggregateSchemaError("event_study.groups must be unique.")
    uplift = _record(
        event_study["uplift"],
        {
            "post_window",
            "pre_window",
            "estimate_pp",
            "ci_low_pp",
            "ci_high_pp",
            "n_events",
        },
        "event_study.uplift",
    )
    if uplift["post_window"] != "k=+1..+5" or uplift["pre_window"] != "k=-4..0":
        raise PublicAggregateSchemaError(
            "event_study.uplift windows are not canonical."
        )
    for field in ("estimate_pp", "ci_low_pp", "ci_high_pp"):
        _nullable_number(uplift[field], f"event_study.uplift.{field}", None, None)
    _integer(uplift["n_events"], "event_study.uplift.n_events")

    basket = _record(
        root["basket_check"],
        {
            "n_checks",
            "n_within_30bps",
            "alignment",
            "exdiv_median_abs_residual_bps",
        },
        "basket_check",
    )
    n_checks = _integer(basket["n_checks"], "basket_check.n_checks")
    n_within = _integer(basket["n_within_30bps"], "basket_check.n_within_30bps")
    if n_within > n_checks:
        raise PublicAggregateSchemaError(
            "basket_check.n_within_30bps cannot exceed n_checks."
        )
    if basket["alignment"] != "next_session":
        raise PublicAggregateSchemaError("basket_check.alignment must be next_session.")
    _nullable_number(
        basket["exdiv_median_abs_residual_bps"],
        "basket_check.exdiv_median_abs_residual_bps",
        0,
        None,
    )

    fair_value_rows = _list(root["intl_fair_value"], "intl_fair_value")
    fund_names: list[str] = []
    for index, value in enumerate(fair_value_rows):
        name = f"intl_fair_value[{index}]"
        row = _record(
            value,
            {
                "fund",
                "n_oos",
                "sample_start",
                "sample_end",
                "std_premium_nav_bps",
                "std_premium_fv_bps",
                "oos_r2_zero_mean",
            },
            name,
        )
        fund_names.append(_string(row["fund"], f"{name}.fund"))
        if _integer(row["n_oos"], f"{name}.n_oos") < 1:
            raise PublicAggregateSchemaError(f"{name}.n_oos must be positive.")
        start = _date(row["sample_start"], f"{name}.sample_start")
        end = _date(row["sample_end"], f"{name}.sample_end")
        if start > end:
            raise PublicAggregateSchemaError(f"{name} has an inverted date range.")
        _number(row["std_premium_nav_bps"], f"{name}.std_premium_nav_bps", 0, None)
        _number(row["std_premium_fv_bps"], f"{name}.std_premium_fv_bps", 0, None)
        _number(row["oos_r2_zero_mean"], f"{name}.oos_r2_zero_mean", None, None)
    if set(fund_names) != set(_TARGET_FUNDS) or len(fund_names) != len(_TARGET_FUNDS):
        raise PublicAggregateSchemaError(
            "intl_fair_value must contain one aggregate row for each Part B fund."
        )

    ap_rows = _list(root["ap_pnl"], "ap_pnl")
    ap_classes: list[str] = []
    for index, value in enumerate(ap_rows):
        name = f"ap_pnl[{index}]"
        row = _record(
            value,
            {
                "asset_class",
                "basis",
                "n_sessions",
                "n_out_of_band",
                "median_net_per_cu_usd",
                "matched_flow_share",
            },
            name,
        )
        ap_classes.append(_string(row["asset_class"], f"{name}.asset_class"))
        if row["basis"] not in {
            "nav",
            "nav_unadjusted",
            "fair_value",
            "selected",
        }:
            raise PublicAggregateSchemaError(f"{name}.basis is not allowed.")
        n_sessions = _integer(row["n_sessions"], f"{name}.n_sessions")
        n_out_of_band = _integer(row["n_out_of_band"], f"{name}.n_out_of_band")
        if n_out_of_band > n_sessions:
            raise PublicAggregateSchemaError(
                f"{name}.n_out_of_band cannot exceed n_sessions."
            )
        _nullable_number(
            row["median_net_per_cu_usd"],
            f"{name}.median_net_per_cu_usd",
            0,
            None,
        )
        _nullable_number(
            row["matched_flow_share"],
            f"{name}.matched_flow_share",
            0,
            1,
        )
    if len(ap_classes) != len(set(ap_classes)):
        raise PublicAggregateSchemaError("ap_pnl must have unique asset classes.")


def write_public_aggregates(path: Path, payload: Mapping[str, object]) -> Path:
    """Validate and write a public aggregate JSON document.

    Args:
        path: Destination outside version-controlled provider-data directories.
        payload: Export object created by :func:`build_public_aggregates`.

    Returns:
        The destination path.
    """
    validate_public_aggregates(payload)
    validate_required_reproductions(payload)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return path


def suppressed_cell_count(payload: Mapping[str, object]) -> int:
    """Count monthly metric cells suppressed by the minimum-support rule.

    Args:
        payload: Schema-limited export object.

    Returns:
        Number of null metric cells in the monthly section.
    """
    validate_public_aggregates(payload)
    monthly = cast(list[dict[str, object]], payload["monthly_by_asset_class"])
    return sum(row[field] is None for row in monthly for field in _MONTHLY_VALUE_FIELDS)


def _monthly_panel(
    arbitrage_band: pd.DataFrame,
    arbitrage_response: pd.DataFrame,
    core_band: pd.DataFrame,
    core_response: pd.DataFrame,
    asset_classes: Mapping[str, str],
) -> pd.DataFrame:
    frames = [
        _merge_band_and_response(arbitrage_band, arbitrage_response, "arbitrage"),
        _merge_band_and_response(core_band, core_response, "core"),
    ]
    panel = pd.concat(frames, ignore_index=True)
    if panel.empty:
        raise ValueError("Band inputs contain no eligible fund-sessions.")
    if panel.duplicated(["ticker", "date"]).any():
        raise ValueError("Band inputs overlap on ticker/date keys.")
    tickers = set(panel["ticker"].astype(str))
    unknown = sorted(tickers - set(asset_classes))
    if unknown:
        raise ValueError(f"Cost configuration has no asset class for {unknown}.")
    panel["asset_class"] = panel["ticker"].astype(str).map(asset_classes)
    panel["basis"] = panel["stale_nav"].map({True: "nav_unadjusted", False: "nav"})
    if panel["basis"].isna().any():
        raise ValueError("Band inputs contain invalid stale_nav values.")
    panel["month"] = panel["date"].dt.strftime("%Y-%m")
    return panel.sort_values(["month", "asset_class", "ticker", "date"]).reset_index(
        drop=True
    )


def _merge_band_and_response(
    band: pd.DataFrame,
    response: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    _require_columns(
        band,
        (
            "ticker",
            "date",
            "premium_discount_bps",
            "side",
            "stale_nav",
            "status",
        ),
        f"{label} band",
    )
    _require_columns(
        response,
        ("ticker", "date", "side", "stale_nav", "forward_rel_change"),
        f"{label} response",
    )
    valid_band = band.loc[band["status"].eq("ok")].copy()
    if valid_band.empty:
        raise ValueError(f"{label} band contains no status=ok rows.")
    valid_band["ticker"] = valid_band["ticker"].astype(str)
    valid_band["date"] = _parse_source_dates(
        valid_band["date"],
        f"{label} band file arbitrage_band.parquet",
    )
    valid_response = response.loc[
        :, ["ticker", "date", "side", "stale_nav", "forward_rel_change"]
    ].copy()
    valid_response["ticker"] = valid_response["ticker"].astype(str)
    valid_response["date"] = _parse_source_dates(
        valid_response["date"],
        f"{label} response file forward_share_response.parquet",
    )
    keys = ["ticker", "date"]
    if valid_band.duplicated(keys).any() or valid_response.duplicated(keys).any():
        raise ValueError(f"{label} band and response keys must be unique.")
    band_keys = set(zip(valid_band["ticker"], valid_band["date"], strict=True))
    response_keys = set(
        zip(valid_response["ticker"], valid_response["date"], strict=True)
    )
    if band_keys != response_keys:
        raise ValueError(f"{label} response keys do not match valid band rows.")
    valid_band["premium_discount_bps"] = pd.to_numeric(
        valid_band["premium_discount_bps"], errors="raise"
    )
    premiums = valid_band["premium_discount_bps"].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    if not np.isfinite(premiums).all():
        raise ValueError(f"{label} band contains non-finite premium values.")
    if (
        valid_band["stale_nav"].isna().any()
        or not valid_band["stale_nav"].isin([True, False]).all()
    ):
        raise ValueError(f"{label} band contains invalid stale_nav values.")
    if not valid_band["side"].isin(["premium", "discount", "inside"]).all():
        raise ValueError(f"{label} band contains invalid side values.")
    valid_response["forward_rel_change"] = pd.to_numeric(
        valid_response["forward_rel_change"], errors="raise"
    )
    changes = valid_response["forward_rel_change"].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    if np.isinf(changes).any():
        raise ValueError(f"{label} response contains invalid forward changes.")
    merged = valid_band.merge(
        valid_response,
        on=keys,
        how="left",
        suffixes=("", "_response"),
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError(f"{label} band rows are missing cached response outcomes.")
    if not merged["side"].eq(merged["side_response"]).all():
        raise ValueError(f"{label} response sides do not match their band rows.")
    if not merged["stale_nav"].eq(merged["stale_nav_response"]).all():
        raise ValueError(
            f"{label} response stale_nav values do not match their band rows."
        )
    return merged.drop(columns=["side_response", "stale_nav_response", "_merge"])


def _parse_source_dates(values: pd.Series, source_file: str) -> pd.Series:
    dates = pd.to_datetime(values, errors="raise")
    null_count = int(dates.isna().sum())
    if null_count:
        noun = "date" if null_count == 1 else "dates"
        raise ValueError(f"{source_file} contains {null_count} null {noun}.")
    return dates


def _monthly_rows(panel: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    grouped = panel.groupby(
        ["month", "asset_class", "basis"],
        sort=True,
        observed=True,
    )
    for (month, asset_class, basis), group in grouped:
        n_sessions = len(group)
        metrics: dict[str, object]
        if n_sessions < 20:
            metrics = {field: None for field in _MONTHLY_VALUE_FIELDS}
        else:
            premium_values = group["premium_discount_bps"].to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
            if not np.isfinite(premium_values).all():
                raise ValueError("Monthly aggregation contains non-finite premiums.")
            out_of_band = group["side"].isin(["premium", "discount"])
            metrics = {
                "share_out_of_band": _round_number(
                    float(out_of_band.mean()),
                    4,
                ),
                "median_abs_premium_bps": _round_number(
                    float(np.median(np.abs(premium_values))),
                    1,
                ),
                "net_creation_share_after_out_of_band_premium": _creation_share(
                    group.loc[group["side"].eq("premium"), "forward_rel_change"]
                ),
                "net_creation_share_after_in_band": _creation_share(
                    group.loc[group["side"].eq("inside"), "forward_rel_change"]
                ),
            }
        rows.append(
            {
                "month": str(month),
                "asset_class": str(asset_class),
                "basis": str(basis),
                "n_fund_sessions": int(n_sessions),
                **metrics,
            }
        )
    return rows


def _creation_share(changes: pd.Series) -> float | None:
    observed = changes.dropna()
    if len(observed) < 20:
        return None
    return _round_number(float(observed.gt(0).mean()), 4)


def _event_study_payload(
    event_study: pd.DataFrame,
    pre_post: pd.DataFrame,
) -> dict[str, object]:
    _require_columns(
        event_study,
        ("group", "side", "k", "onsets", "uplift", "lo", "hi"),
        "event study",
    )
    _require_columns(
        pre_post,
        ("group", "side", "onsets", "diff", "lo", "hi"),
        "pre/post event study",
    )
    if event_study.empty or pre_post.empty:
        raise ValueError(
            "AP-identification event-study and pre/post sources must be non-empty."
        )
    group_columns = ["group", "side"]
    if (
        event_study[group_columns].isna().to_numpy().any()
        or pre_post[group_columns].isna().to_numpy().any()
    ):
        raise ValueError("Event-study and pre/post group keys cannot be null.")
    pre_post_keys = list(pre_post[group_columns].itertuples(index=False, name=None))
    if len(pre_post_keys) != len(set(pre_post_keys)):
        raise ValueError("Pre/post event-study groups must be unique.")
    event_study_keys = set(
        event_study[group_columns].itertuples(index=False, name=None)
    )
    pre_post_key_set = set(pre_post_keys)
    if event_study_keys != pre_post_key_set:
        missing = sorted(pre_post_key_set - event_study_keys, key=repr)
        extra = sorted(event_study_keys - pre_post_key_set, key=repr)
        raise ValueError(
            "Event-study curve groups must match the pre/post groups; "
            f"missing={missing!r}, extra={extra!r}."
        )

    groups: list[dict[str, object]] = []
    for (group, side), rows in event_study.groupby(
        ["group", "side"],
        sort=True,
        observed=True,
    ):
        rows = rows.sort_values("k", kind="stable")
        offset_values = pd.to_numeric(rows["k"], errors="raise").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        if (
            not np.isfinite(offset_values).all()
            or not np.equal(
                offset_values,
                np.floor(offset_values),
            ).all()
        ):
            raise ValueError(
                f"Event-study group {group}:{side} must have finite integral k offsets."
            )
        if not np.isin(offset_values, np.arange(-5, 6, dtype=np.float64)).all():
            raise ValueError(f"Event-study group {group}:{side} must cover k=-5..5.")
        offsets = offset_values.astype(np.int64)
        if len(offsets) != 11 or offsets.tolist() != list(range(-5, 6)):
            raise ValueError(f"Event-study group {group}:{side} must cover k=-5..5.")
        onsets = pd.to_numeric(rows["onsets"], errors="raise").dropna().unique()
        if len(onsets) != 1:
            raise ValueError(
                f"Event-study group {group}:{side} has invalid event counts."
            )
        try:
            event_count = _source_integer(
                onsets[0],
                f"Event-study group {group}:{side} onsets",
            )
        except ValueError as error:
            raise ValueError(
                f"Event-study group {group}:{side} has invalid event counts."
            ) from error
        points = [
            {
                "k": int(offset),
                "mean_pp": _rounded_nullable(row.uplift, 1, multiplier=100),
                "ci_low_pp": _rounded_nullable(row.lo, 1, multiplier=100),
                "ci_high_pp": _rounded_nullable(row.hi, 1, multiplier=100),
            }
            for offset, row in zip(
                offsets,
                rows.itertuples(index=False),
                strict=True,
            )
        ]
        groups.append(
            {
                "group": f"{group}:{side}",
                "n_events": event_count,
                "points": points,
            }
        )

    uplift = pre_post.loc[
        pre_post["group"].eq("us_bond") & pre_post["side"].eq("premium")
    ]
    if len(uplift) != 1:
        raise ValueError(
            "AP-identification output must have one us_bond premium uplift."
        )
    row = uplift.iloc[0]
    try:
        uplift_event_count = _source_integer(
            row["onsets"],
            "AP-identification uplift event count",
        )
    except ValueError as error:
        raise ValueError(
            "AP-identification uplift has an invalid event count."
        ) from error
    return {
        "groups": groups,
        "uplift": {
            "post_window": "k=+1..+5",
            "pre_window": "k=-4..0",
            "estimate_pp": _rounded_nullable(row["diff"], 1, multiplier=100),
            "ci_low_pp": _rounded_nullable(row["lo"], 1, multiplier=100),
            "ci_high_pp": _rounded_nullable(row["hi"], 1, multiplier=100),
            "n_events": uplift_event_count,
        },
    }


def _basket_check_payload(
    basket_history: pd.DataFrame,
    basket_summary: Mapping[str, object],
) -> dict[str, object]:
    _require_columns(
        basket_history,
        ("alignment", "status", "basket_vs_nav_bps"),
        "basket history",
    )
    if basket_history["alignment"].isna().any() or set(
        basket_history["alignment"].astype(str)
    ) != {"next_session"}:
        raise ValueError("Basket-history input must use next_session alignment.")
    valid = basket_history.loc[basket_history["status"].eq("ok")]
    n_checks = len(valid)
    gaps = pd.to_numeric(valid["basket_vs_nav_bps"], errors="raise").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    if not np.isfinite(gaps).all():
        raise ValueError("Valid basket-history rows need finite basket/NAV gaps.")
    computed_within = int((np.abs(gaps) <= 30).sum())
    status_counts = _nested_record(basket_summary, "status_counts", "basket summary")
    summary_n = _integer(status_counts.get("ok"), "basket summary status_counts.ok")
    gap_counts = _nested_record(
        basket_summary,
        "ok_gap_abs_counts",
        "basket summary",
    )
    summary_within = _integer(
        gap_counts.get("le_30_bps"),
        "basket summary ok_gap_abs_counts.le_30_bps",
    )
    if summary_n != n_checks or summary_within != computed_within:
        raise ValueError("Basket-history summary does not match its session rows.")
    ex_dividend = _nested_record(
        basket_summary,
        "ex_dividend_ge_2_bps",
        "basket summary",
    )
    median_residual = _number(
        ex_dividend.get("median_abs_residual_bps"),
        "basket summary ex-dividend median residual",
        0,
        None,
    )
    return {
        "n_checks": n_checks,
        "n_within_30bps": computed_within,
        "alignment": "next_session",
        "exdiv_median_abs_residual_bps": _round_number(median_residual, 1),
    }


def _fair_value_rows(summary: Mapping[str, object]) -> list[dict[str, object]]:
    raw_rows = summary.get("per_fund")
    if not isinstance(raw_rows, list):
        raise ValueError("Part B summary must contain a per_fund list.")
    rows: list[dict[str, object]] = []
    for value in raw_rows:
        if not isinstance(value, Mapping):
            raise ValueError("Part B per_fund rows must be objects.")
        ticker = _string(value.get("ticker"), "Part B ticker")
        if ticker not in _TARGET_FUNDS:
            continue
        rows.append(
            {
                "fund": ticker,
                "n_oos": _integer(value.get("n"), f"Part B {ticker} n"),
                "sample_start": _string(
                    value.get("first_date"),
                    f"Part B {ticker} first_date",
                ),
                "sample_end": _string(
                    value.get("last_date"),
                    f"Part B {ticker} last_date",
                ),
                "std_premium_nav_bps": _rounded_number(
                    value.get("std_p_nav_bps"),
                    f"Part B {ticker} std_p_nav_bps",
                    2,
                ),
                "std_premium_fv_bps": _rounded_number(
                    value.get("std_p_fv_bps"),
                    f"Part B {ticker} std_p_fv_bps",
                    2,
                ),
                "oos_r2_zero_mean": _rounded_number(
                    value.get("oos_r2_zero_mean"),
                    f"Part B {ticker} oos_r2_zero_mean",
                    3,
                ),
            }
        )
    return sorted(rows, key=lambda row: str(row["fund"]))


def _ap_pnl_rows(summary: pd.DataFrame) -> list[dict[str, object]]:
    _require_columns(
        summary,
        (
            "asset_class",
            "premium_basis",
            "period",
            "n",
            "n_out_of_band",
            "median_net_per_cu_usd",
            "matched_flow_share",
            "headline_included",
        ),
        "AP P&L summary",
    )
    full_sample = summary.loc[summary["period"].eq("full_sample")].copy()
    if full_sample.empty or full_sample["asset_class"].duplicated().any():
        raise ValueError(
            "AP P&L summary must have one full_sample row per asset class."
        )
    rows: list[dict[str, object]] = []
    for row in full_sample.sort_values("asset_class").itertuples(index=False):
        n_sessions = _source_integer(row.n, f"AP P&L {row.asset_class} n")
        n_out_of_band = _source_integer(
            row.n_out_of_band,
            f"AP P&L {row.asset_class} n_out_of_band",
        )
        if not isinstance(row.headline_included, (bool, np.bool_)) or not bool(
            row.headline_included
        ):
            raise ValueError(f"AP P&L {row.asset_class} is not headline included.")
        basis = _string(row.premium_basis, f"AP P&L {row.asset_class} basis")
        median_value = _nullable_float(
            row.median_net_per_cu_usd,
            f"AP P&L {row.asset_class} median net per CU",
        )
        matched_share = _nullable_float(
            row.matched_flow_share,
            f"AP P&L {row.asset_class} matched-flow share",
        )
        rows.append(
            {
                "asset_class": str(row.asset_class),
                "basis": basis,
                "n_sessions": n_sessions,
                "n_out_of_band": n_out_of_band,
                "median_net_per_cu_usd": (
                    None if median_value is None else _round_ten(median_value)
                ),
                "matched_flow_share": (
                    None if matched_share is None else _round_number(matched_share, 4)
                ),
            }
        )
    return rows


def _valid_nav_dates(nav: pd.DataFrame) -> list[date]:
    _require_columns(nav, ("date", "nav"), "NAV")
    values = pd.to_numeric(nav["nav"], errors="raise").to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )
    valid = np.isfinite(values) & (values > 0)
    dates = _parse_source_dates(nav["date"], "NAV vintage nav.parquet")
    valid_dates = dates.loc[valid]
    if valid_dates.empty:
        raise ValueError("NAV input contains no positive, finite NAV observations.")
    return [cast(date, value.date()) for value in valid_dates]


def _round_ten(value: float) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1E1"), rounding=ROUND_HALF_UP))


def _rounded_number(value: object, name: str, places: int) -> float:
    number = _number(value, name, None, None)
    return _round_number(number, places)


def _round_number(value: float, places: int) -> float:
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def _rounded_nullable(
    value: object,
    places: int,
    *,
    multiplier: float = 1.0,
) -> float | None:
    number = _nullable_float(value, "event-study estimate")
    return None if number is None else _round_number(number * multiplier, places)


def _nullable_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    missing = pd.isna(cast(Any, value))
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"{name} must be a number or missing.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite or missing.")
    return number


def _require_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    name: str,
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}.")


def _nested_record(
    payload: Mapping[str, object],
    key: str,
    name: str,
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must contain an object at {key}.")
    return value


def _record(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise PublicAggregateSchemaError(f"{name} must be an object.")
    actual = set(value)
    if not all(isinstance(key, str) for key in actual):
        raise PublicAggregateSchemaError(f"{name} keys must be strings.")
    if actual != keys:
        raise PublicAggregateSchemaError(
            f"{name} keys differ from schema; "
            f"missing={sorted(keys - actual)}, unexpected={sorted(actual - keys)}."
        )
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise PublicAggregateSchemaError(f"{name} must be an array.")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise PublicAggregateSchemaError(f"{name} must be a non-empty string.")
    return value


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise PublicAggregateSchemaError(f"{name} must be an integer >= {minimum}.")
    return value


def _source_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return int(value)
    raise ValueError(f"{name} must be an integer.")


def _date(value: object, name: str) -> date:
    text = _string(value, name)
    try:
        result = date.fromisoformat(text)
    except ValueError as error:
        raise PublicAggregateSchemaError(f"{name} must be an ISO date.") from error
    if result.isoformat() != text:
        raise PublicAggregateSchemaError(f"{name} must use canonical YYYY-MM-DD.")
    return result


def _number(
    value: object,
    name: str,
    minimum: float | None,
    maximum: float | None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublicAggregateSchemaError(f"{name} must be a finite JSON number.")
    if not math.isfinite(float(value)):
        raise PublicAggregateSchemaError(f"{name} must be a finite JSON number.")
    number = float(value)
    if minimum is not None and number < minimum:
        raise PublicAggregateSchemaError(f"{name} must be >= {minimum}.")
    if maximum is not None and number > maximum:
        raise PublicAggregateSchemaError(f"{name} must be <= {maximum}.")
    return number


def _nullable_number(
    value: object,
    name: str,
    minimum: float | None,
    maximum: float | None,
) -> None:
    if value is not None:
        _number(value, name, minimum, maximum)
