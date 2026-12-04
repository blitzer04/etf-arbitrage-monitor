"""Reproduce the Gate 10 monthly-block bootstrap response table."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

_LOGGER = logging.getLogger(__name__)
_GROUPS = {
    "us_high_yield_bond": ["JNK", "SJNK"],
    "em_local_bond": ["EBND"],
    "intl_government_bond": ["BWX"],
    "us_investment_grade_bond": ["SPAB", "SPSB"],
    "em_equity": ["SPEM"],
    "developed_intl_equity": ["SPDW", "FEZ", "GII", "GNR"],
    "us_treasury_bills": ["BIL"],
    "us_small_mid_equity": ["KRE", "XOP", "XBI"],
}
_OUTPUT_COLUMNS = (
    "group",
    "prem",
    "prem_lo",
    "prem_hi",
    "disc",
    "disc_lo",
    "disc_hi",
)


def _uplift(rows: pd.DataFrame, side: str, sign: int) -> float:
    """Calculate the out-of-band minus in-band response share in percentage points."""
    hit = (
        rows["forward_rel_change"].gt(0)
        if sign > 0
        else rows["forward_rel_change"].lt(0)
    )
    side_rows = rows.loc[rows["side"].eq(side)]
    inside_rows = rows.loc[rows["side"].eq("inside")]
    if side_rows.empty or inside_rows.empty:
        return float("nan")
    return float(
        100 * (hit.loc[side_rows.index].mean() - hit.loc[inside_rows.index].mean())
    )


def response_bootstrap_table(
    arbitrage_dir: Path, core_dir: Path, seed: int
) -> pd.DataFrame:
    """Build the monthly-block bootstrap table from cached response parquet files.

    Args:
        arbitrage_dir: Directory containing arbitrage-universe response parquet.
        core_dir: Directory containing core-universe response parquet.
        seed: NumPy random seed for the 500 calendar-month resamples.

    Returns:
        One row per response group with point estimate and percentile CI fields.
    """
    response_windows = []
    for directory in (arbitrage_dir, core_dir):
        summary_path = directory / "summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            window = summary["horizon_sessions"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"{summary_path} must contain horizon_sessions for the response window."
            ) from error
        if isinstance(window, bool) or not isinstance(window, int):
            raise ValueError(
                f"{summary_path} has an invalid response window {window!r}."
            )
        response_windows.append(window)
    if response_windows != [5, 5]:
        raise ValueError(
            "Gate 10 inputs must use the same response window of 5 sessions; "
            f"received {response_windows}."
        )

    response = pd.concat(
        [
            pd.read_parquet(path / "forward_share_response.parquet")
            for path in (arbitrage_dir, core_dir)
        ],
        ignore_index=True,
    )
    ticker_groups = {
        ticker: group for group, tickers in _GROUPS.items() for ticker in tickers
    }
    response["group"] = (
        response["ticker"].map(ticker_groups).fillna("us_large_cap_equity")
    )
    response = response.dropna(subset=["forward_rel_change"]).copy()
    response["month"] = response["date"].dt.to_period("M")

    rng = np.random.default_rng(seed)
    records: list[dict[str, float | str]] = []
    for group, rows in response.groupby("group", sort=True):
        rows = rows.reset_index(drop=True)
        months = rows["month"].unique()
        by_month = {
            month: indexes for month, indexes in rows.groupby("month").indices.items()
        }
        estimates = {
            "prem": _uplift(rows, "premium", 1),
            "disc": _uplift(rows, "discount", -1),
        }
        draws: dict[str, list[float]] = {"prem": [], "disc": []}
        for _ in range(500):
            sampled_months = rng.choice(months, size=len(months), replace=True)
            sample = rows.iloc[
                np.concatenate([by_month[month] for month in sampled_months])
            ].reset_index(drop=True)
            draws["prem"].append(_uplift(sample, "premium", 1))
            draws["disc"].append(_uplift(sample, "discount", -1))

        record: dict[str, float | str] = {"group": str(group)}
        for side in ("prem", "disc"):
            low, high = np.nanpercentile(draws[side], [2.5, 97.5])
            record[side] = round(estimates[side], 1)
            record[f"{side}_lo"] = round(float(low), 1)
            record[f"{side}_hi"] = round(float(high), 1)
        records.append(record)
    return pd.DataFrame.from_records(records, columns=_OUTPUT_COLUMNS)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cached Gate 10 bootstrap and write its result table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arbitrage-dir", required=True, type=Path)
    parser.add_argument("--core-dir", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    table = response_bootstrap_table(args.arbitrage_dir, args.core_dir, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    _LOGGER.info("Wrote Gate 10 bootstrap table to %s", args.out)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
