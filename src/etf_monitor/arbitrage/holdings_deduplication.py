"""Exact duplicate handling for repeated issuer holdings captures."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def deduplicate_identical_as_of_frames(
    frames: Sequence[pd.DataFrame],
    vintage_paths: Sequence[Path],
    started_at_values: Sequence[object | None],
    pairing_priority: Callable[[int, str, date], tuple[bool, object | None]]
    | None = None,
) -> tuple[list[tuple[int, pd.DataFrame]], list[dict[str, str]]]:
    """Drop only exact duplicate fund/as-of rows from later captures.

    Args:
        frames: Canonical holdings frames in caller-provided order.
        vintage_paths: Paths corresponding to each frame.
        started_at_values: Capture timestamps from each vintage manifest.
        pairing_priority: Optional function returning eligibility and the
            paired capture timestamp for a repeated fund/as-of candidate.

    Returns:
        Non-empty filtered frames tagged with their original input indexes and
        a ledger of every removed fund/as-of capture.

    Raises:
        ValueError: If a repeated fund/as-of has differing holdings rows or
            metadata lengths do not match the frame sequence.
    """
    if not (len(frames) == len(vintage_paths) == len(started_at_values)):
        raise ValueError("Holdings frames and vintage metadata lengths differ.")

    occurrences: dict[tuple[str, date], list[tuple[int, Path, pd.DataFrame]]] = {}
    for index, frame in enumerate(frames):
        frame = frame.reset_index(drop=True)
        dates = pd.to_datetime(frame["as_of"])
        for ticker, fund in frame.groupby("ticker", sort=True):
            fund_dates = dates.loc[fund.index].dropna().unique()
            for value in fund_dates:
                label = pd.Timestamp(value).date()
                rows = fund.loc[dates.loc[fund.index].dt.date.eq(label)]
                occurrences.setdefault((str(ticker), label), []).append(
                    (index, vintage_paths[index], rows)
                )

    dropped_rows: dict[int, set[tuple[str, date]]] = {}
    dropped: list[dict[str, str]] = []
    for (ticker, label), matches in occurrences.items():
        if len(matches) < 2:
            continue
        captured = [
            (capture_time, match)
            for match in matches
            if (capture_time := _capture_time(started_at_values[match[0]])) is not None
        ]
        if len(captured) == len(matches):
            ordered = [
                match
                for _, match in sorted(
                    captured,
                    key=lambda item: (item[0], item[1][0]),
                )
            ]
        else:
            ordered = sorted(matches, key=lambda match: match[0])
        if pairing_priority is not None:
            eligible_pairs: list[
                tuple[pd.Timestamp, pd.Timestamp | None, tuple[int, Path, pd.DataFrame]]
            ] = []
            for match in matches:
                eligible, paired_started_at = pairing_priority(match[0], ticker, label)
                paired_time = _capture_time(paired_started_at)
                if eligible and paired_time is not None:
                    eligible_pairs.append(
                        (
                            paired_time,
                            _capture_time(started_at_values[match[0]]),
                            match,
                        )
                    )
            if eligible_pairs:
                if all(
                    holdings_time is not None for _, holdings_time, _ in eligible_pairs
                ):
                    eligible_pairs.sort(
                        key=lambda item: (
                            item[0],
                            item[1] or item[0],
                            item[2][0],
                        )
                    )
                else:
                    eligible_pairs.sort(key=lambda item: (item[0], item[2][0]))
                eligible_indexes = {match[0] for _, _, match in eligible_pairs}
                ordered = [match for _, _, match in eligible_pairs] + [
                    match for match in ordered if match[0] not in eligible_indexes
                ]

        kept_index, kept_path, kept_rows = ordered[0]
        comparison_columns = [
            column
            for column in kept_rows.columns
            if column not in {"retrieved_at", "source"}
        ]
        kept_rows = (
            kept_rows.loc[:, comparison_columns]
            .sort_values("position", kind="mergesort")
            .reset_index(drop=True)
        )
        for index, path, rows in ordered[1:]:
            comparable = (
                rows.loc[:, comparison_columns]
                .sort_values("position", kind="mergesort")
                .reset_index(drop=True)
            )
            if not kept_rows.equals(comparable):
                raise ValueError(
                    f"Holdings vintages {kept_path} and {path} have the same "
                    f"as_of label {label} for {ticker}."
                )
            dropped_rows.setdefault(index, set()).add((ticker, label))
            record = {
                "ticker": ticker,
                "as_of": label.isoformat(),
                "kept_vintage": kept_path.name,
                "dropped_vintage": path.name,
            }
            dropped.append(record)
            logger.info(
                "Dropped identical duplicate holdings: ticker=%s as_of=%s "
                "kept=%s dropped=%s",
                ticker,
                label,
                record["kept_vintage"],
                record["dropped_vintage"],
            )

    normalized: list[tuple[int, pd.DataFrame]] = []
    for index, frame in enumerate(frames):
        labels_to_drop = dropped_rows.get(index)
        if not labels_to_drop:
            if not frame.empty:
                normalized.append((index, frame))
            continue
        as_of_dates = pd.to_datetime(frame["as_of"]).dt.date
        keep = pd.Series(True, index=frame.index)
        for ticker, label in labels_to_drop:
            keep &= ~(
                frame["ticker"].eq(ticker).to_numpy() & as_of_dates.eq(label).to_numpy()
            )
        filtered = frame.loc[keep].reset_index(drop=True)
        if not filtered.empty:
            normalized.append((index, filtered))
    return normalized, dropped


def _capture_time(value: object | None) -> pd.Timestamp | None:
    if not isinstance(value, str):
        return None
    captured = pd.Timestamp(value)
    if pd.isna(captured) or captured.tzinfo is None:
        return None
    return captured.tz_convert("UTC")
