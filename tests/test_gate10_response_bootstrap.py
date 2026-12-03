"""Tests for the Gate 10 monthly-block response bootstrap."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.gate10_response_bootstrap import main, response_bootstrap_table


def _response_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["SPY"] * 12,
            "date": pd.to_datetime(
                [
                    "2026-01-02",
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-08",
                    "2026-01-09",
                    "2026-02-02",
                    "2026-02-03",
                    "2026-02-04",
                    "2026-02-05",
                    "2026-02-06",
                    "2026-02-09",
                ]
            ),
            "side": [
                "premium",
                "premium",
                "discount",
                "discount",
                "inside",
                "inside",
                "premium",
                "premium",
                "discount",
                "discount",
                "inside",
                "inside",
            ],
            "forward_rel_change": [
                0.1,
                -0.1,
                -0.1,
                0.1,
                0.1,
                -0.1,
                0.1,
                0.1,
                -0.1,
                -0.1,
                -0.1,
                -0.1,
            ],
        }
    )


def test_response_bootstrap_is_seeded_and_includes_default_large_cap_group(
    tmp_path: Path,
) -> None:
    arbitrage_dir = tmp_path / "arbitrage"
    core_dir = tmp_path / "core"
    arbitrage_dir.mkdir()
    core_dir.mkdir()
    rows = _response_rows()
    rows.iloc[:6].to_parquet(arbitrage_dir / "forward_share_response.parquet")
    rows.iloc[6:].to_parquet(core_dir / "forward_share_response.parquet")

    first = response_bootstrap_table(arbitrage_dir, core_dir, 20261203)
    second = response_bootstrap_table(arbitrage_dir, core_dir, 20261203)

    pd.testing.assert_frame_equal(first, second)
    assert first["group"].tolist() == ["us_large_cap_equity"]
    assert first.loc[0, "prem"] == 50.0
    assert first.loc[0, "disc"] == 0.0


def test_bootstrap_cli_writes_csv_and_prints_the_final_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arbitrage_dir = tmp_path / "arbitrage"
    core_dir = tmp_path / "core"
    output = tmp_path / "result" / "gate10.csv"
    arbitrage_dir.mkdir()
    core_dir.mkdir()
    rows = _response_rows()
    rows.iloc[:6].to_parquet(arbitrage_dir / "forward_share_response.parquet")
    rows.iloc[6:].to_parquet(core_dir / "forward_share_response.parquet")

    assert (
        main(
            [
                "--arbitrage-dir",
                str(arbitrage_dir),
                "--core-dir",
                str(core_dir),
                "--seed",
                "20261203",
                "--out",
                str(output),
            ]
        )
        == 0
    )

    saved = pd.read_csv(output)
    assert saved["group"].tolist() == ["us_large_cap_equity"]
    assert "us_large_cap_equity" in capsys.readouterr().out
