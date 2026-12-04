"""Tests for the Gate 10 monthly-block response bootstrap."""

from __future__ import annotations

import json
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


def _write_band_output(path: Path, rows: pd.DataFrame) -> None:
    path.mkdir()
    rows.to_parquet(path / "forward_share_response.parquet")
    (path / "summary.json").write_text(json.dumps({"horizon_sessions": 5}))


def test_response_bootstrap_is_seeded_and_includes_default_large_cap_group(
    tmp_path: Path,
) -> None:
    arbitrage_dir = tmp_path / "arbitrage"
    core_dir = tmp_path / "core"
    rows = _response_rows()
    _write_band_output(arbitrage_dir, rows.iloc[:6])
    _write_band_output(core_dir, rows.iloc[6:])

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
    rows = _response_rows()
    _write_band_output(arbitrage_dir, rows.iloc[:6])
    _write_band_output(core_dir, rows.iloc[6:])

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


@pytest.mark.parametrize(
    ("arbitrage_window", "core_window"),
    [(5, 4), (4, 4)],
)
def test_response_bootstrap_rejects_mismatched_or_nonfive_windows(
    tmp_path: Path,
    arbitrage_window: int,
    core_window: int,
) -> None:
    arbitrage_dir = tmp_path / "arbitrage"
    core_dir = tmp_path / "core"
    rows = _response_rows()
    _write_band_output(arbitrage_dir, rows.iloc[:6])
    _write_band_output(core_dir, rows.iloc[6:])
    (arbitrage_dir / "summary.json").write_text(
        json.dumps({"horizon_sessions": arbitrage_window})
    )
    (core_dir / "summary.json").write_text(
        json.dumps({"horizon_sessions": core_window})
    )

    with pytest.raises(ValueError, match="response window"):
        response_bootstrap_table(arbitrage_dir, core_dir, 20261203)
