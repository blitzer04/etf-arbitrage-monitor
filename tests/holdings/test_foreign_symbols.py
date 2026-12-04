"""Offline SEDOL mapping, provider-limit, and mapping-vintage tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from etf_monitor.holdings.foreign_symbols import (
    ForeignSymbolError,
    OpenFigiBatch,
    OpenFigiJobResult,
    OpenFigiMappingBatch,
    build_symbol_mapping_frame,
    fetch_openfigi_mappings,
    load_foreign_exchange_config,
    load_foreign_symbol_overrides,
    load_foreign_symbol_vintage,
    openfigi_job_results,
    parse_yahoo_search_candidates,
    select_symbol_mapping,
    validate_yahoo_quote_metadata,
    write_foreign_symbol_resolution_vintage,
    write_foreign_symbol_vintage,
    yahoo_kosdaq_retry_symbol,
    yahoo_search_queries,
    yahoo_symbol_from_listing,
)

NOW = datetime(2024, 7, 5, 12, tzinfo=UTC)


def test_currency_exchange_selection_and_symbol_formatting() -> None:
    exchanges = load_foreign_exchange_config()
    overrides = load_foreign_symbol_overrides()
    result = OpenFigiJobResult(
        "1234567",
        (("ABC / D", "NA"), ("XYZ", "GY")),
        None,
        None,
    )

    mapping = select_symbol_mapping("1234567", "EUR", result, exchanges, overrides)
    hong_kong = select_symbol_mapping(
        "2345678",
        "HKD",
        OpenFigiJobResult("2345678", (("5", "HK"),), None, None),
        exchanges,
        overrides,
    )

    assert mapping["yahoo_symbol"] == "ABC-D.AS"
    assert mapping["mapping_rule"] == "first_of_n"
    assert mapping["exchange_timezone"] == "Europe/Amsterdam"
    assert hong_kong["yahoo_symbol"] == "0005.HK"


def test_openfigi_slash_formatting_and_kosdaq_retry() -> None:
    assert yahoo_symbol_from_listing("BP/", ".L", "GBP") == "BP.L"
    assert yahoo_symbol_from_listing("BT/A", ".L", "GBP") == "BT-A.L"
    assert yahoo_kosdaq_retry_symbol("000250.KS") == "000250.KQ"
    assert yahoo_kosdaq_retry_symbol("DBS.SI") is None


def test_search_queries_deduplicate_full_and_truncated_forms() -> None:
    assert yahoo_search_queries("  ALPHA  BETA GAMMA DELTA ") == (
        "ALPHA  BETA GAMMA DELTA",
        "ALPHA BETA GAMMA",
        "ALPHA BETA",
    )
    assert yahoo_search_queries("DBS GROUP HOLDINGS") == (
        "DBS GROUP HOLDINGS",
        "DBS GROUP",
    )
    assert yahoo_search_queries("ADDTECH AB") == ("ADDTECH AB",)


def test_search_candidates_keep_only_allowed_suffixes_in_response_order() -> None:
    payload = (
        b'{"quotes":[{"symbol":"WRONG.HK"},{"symbol":"D05.SI"},'
        b'{"symbol":"OTHER.SI"},{"symbol":"SMSN.IL"},'
        b'{"symbol":"D05.SI"}]}'
    )
    exchanges = load_foreign_exchange_config()

    singapore = parse_yahoo_search_candidates(payload, "SGD", exchanges)
    usd = parse_yahoo_search_candidates(payload, "USD", exchanges)

    assert [symbol for symbol, _ in singapore] == ["D05.SI", "OTHER.SI"]
    assert [symbol for symbol, _ in usd] == ["SMSN.IL"]


def test_usd_openfigi_listing_accepts_london_gdr_suffix() -> None:
    mapping = select_symbol_mapping(
        "1234567",
        "USD",
        OpenFigiJobResult("1234567", (("SMSN", "LI"),), None, None),
        load_foreign_exchange_config(),
        load_foreign_symbol_overrides(),
    )

    assert mapping["yahoo_symbol"] == "SMSN.IL"
    assert mapping["exchange_timezone"] == "Europe/London"


def test_nordea_override_precedes_openfigi_result() -> None:
    mapping = select_symbol_mapping(
        "BFM0SV9",
        "EUR",
        OpenFigiJobResult("BFM0SV9", (("NDA", "FH"),), None, None),
        load_foreign_exchange_config(),
        load_foreign_symbol_overrides(),
    )

    assert mapping["yahoo_symbol"] == "NDA-FI.HE"
    assert mapping["mapping_rule"] == "override"
    assert mapping["reason"] == (
        "OpenFIGI FH listing ticker NDA; Yahoo symbol is NDA-FI.HE (NDA.HE returns 404)"
    )


def test_currency_metadata_accepts_only_explicit_minor_units() -> None:
    assert (
        validate_yahoo_quote_metadata(
            {"symbol": "XYZ.L", "currency": "GBp"}, "XYZ.L", "GBP"
        )
        == 0.01
    )
    assert (
        validate_yahoo_quote_metadata(
            {"symbol": "XYZ.TA", "currency": "ILA"}, "XYZ.TA", "ILS"
        )
        == 0.01
    )
    assert (
        validate_yahoo_quote_metadata(
            {"symbol": "XYZ.JO", "currency": "ZAc"}, "XYZ.JO", "ZAR"
        )
        == 0.01
    )
    try:
        validate_yahoo_quote_metadata(
            {"symbol": "XYZ.L", "currency": "EUR"}, "XYZ.L", "GBP"
        )
    except ForeignSymbolError as error:
        assert error.reason_code == "currency_mismatch"
    else:
        raise AssertionError("Unexpected Yahoo currency was accepted.")


def test_openfigi_partial_and_empty_responses_are_unmapped() -> None:
    partial = OpenFigiBatch(
        ("1234567", "2345678"),
        b'[{"data":[]}]',
        200,
        None,
        None,
        0,
    )
    empty = OpenFigiBatch(("1234567",), b"[]", 200, None, None, 0)

    assert {result.error_code for result in openfigi_job_results(partial)} == {
        "partial_response"
    }
    assert openfigi_job_results(empty)[0].error_code == "empty_response"


def test_openfigi_429_respects_retry_after() -> None:
    class FakeTransport:
        responses = [
            (429, {"Retry-After": "7"}, b"slow down"),
            (200, {}, b'[{"data":[]}]'),
        ]

        def post(self, payload: bytes) -> tuple[int, dict[str, str], bytes]:
            return self.responses.pop(0)

    elapsed = 0.0
    delays: list[float] = []

    def monotonic() -> float:
        return elapsed

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        delays.append(seconds)
        elapsed += seconds

    batch = fetch_openfigi_mappings(
        ["1234567"],
        FakeTransport(),
        clock=lambda: NOW,
        sleeper=sleep,
        monotonic=monotonic,
    )

    assert batch.requests[0].retry_count == 1
    assert delays == [7.0]
    assert openfigi_job_results(batch.requests[0])[0].error_code == "no_listing"


def test_mapping_vintage_round_trip_rederives_override(tmp_path: Path) -> None:
    exchanges = load_foreign_exchange_config()
    overrides = load_foreign_symbol_overrides()
    batch = OpenFigiMappingBatch(
        NOW.strftime("%Y%m%dT%H%M%S%fZ"),
        NOW,
        (OpenFigiBatch(("BFM0SV9",), b'[{"data":[]}]', 200, None, None, 0),),
    )

    path = write_foreign_symbol_vintage(
        batch,
        {"BFM0SV9": {"EUR"}},
        exchanges,
        overrides,
        tmp_path,
    )
    loaded = load_foreign_symbol_vintage(path, exchanges, overrides)

    assert loaded.frame.iloc[0]["yahoo_symbol"] == "NDA-FI.HE"
    assert loaded.frame.iloc[0]["mapping_rule"] == "override"
    assert (path / "raw/openfigi/batch-0000.json").read_bytes() == b'[{"data":[]}]'


def test_resolved_mapping_vintage_round_trip_records_search_and_identity(
    tmp_path: Path,
) -> None:
    exchanges = load_foreign_exchange_config()
    overrides = load_foreign_symbol_overrides()
    batch = OpenFigiMappingBatch(
        NOW.strftime("%Y%m%dT%H%M%S%fZ"),
        NOW,
        (
            OpenFigiBatch(
                ("1234567",),
                b'[{"data":[{"ticker":"SAP","exchCode":"GY"}]}]',
                200,
                None,
                None,
                0,
            ),
        ),
    )
    base_path = write_foreign_symbol_vintage(
        batch, {"1234567": {"EUR"}}, exchanges, overrides, tmp_path
    )
    base = load_foreign_symbol_vintage(base_path, exchanges, overrides)
    resolved = base.frame.copy()
    resolved.loc[0, "mapping_rule"] = "yahoo_search"
    resolved["identity_ratio"] = "1.02"
    resolved["identity_unchecked"] = "false"
    malformed_query = "SAP AG malformed"
    successful_query = "SAP AG"
    path = write_foreign_symbol_resolution_vintage(
        base_path,
        resolved,
        {
            malformed_query: b'{"quotes":',
            successful_query: b'{"quotes":[{"symbol":"SAP.DE"}]}',
        },
        tmp_path,
        search_statuses={
            malformed_query: "malformed_result",
            successful_query: "success",
        },
    )
    loaded = load_foreign_symbol_vintage(path, exchanges, overrides)

    assert loaded.frame.loc[0, "mapping_rule"] == "yahoo_search"
    assert loaded.frame.loc[0, "identity_ratio"] == "1.02"
    assert loaded.frame.loc[0, "identity_unchecked"] == "false"
    search_requests = loaded.manifest["search_requests"]
    assert isinstance(search_requests, list)
    attempts = {
        str(record["query"]): record
        for record in search_requests
        if isinstance(record, dict)
    }
    assert attempts[malformed_query]["status"] == "malformed_result"
    assert attempts[successful_query]["status"] == "success"


def test_mapping_output_from_job_result_is_deterministic() -> None:
    exchanges = load_foreign_exchange_config()
    overrides = load_foreign_symbol_overrides()
    batch = OpenFigiBatch(
        ("1234567",),
        b'[{"data":[{"ticker":"SAP","exchCode":"GY"}]}]',
        200,
        None,
        None,
        0,
    )

    frame = build_symbol_mapping_frame(
        {"1234567": {"EUR"}}, (batch,), exchanges, overrides
    )

    assert frame.iloc[0]["yahoo_symbol"] == "SAP.DE"
    assert frame.iloc[0]["mapping_rule"] == "unique"
