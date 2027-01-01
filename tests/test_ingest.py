import hashlib

import pandas as pd
import pytest

from hotel_booking_mlops.data import ingest as ingest_module


def test_calculate_sha256(tmp_path):
    """Check that the SHA-256 checksum is calculated correctly."""

    file_path = tmp_path / "sample.txt"
    content = "hotel booking data"
    file_path.write_text(content, encoding="utf-8")

    expected_checksum = hashlib.sha256(content.encode("utf-8")).hexdigest()

    actual_checksum = ingest_module.calculate_sha256(file_path)

    assert actual_checksum == expected_checksum


def test_verify_source_checksum_accepts_expected_value(monkeypatch):
    """Check that the approved checksum is accepted."""

    expected = "a" * 64
    monkeypatch.setattr(ingest_module, "EXPECTED_SHA256", expected)

    ingest_module.verify_source_checksum(expected)


def test_verify_source_checksum_rejects_modified_file(monkeypatch):
    """Check that an unexpected checksum is rejected."""

    expected = "a" * 64
    actual = "b" * 64

    monkeypatch.setattr(ingest_module, "EXPECTED_SHA256", expected)

    with pytest.raises(ValueError, match="Dataset integrity check failed"):
        ingest_module.verify_source_checksum(actual)


def test_ingestion_works_without_manifest(tmp_path, monkeypatch):
    """Check that ingestion does not depend on a local manifest."""

    input_path = tmp_path / "hotel_bookings.csv"
    manifest_path = tmp_path / "source_manifest.json"

    source = pd.DataFrame(
        [{column: "sample" for column in ingest_module.EXPECTED_COLUMNS}]
    )
    source.to_csv(input_path, index=False)

    checksum = ingest_module.calculate_sha256(input_path)

    monkeypatch.setattr(ingest_module, "EXPECTED_SHA256", checksum)
    monkeypatch.setattr(ingest_module, "MANIFEST_PATH", manifest_path)

    result = ingest_module.ingest_data(input_path)

    assert len(result) == 1
    assert list(result.columns) == ingest_module.EXPECTED_COLUMNS
    assert not manifest_path.exists()
