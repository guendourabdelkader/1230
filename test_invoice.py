import csv
import io
from decimal import Decimal

import pytest
from fastapi import HTTPException

import invoice_agent.main as invoice_main
from invoice_agent.main import (
    Invoice,
    LineItem,
    ProcessedInvoice,
    build_validation_warnings,
    gemini_payload,
    invoice_csv,
)


def test_validation_warns_on_missing_fields_and_total_mismatch():
    invoice = Invoice(subtotal=Decimal("10.00"), tax_total=Decimal("2.00"), total=Decimal("13.00"))

    warnings = build_validation_warnings(invoice)

    assert "Could not identify invoice number." in warnings
    assert "Subtotal plus tax does not match the invoice total." in warnings


def test_validation_accepts_balanced_invoice_and_line_items():
    invoice = Invoice(
        invoice_number="INV-42",
        invoice_date="2026-01-02",
        supplier_name="Example Ltd",
        currency="EUR",
        subtotal=Decimal("10.00"),
        tax_total=Decimal("2.00"),
        total=Decimal("12.00"),
        line_items=[LineItem(description="Service", amount=Decimal("10.00"))],
    )

    assert build_validation_warnings(invoice) == []


def test_csv_exports_invoice_fields_and_escaped_nested_data():
    result = ProcessedInvoice(
        filename="invoice, 42.pdf",
        page_count=1,
        invoice=Invoice(
            invoice_number="INV-42",
            supplier_name="Example Ltd",
            currency="EUR",
            total=Decimal("12.00"),
            line_items=[LineItem(description="Service, support", amount=Decimal("12.00"))],
        ),
        validation_warnings=["Review total"],
    )

    rows = list(csv.DictReader(io.StringIO(invoice_csv(result))))

    assert len(rows) == 1
    assert rows[0]["filename"] == "invoice, 42.pdf"
    assert rows[0]["invoice_number"] == "INV-42"
    assert '"Service, support"' in rows[0]["line_items"]


def test_api_key_is_required_for_invoice_processing(monkeypatch):
    monkeypatch.setattr(invoice_main, "INVOICE_API_KEY", "expected-secret")

    with pytest.raises(HTTPException) as error:
        invoice_main.verify_api_key(None)

    assert error.value.status_code == 401


def test_api_key_must_match_configured_secret(monkeypatch):
    monkeypatch.setattr(invoice_main, "INVOICE_API_KEY", "expected-secret")

    with pytest.raises(HTTPException) as error:
        invoice_main.verify_api_key("wrong-secret")

    assert error.value.status_code == 401


def test_missing_server_api_key_disables_invoice_processing(monkeypatch):
    monkeypatch.setattr(invoice_main, "INVOICE_API_KEY", None)

    with pytest.raises(HTTPException) as error:
        invoice_main.verify_api_key("any-secret")

    assert error.value.status_code == 503


def test_gemini_payload_includes_invoice_images_and_json_mode():
    payload = gemini_payload([b"invoice-image"], "Extract invoice fields.")

    parts = payload["contents"][0]["parts"]
    assert parts[0]["text"].endswith("Extract invoice fields.")
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert parts[1]["inlineData"]["data"] == "aW52b2ljZS1pbWFnZQ=="
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
