import base64

import pandas as pd

from rules import (
    build_gemini_payload,
    find_duplicate,
    line_item_variance,
    prior_billed_quantity,
    quantity_exceeds,
    suggest_purchase_orders,
)


def test_cumulative_received_quantity_includes_booked_runs():
    history = [
        {
            "po_number": "PO-2026-102",
            "status": "AUTO-APPROVED",
            "extracted": {"line_items": [{"qty": 100}]},
        },
        {
            "po_number": "PO-2026-102",
            "status": "NEEDS REVIEW",
            "extracted": {"line_items": [{"qty": 40}]},
        },
        {
            "po_number": "PO-2026-102",
            "status": "REJECTED",
            "extracted": {"line_items": [{"qty": 100}]},
        },
    ]

    prior = prior_billed_quantity(history, "PO-2026-102")

    assert prior == 140
    assert quantity_exceeds(prior, 100, 140)
    assert not quantity_exceeds(prior, 100, 240)
    assert quantity_exceeds(
        prior_billed_quantity(history[:1], "PO-2026-102"), 100, 140
    )


def test_line_item_integrity_checks_variance_and_missing_items():
    assert line_item_variance(
        [{"qty": 10, "unit_price": 10.002}], 100
    ) > 0.01
    assert abs(line_item_variance([{"qty": 1, "unit_price": 100.01}], 100)) <= 0.01
    assert line_item_variance([], 100) is None
    assert line_item_variance([{"qty": 1}], 100) is None


def test_exact_duplicate_is_vendor_scoped_and_normalized():
    history = [
        {
            "invoice_number": " INV-42 ",
            "vendor_tax_id": "12-3456789",
            "status": "AUTO-APPROVED",
        },
        {
            "invoice_number": "INV-99",
            "vendor_tax_id": "98-7654321",
            "status": "AUTO-APPROVED",
        },
        {
            "invoice_number": "INV-77",
            "vendor_tax_id": "12-3456789",
            "status": "REJECTED",
        },
    ]

    match = find_duplicate(
        {"invoice_number": "inv 42", "vendor_tax_id": "123456789"}, history
    )

    assert match["kind"] == "exact"
    assert find_duplicate(
        {"invoice_number": "INV-99", "vendor_tax_id": "12-3456789"}, history
    ) is None
    assert find_duplicate(
        {"invoice_number": "MISSING", "vendor_tax_id": "12-3456789"}, history
    ) is None
    assert find_duplicate(
        {"invoice_number": "INV-42", "vendor_tax_id": "12-3456789"},
        [{"invoice_number": "MISSING", "vendor_tax_id": "12-3456789", "status": "AUTO-APPROVED"}],
    ) is None


def test_renumbered_duplicate_requires_review():
    history = [
        {
            "invoice_number": "ORIGINAL-1",
            "vendor_tax_id": "12-3456789",
            "po_number": "PO-1",
            "total_amount": 100,
            "status": "NEEDS REVIEW",
            "extracted": {"invoice_date": "2026-12-01"},
        }
    ]

    match = find_duplicate(
        {
            "invoice_number": "RENUMBERED-2",
            "vendor_tax_id": "123456789",
            "po_number": "po-1",
            "total_amount": 100.01,
            "invoice_date": "2026-12-01",
        },
        history,
    )

    assert match["kind"] == "possible"
    assert find_duplicate(
        {
            "invoice_number": "RENUMBERED-2",
            "vendor_tax_id": "123456789",
            "po_number": "po-1",
            "total_amount": 100.02,
            "invoice_date": "2026-12-01",
        },
        history,
    ) is None


def test_missing_po_suggestions_match_vendor_and_amount():
    po_data = pd.DataFrame(
        [
            {"po_number": "PO-A", "vendor_tax_id": "12-3456789", "vendor_name": "A", "total_po_amount": 500},
            {"po_number": "PO-B", "vendor_tax_id": "12-3456789", "vendor_name": "A", "total_po_amount": 1000},
            {"po_number": "PO-C", "vendor_tax_id": "98-7654321", "vendor_name": "B", "total_po_amount": 500},
        ]
    )

    candidates = suggest_purchase_orders(
        {"vendor_tax_id": "123456789", "total_amount": 450}, po_data
    )

    assert [candidate["po_number"] for candidate in candidates] == ["PO-A", "PO-B"]
    assert candidates[0]["amount_difference"] == 50


def test_gemini_pdf_request_uses_inline_data_without_temperature():
    payload = build_gemini_payload("Extract invoice", b"sample pdf")
    parts = payload["contents"][0]["parts"]

    assert parts[0] == {"text": "Extract invoice"}
    assert parts[1]["inline_data"]["mime_type"] == "application/pdf"
    assert parts[1]["inline_data"]["data"] == base64.b64encode(b"sample pdf").decode("ascii")
    assert "temperature" not in payload["generationConfig"]
