import base64
import re


BOOKED_STATUSES = {"AUTO-APPROVED", "NEEDS REVIEW"}
MONEY_TOLERANCE = 0.01


def normalize_identifier(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def line_item_subtotal(line_items):
    if not isinstance(line_items, list) or not line_items:
        return None
    usable_items = [
        item
        for item in line_items
        if isinstance(item, dict)
        and _is_number(item.get("qty"))
        and _is_number(item.get("unit_price"))
    ]
    if not usable_items:
        return None
    return sum(
        _number(item.get("qty")) * _number(item.get("unit_price"))
        for item in usable_items
    )


def line_item_variance(line_items, subtotal):
    line_subtotal = line_item_subtotal(line_items)
    if line_subtotal is None or subtotal is None:
        return None
    return round(line_subtotal - _number(subtotal), 2)


def prior_billed_quantity(history, po_number):
    return sum(
        sum(
            _number(item.get("qty"))
            for item in (record.get("extracted") or {}).get("line_items", [])
            if isinstance(item, dict)
        )
        for record in history
        if str(record.get("po_number") or "") == str(po_number or "")
        and record.get("status") in BOOKED_STATUSES
    )


def quantity_exceeds(prior_quantity, current_quantity, limit):
    return _number(prior_quantity) + _number(current_quantity) > _number(limit)


def build_gemini_payload(prompt, pdf_bytes=None):
    parts = [{"text": prompt}]
    if pdf_bytes is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "application/pdf",
                    "data": base64.b64encode(pdf_bytes).decode("ascii"),
                }
            }
        )
    return {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json"},
    }


def find_duplicate(extracted, history, money_tolerance=MONEY_TOLERANCE):
    invoice_number = _invoice_number(extracted.get("invoice_number"))
    tax_id = normalize_identifier(extracted.get("vendor_tax_id"))
    if not invoice_number or not tax_id:
        return None

    po_number = str(extracted.get("po_number") or "").strip().casefold()
    invoice_date = str(extracted.get("invoice_date") or "").strip()
    total = _number(extracted.get("total_amount"))
    for record in history:
        if record.get("status") not in BOOKED_STATUSES:
            continue
        prior_number = _invoice_number(record.get("invoice_number"))
        prior_tax_id = normalize_identifier(record.get("vendor_tax_id"))
        if not prior_number or not prior_tax_id:
            continue
        if prior_tax_id != tax_id:
            continue
        if prior_number == invoice_number:
            return {"kind": "exact", "record": record}
        prior_extracted = record.get("extracted") or {}
        prior_po = str(record.get("po_number") or "").strip().casefold()
        prior_date = str(prior_extracted.get("invoice_date") or "").strip()
        if (
            po_number
            and po_number == prior_po
            and invoice_date
            and invoice_date == prior_date
            and round(abs(total - _number(record.get("total_amount"))), 2) <= money_tolerance
        ):
            return {"kind": "possible", "record": record}
    return None


def suggest_purchase_orders(extracted, po_df, limit=3):
    tax_id = normalize_identifier(extracted.get("vendor_tax_id"))
    if not tax_id:
        return []
    amount = _number(extracted.get("total_amount"))
    candidates = []
    for _, row in po_df.iterrows():
        if normalize_identifier(row.get("vendor_tax_id")) != tax_id:
            continue
        po_amount = _number(row.get("total_po_amount"))
        if amount > po_amount + MONEY_TOLERANCE:
            continue
        candidates.append(
            {
                "po_number": str(row.get("po_number") or ""),
                "vendor_name": str(row.get("vendor_name") or ""),
                "po_amount": po_amount,
                "amount_difference": round(po_amount - amount, 2),
            }
        )
    return sorted(candidates, key=lambda candidate: candidate["amount_difference"])[:limit]


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _is_number(value):
    try:
        float(value)
        return value is not None
    except (TypeError, ValueError):
        return False


def _invoice_number(value):
    normalized = normalize_identifier(value)
    return "" if normalized in {"missing", "none", "null"} else normalized
