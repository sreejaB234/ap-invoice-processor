import json
import importlib.util
import sys
import types

import pytest


class FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {"active_page": "Process"}
        self.secrets = {"GEMINI_API_KEY": "test-key"}
        self.sidebar = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def __getattr__(self, name):
        if name in {"markdown", "set_page_config", "divider", "caption", "info", "warning", "code", "dataframe", "write", "rerun"}:
            return lambda *args, **kwargs: None
        if name == "button":
            return lambda *args, **kwargs: False
        if name == "slider":
            return lambda *args, **kwargs: args[2]
        if name == "checkbox":
            return lambda *args, **kwargs: args[1]
        if name == "file_uploader":
            return lambda *args, **kwargs: None
        if name == "selectbox":
            return lambda label, options, **kwargs: options[0]
        if name in {"text_area", "text_input"}:
            return lambda *args, **kwargs: ""
        if name == "columns":
            return lambda count, **kwargs: [self] * count
        if name == "tabs":
            return lambda labels: [self] * len(labels)
        if name == "empty":
            return lambda: self
        if name in {"expander"}:
            return lambda *args, **kwargs: self
        raise AttributeError(name)


@pytest.fixture(scope="module")
def app_module():
    streamlit_stub = FakeStreamlit()
    streamlit_errors = types.ModuleType("streamlit.errors")
    streamlit_errors.StreamlitSecretNotFoundError = type(
        "StreamlitSecretNotFoundError", (Exception,), {}
    )
    openai_stub = types.ModuleType("openai")
    openai_stub.APIError = type("APIError", (Exception,), {})
    openai_stub.OpenAI = object
    pypdf_stub = types.ModuleType("pypdf")
    pypdf_stub.PdfReader = object
    pypdf_errors = types.ModuleType("pypdf.errors")
    pypdf_errors.PdfReadError = type("PdfReadError", (Exception,), {})

    replacements = {
        "streamlit": streamlit_stub,
        "streamlit.errors": streamlit_errors,
        "openai": openai_stub,
        "pypdf": pypdf_stub,
        "pypdf.errors": pypdf_errors,
    }
    previous = {name: sys.modules.get(name) for name in replacements}
    sys.modules.update(replacements)
    spec = importlib.util.spec_from_file_location("invoice_app_test_module", "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for name, original in previous.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
    sys.modules.pop("invoice_app_test_module", None)


class UploadedPdf:
    name = "test-invoice.pdf"

    def getvalue(self):
        return b"%PDF-test"


@pytest.mark.parametrize(
    ("pdf_text", "expected_error"),
    [
        (
            "Vendor: Apex Cloud Logistics\nInvoice Number: TEST-503\nInvoice Date: 2026-12-01\n"
            "Subtotal: 100.00\nTax: 0.00\nTotal: 100.00\n",
            None,
        ),
        ("", "AI reading is temporarily unavailable, please retry"),
    ],
)
def test_pdf_503_retries_then_runs_invoice_path(
    app_module, monkeypatch, tmp_path, pdf_text, expected_error
):
    app = app_module
    app.HISTORY_FILE = tmp_path / "runs_history.json"
    app.history = []
    app.gemini_key = "test-key"
    app.governance_policy = app.DEFAULT_GOVERNANCE_POLICY
    app.learned_rules = {}
    app.st.session_state.clear()
    app.st.session_state["active_page"] = "Process"
    app.st.session_state["latest_run_id"] = "previous-run"
    monkeypatch.setattr(app, "extract_pdf_text", lambda _: pdf_text)
    delays = []
    monkeypatch.setattr(app.time, "sleep", delays.append)
    model_calls = []

    def fail_gemini(prompt, api_key, pdf_bytes, model):
        model_calls.append(model)
        raise app.GeminiAPIError(503)

    monkeypatch.setattr(app, "_gemini_extract", fail_gemini)
    live_updates = []
    pipeline_snapshots = []
    original_render_pipeline = app.render_pipeline

    def capture_pipeline(*args, **kwargs):
        progress = kwargs.get("progress")
        if progress is not None:
            pipeline_snapshots.append(dict(progress))
        return original_render_pipeline(*args, **kwargs)

    monkeypatch.setattr(app, "render_pipeline", capture_pipeline)
    original_start_live_progress = app.start_live_progress

    def capture_progress(container, source=None):
        assert app.st.session_state["latest_run_id"] is None
        update = original_start_live_progress(container, source)

        def capture(stage, outcome, evidence):
            live_updates.append((stage, outcome, evidence))
            update(stage, outcome, evidence)

        return capture

    monkeypatch.setattr(app, "start_live_progress", capture_progress)

    app.process_source("test-invoice.pdf", "PDF upload", uploaded_file=UploadedPdf())

    assert delays[:3] == [2, 4, 8]
    assert model_calls == ["gemini-3.8-flash"] * 4 + ["gemini-3.5-flash-lite"]
    assert len(app.history) == 1
    record = app.history[0]
    assert json.loads(app.HISTORY_FILE.read_text())[0]["run_id"] == record["run_id"]
    assert record["status"] == "NEEDS REVIEW"
    assert app.st.session_state["latest_run_id"] == record["run_id"]
    assert record["checks"][0][1] == ("FAIL" if expected_error else "WARN")
    if expected_error:
        assert record["checks"][0][2] == expected_error
        assert all(
            outcome == "SKIPPED" and "Skipped" in evidence
            for stage, outcome, evidence in live_updates
            if stage != "extraction"
        )
    if expected_error:
        assert "backup parser" not in " ".join(evidence for _, _, evidence in live_updates)
    else:
        assert delays[3:] == [0.6] * 7
        assert any("backup parser was used" in evidence for _, _, evidence in live_updates)
        assert record["extracted"]["vendor_name"] == "Apex Cloud Logistics"
        assert any("Retrying in 2 seconds" in evidence for _, _, evidence in live_updates)
        assert all(
            sum(outcome == "RUNNING" for outcome, _ in snapshot.values()) <= 1
            for snapshot in pipeline_snapshots
        )
        running_stages = [
            next((stage for stage, (outcome, _) in snapshot.items() if outcome == "RUNNING"), None)
            for snapshot in pipeline_snapshots
        ]
        running_stages = [stage for stage in running_stages if stage]
        running_stages = [
            stage
            for index, stage in enumerate(running_stages)
            if index == 0 or stage != running_stages[index - 1]
        ]
        assert running_stages == [
            "extraction",
            "integrity",
            "duplicate",
            "vendor",
            "three_way",
            "tax_terms",
            "erp_coding",
            "decision",
        ]


def test_headline_reasons_prioritize_po_match_and_overbilling(app_module):
    app = app_module
    missing_po = {
        "status": "NEEDS REVIEW",
        "extracted": {},
        "details": {"candidate_purchase_orders": [{"po_number": "PO-2026-104"}]},
    }
    assert app.build_verdict_reason(missing_po) == (
        "No PO number on the invoice. Likely match: PO-2026-104"
    )

    overbilled = {
        "status": "REJECTED",
        "extracted": {"po_number": "PO-2026-102"},
        "details": {
            "issues": [
                "Possible duplicate: same vendor, PO, amount, and invoice date under a different invoice number.",
                "Cumulative invoice billing exceeds PO ceiling by $250.00.",
            ]
        },
    }
    reason = app.build_verdict_reason(overbilled)
    assert reason.startswith("Blocked: Cumulative invoice billing exceeds PO ceiling")
    assert reason.index("Possible duplicate") > reason.index("Blocked:")


def test_missing_po_tax_warning_is_not_repeated(app_module):
    app = app_module
    extracted = {
        "invoice_number": "MISSING-PO",
        "vendor_name": "Northstar Office Supply",
        "vendor_tax_id": "33-4445555",
        "invoice_date": "2026-12-01",
        "po_number": None,
        "subtotal": 100,
        "tax": 0,
        "tax_rate_pct": None,
        "total_amount": 100,
        "line_items": [{"qty": 1, "unit_price": 100}],
    }
    _, checks, _, _ = app.validate_invoice(extracted, app.po_df, [])
    tax_detail = next(detail for name, _, detail in checks if name == "5. Tax Rate & Payment Terms")
    assert tax_detail.count("Audit unavailable without a matched PO.") == 1


def test_vendor_email_uses_only_flagged_checks_and_skips_matched_unit_price(app_module):
    app = app_module
    record = {
        "invoice_number": "INV-1",
        "vendor_name": "Vendor One",
        "extracted": {"po_number": "PO-1"},
        "checks": [
            ("4. 3-Way Match & Price Drift", "PASS", "Unit-price drift +0.00% is within limit."),
            (
                "5. Tax Rate & Payment Terms",
                "WARN",
                "PO tax 7.00%; invoice tax 0.00%; tax amount variance $7.00.",
            ),
            ("3. Vendor Compliance & Tax ID", "PASS", "Approved vendor and tax ID verified."),
        ],
    }
    email = app.build_vendor_notice(record)
    assert "correct the tax rate and tax amount" in email
    assert "unit price" not in email
    assert "Approved vendor" not in email


def test_vendor_email_does_not_report_passed_tax_when_terms_are_flagged(app_module):
    app = app_module
    record = {
        "invoice_number": "INV-2",
        "vendor_name": "Vendor Two",
        "extracted": {"po_number": "PO-2"},
        "checks": [
            (
                "5. Tax Rate & Payment Terms",
                "WARN",
                "Tax rate 0.00% matches PO rate. Payment terms shortened from Net 30 to Net 7.",
            ),
        ],
    }
    email = app.build_vendor_notice(record)
    assert "correct the payment terms" in email
    assert "tax rate" not in email


@pytest.mark.parametrize(
    "duplicate_check",
    [
        ("FAIL", "Invoice INV-1 already exists for this vendor as INV-0."),
        ("WARN", "Possible duplicate of INV-0: same vendor, PO, amount, and date."),
    ],
)
def test_duplicate_vendor_notification_is_internal_only(app_module, duplicate_check):
    app = app_module
    outcome, detail = duplicate_check
    record = {
        "invoice_number": "INV-1",
        "vendor_name": "Vendor One",
        "extracted": {"po_number": "PO-1"},
        "checks": [
            ("2. Duplicate & Split-Invoice Ledger", outcome, detail),
            ("5. Tax Rate & Payment Terms", "WARN", "Tax rate differs."),
        ],
    }
    assert app.build_vendor_notice(record) is None
    assert app.vendor_escalation_note(record) == (
        "Internal note: Verify this invoice against the earlier invoice."
    )


def test_missing_po_vendor_email_asks_once_with_requested_wording(app_module):
    app = app_module
    record = {
        "invoice_number": "INV-1",
        "vendor_name": "Vendor One",
        "extracted": {"po_number": None},
        "checks": [
            (
                "2. Duplicate & Split-Invoice Ledger",
                "WARN",
                "No exact or possible duplicate found. PO (missing) was not found.",
            ),
            (
                "1. Schema & Math Integrity",
                "WARN",
                "Missing required invoice fields or invalid invoice date.",
            ),
        ],
    }
    email = app.build_vendor_notice(record)
    assert email.count("Please send us the purchase order number for this invoice.") == 1
    assert "correct purchase order number" not in email
    assert "provide the purchase order number" not in email
