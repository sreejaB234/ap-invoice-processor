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
    monkeypatch.setattr(app, "extract_pdf_text", lambda _: pdf_text)
    delays = []
    monkeypatch.setattr(app.time, "sleep", delays.append)
    model_calls = []

    def fail_gemini(prompt, api_key, pdf_bytes, model):
        model_calls.append(model)
        raise app.GeminiAPIError(503)

    monkeypatch.setattr(app, "_gemini_extract", fail_gemini)
    live_updates = []
    original_start_live_progress = app.start_live_progress

    def capture_progress(container, source=None):
        update = original_start_live_progress(container, source)

        def capture(stage, outcome, evidence):
            live_updates.append((stage, outcome, evidence))
            update(stage, outcome, evidence)

        return capture

    monkeypatch.setattr(app, "start_live_progress", capture_progress)

    app.process_source("test-invoice.pdf", "PDF upload", uploaded_file=UploadedPdf())

    assert delays == [2, 4, 8]
    assert model_calls == ["gemini-3.8-flash"] * 4 + ["gemini-3.5-flash-lite"]
    assert len(app.history) == 1
    record = app.history[0]
    assert json.loads(app.HISTORY_FILE.read_text())[0]["run_id"] == record["run_id"]
    assert record["status"] == "NEEDS REVIEW"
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
        assert any("backup parser was used" in evidence for _, _, evidence in live_updates)
        assert record["extracted"]["vendor_name"] == "Apex Cloud Logistics"
        assert any("Retrying in 2 seconds" in evidence for _, _, evidence in live_updates)
