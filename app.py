import html
import io
import json
import os
import zipfile
from datetime import datetime
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from openai import OpenAI
from pypdf import PdfReader

st.set_page_config(page_title="AP Invoice Audit Engine", layout="wide")

HISTORY_FILE = "runs_history.json"
PO_FILE = "purchase_orders.csv"

SAMPLE_INVOICES = [
    {
        "title": "Approved invoice",
        "filename": "sample_approved_invoice.txt",
        "text": (
            "INVOICE\nVendor: Apex Cloud Logistics\nInvoice Number: DEMO-2026-001\n"
            "Invoice Date: 2026-12-01\nPO Number: PO-2026-101\n"
            "Subtotal: $4,500.00\nTax: $0.00\nTotal Amount: $4,500.00"
        ),
        "payload": {
            "vendor_name": "Apex Cloud Logistics",
            "invoice_number": "DEMO-2026-001",
            "invoice_date": "2026-12-01",
            "po_number": "PO-2026-101",
            "subtotal": 4500.0,
            "tax": 0.0,
            "total_amount": 4500.0,
            "line_items": [
                {
                    "description": "Enterprise Freight Routing License",
                    "qty": 10,
                    "unit_price": 450.0,
                }
            ],
        },
    },
    {
        "title": "Vendor mismatch",
        "filename": "sample_vendor_mismatch.txt",
        "text": (
            "INVOICE\nVendor: Example Office Goods\nInvoice Number: DEMO-2026-002\n"
            "Invoice Date: 2026-12-02\nPO Number: PO-2026-102\n"
            "Subtotal: $6,000.00\nTax: $0.00\nTotal Amount: $6,000.00"
        ),
        "payload": {
            "vendor_name": "Example Office Goods",
            "invoice_number": "DEMO-2026-002",
            "invoice_date": "2026-12-02",
            "po_number": "PO-2026-102",
            "subtotal": 6000.0,
            "tax": 0.0,
            "total_amount": 6000.0,
            "line_items": [
                {
                    "description": "Corrugated Thermal Containers",
                    "qty": 500,
                    "unit_price": 12.0,
                }
            ],
        },
    },
    {
        "title": "Unapproved vendor",
        "filename": "sample_unapproved_vendor.txt",
        "text": (
            "INVOICE\nVendor: Unverified Global Traders\nInvoice Number: DEMO-2026-003\n"
            "Invoice Date: 2026-12-03\nPO Number: PO-2026-105\n"
            "Subtotal: $1,500.00\nTax: $0.00\nTotal Amount: $1,500.00"
        ),
        "payload": {
            "vendor_name": "Unverified Global Traders",
            "invoice_number": "DEMO-2026-003",
            "invoice_date": "2026-12-03",
            "po_number": "PO-2026-105",
            "subtotal": 1500.0,
            "tax": 0.0,
            "total_amount": 1500.0,
            "line_items": [
                {"description": "Bulk Pallets", "qty": 100, "unit_price": 15.0}
            ],
        },
    },
    {
        "title": "Over-tolerance invoice",
        "filename": "sample_over_tolerance_invoice.txt",
        "text": (
            "INVOICE\nVendor: Meridian Security Systems\nInvoice Number: DEMO-2026-004\n"
            "Invoice Date: 2026-12-04\nPO Number: PO-2026-103\n"
            "Subtotal: $5,600.00\nTax: $0.00\nTotal Amount: $5,600.00"
        ),
        "payload": {
            "vendor_name": "Meridian Security Systems",
            "invoice_number": "DEMO-2026-004",
            "invoice_date": "2026-12-04",
            "po_number": "PO-2026-103",
            "subtotal": 5600.0,
            "tax": 0.0,
            "total_amount": 5600.0,
            "line_items": [
                {
                    "description": "Biometric Dock Scanners",
                    "qty": 4,
                    "unit_price": 1400.0,
                }
            ],
        },
    },
]


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []


def save_history(records):
    with open(HISTORY_FILE, "w") as f:
        json.dump(records, f, indent=2)


def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def llm_extract_invoice(raw_text, provider, api_key):
    prompt = f"""
    Extract structured invoice fields from the raw invoice text below.
    Return ONLY valid JSON with keys:
    - vendor_name (string or null)
    - invoice_number (string or null)
    - invoice_date (string or null)
    - po_number (string or null)
    - subtotal (float or null)
    - tax (float or 0.0)
    - total_amount (float or null)
    - line_items (list of objects with description, qty, unit_price)

    Raw Invoice Text:
    {raw_text}
    """

    if provider == "openai":
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("OpenAI returned an empty invoice extraction.")
        return json.loads(content)

    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent",
        data=json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 0,
                },
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Gemini API request failed with HTTP {exc.code}.") from exc

    parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = "".join(part.get("text", "") for part in parts)
    if not content:
        raise ValueError("Gemini returned an empty invoice extraction.")
    return json.loads(content)


def validate_invoice(extracted, po_df, history):
    checks = []

    inv_num = extracted.get("invoice_number")
    po_num = extracted.get("po_number")
    vendor = (extracted.get("vendor_name") or "").strip()
    total = extracted.get("total_amount")

    if not inv_num or total is None:
        checks.append(
            ("Mandatory Fields", "FAIL", "Missing invoice number or total amount.")
        )
        return (
            "REJECTED",
            checks,
            "Critical fields (Invoice Number or Total Amount) could not be verified.",
        )
    checks.append(("Mandatory Fields", "PASS", f"Invoice #{inv_num} | Total ${total:,.2f}"))

    past_ids = {r["invoice_number"] for r in history if r["status"] != "REJECTED"}
    if inv_num in past_ids:
        checks.append(("Duplicate Detection", "FAIL", f"Invoice #{inv_num} already processed."))
        return (
            "REJECTED",
            checks,
            f"Duplicate submission blocked: Invoice #{inv_num} already exists in ledger.",
        )
    checks.append(("Duplicate Detection", "PASS", "No prior ledger entry found."))

    po_match = po_df[po_df["po_number"] == po_num]
    if po_match.empty:
        checks.append(("PO Lookup", "FAIL", f"PO '{po_num}' not found in procurement system."))
        return (
            "NEEDS REVIEW",
            checks,
            f"Unmatched PO reference ({po_num}). Routed to AP specialist.",
        )

    po_row = po_match.iloc[0]
    if not bool(po_row["approved_vendor"]):
        checks.append(("Vendor Compliance", "FAIL", f"{vendor} is flagged as unapproved."))
        return "REJECTED", checks, f"Compliance block: {vendor} is not an approved vendor."

    if vendor.lower() != str(po_row["vendor_name"]).lower():
        checks.append(
            (
                "Vendor Match",
                "FAIL",
                f"Invoice vendor '{vendor}' != PO vendor '{po_row['vendor_name']}'.",
            )
        )
        return "NEEDS REVIEW", checks, "Vendor name mismatch between invoice and purchase order."
    checks.append(("Vendor & PO Match", "PASS", f"Matched {vendor} against {po_num}."))

    prior_billed = sum(
        r["total_amount"]
        for r in history
        if r["po_number"] == po_num
        and r["status"] in ("AUTO-APPROVED", "NEEDS REVIEW")
    )
    cumulative_total = prior_billed + float(total)
    po_total = float(po_row["total_po_amount"])
    variance_pct = ((cumulative_total - po_total) / po_total) * 100

    if prior_billed > 0:
        checks.append(
            (
                "Split-Invoice Ledger",
                "INFO",
                f"Prior billed: ${prior_billed:,.2f} + Current: ${total:,.2f} "
                f"= ${cumulative_total:,.2f}",
            )
        )

    if variance_pct <= 2.0:
        checks.append(
            (
                "Tolerance Check (<=2%)",
                "PASS",
                f"Cumulative variance is {variance_pct:+.2f}% vs PO (${po_total:,.2f}).",
            )
        )
        status = "AUTO-APPROVED"
        summary = (
            f"3-way check passed within 2% tolerance ({variance_pct:+.2f}% variance). "
            "Ready for ERP payout."
        )
    elif variance_pct <= 10.0:
        checks.append(
            (
                "Tolerance Check (<=2%)",
                "WARN",
                f"Variance {variance_pct:+.2f}% exceeds 2% auto-approval cap.",
            )
        )
        status = "NEEDS REVIEW"
        summary = (
            f"Held for AP review: Cumulative billing (${cumulative_total:,.2f}) "
            f"exceeds PO (${po_total:,.2f}) by {variance_pct:.2f}%."
        )
    else:
        checks.append(
            (
                "Tolerance Check (<=2%)",
                "FAIL",
                f"Variance {variance_pct:+.2f}% exceeds 10% hard ceiling.",
            )
        )
        status = "REJECTED"
        summary = (
            f"Rejected: Billing exceeds PO total by {variance_pct:.2f}%, "
            "violating procurement cap."
        )

    return status, checks, summary


def render_status_badge(status):
    classes = {
        "AUTO-APPROVED": "approved",
        "NEEDS REVIEW": "review",
        "REJECTED": "rejected",
    }
    css_class = classes.get(status, "review")
    st.markdown(
        f'<span class="status-badge {css_class}">{html.escape(status)}</span>',
        unsafe_allow_html=True,
    )


def render_audit_trail(checks):
    outcome_classes = {"PASS": "pass", "WARN": "warn", "FAIL": "fail", "INFO": "info"}
    with st.expander("Rule-by-rule audit trail", expanded=True):
        for rule_name, outcome, detail in checks:
            css_class = outcome_classes.get(outcome, "info")
            st.markdown(
                '<div class="audit-row">'
                f'<strong>{html.escape(rule_name)}</strong>'
                f'<span class="audit-outcome {css_class}">{html.escape(outcome)}</span>'
                f'<span class="audit-detail">{html.escape(detail)}</span>'
                "</div>",
                unsafe_allow_html=True,
            )


def create_sample_invoice_bundle():
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for invoice in SAMPLE_INVOICES:
            archive.writestr(invoice["filename"], invoice["text"])
    return bundle.getvalue()


st.markdown(
    """
    <style>
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .approved, .pass { color: #116329; background: #dafbe1; }
    .review, .warn { color: #7d4e00; background: #fff1c2; }
    .rejected, .fail { color: #a40e26; background: #ffebe9; }
    .info { color: #0550ae; background: #ddf4ff; }
    .audit-row {
        display: grid;
        grid-template-columns: minmax(10rem, 1.2fr) auto minmax(12rem, 3fr);
        align-items: start;
        gap: 0.75rem;
        padding: 0.65rem 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.2);
    }
    .audit-outcome {
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .audit-detail { color: inherit; opacity: 0.82; }
    @media (max-width: 640px) {
        .audit-row { grid-template-columns: 1fr auto; }
        .audit-detail { grid-column: 1 / -1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Accounts Payable — Automated Invoice Decision Engine")
st.caption("Deterministic 3-way PO validation with structured AI document extraction")


def read_secret(name):
    try:
        return str(st.secrets.get(name, "") or "").strip()
    except StreamlitSecretNotFoundError:
        return ""


openai_key = read_secret("OPENAI_API_KEY")
gemini_key = read_secret("GEMINI_API_KEY")
if not openai_key:
    openai_key = st.sidebar.text_input(
        "OpenAI API Key", type="password", key="openai_api_key"
    ).strip()
if not gemini_key:
    gemini_key = st.sidebar.text_input(
        "Gemini API Key", type="password", key="gemini_api_key"
    ).strip()

if openai_key:
    provider, api_key = "openai", openai_key
elif gemini_key:
    provider, api_key = "gemini", gemini_key
else:
    provider, api_key = None, ""

if openai_key and gemini_key:
    st.sidebar.caption("Both keys are configured; OpenAI is selected.")
elif provider:
    st.sidebar.caption(f"Using {provider.title()} for invoice extraction.")
else:
    st.sidebar.caption("Add an OpenAI or Gemini key in Streamlit Secrets or this sidebar.")

po_df = pd.read_csv(PO_FILE)
history = load_history()

tab1, tab2, tab3 = st.tabs(
    ["1. Live Invoice Processor", "2. Run History & Audit Log", "3. Active Purchase Orders"]
)

with tab1:
    with st.expander("Try the app without uploading files", expanded=False):
        st.write(
            "Run four built-in scenarios instantly, or download the sample invoice "
            "texts. These demos use the same deterministic PO rules and do not need an AI key."
        )
        st.download_button(
            "Download all 4 sample invoices",
            data=create_sample_invoice_bundle(),
            file_name="sample_invoices.zip",
            mime="application/zip",
        )
        if st.button("Run all 4 sample invoices", type="secondary"):
            for sample in SAMPLE_INVOICES:
                sample_status, sample_checks, sample_summary = validate_invoice(
                    sample["payload"], po_df, []
                )
                st.markdown(f"**{sample['title']}**")
                render_status_badge(sample_status)
                st.write(sample_summary)
                render_audit_trail(sample_checks)
            st.caption("Sample runs are demonstrations and are not added to the audit ledger.")

    uploaded = st.file_uploader("Upload Vendor Invoice (PDF)", type=["pdf"])
    if uploaded and st.button("Run Automated Validation", type="primary"):
        if not api_key:
            st.error(
                "Add an OPENAI_API_KEY or GEMINI_API_KEY in Streamlit Secrets or the sidebar."
            )
            st.stop()

        with st.status("Executing AP Pipeline...", expanded=True) as stage:
            st.write("Stage 1: Extracting raw text from PDF...")
            raw_text = extract_pdf_text(uploaded)

            st.write(f"Stage 2: Extracting invoice fields with {provider.title()}...")
            extracted = llm_extract_invoice(raw_text, provider, api_key)

            st.write("Stage 3: Running deterministic PO and compliance rules...")
            status, checks, summary = validate_invoice(extracted, po_df, history)
            stage.update(label=f"Pipeline Complete — Decision: {status}", state="complete")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Decision & Reasoning")
            render_status_badge(status)
            st.write(summary)
            render_audit_trail(checks)

        with col2:
            st.subheader("Extracted Invoice Payload")
            st.json(extracted)

        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": uploaded.name,
            "invoice_number": extracted.get("invoice_number") or "MISSING",
            "vendor_name": extracted.get("vendor_name") or "UNKNOWN",
            "po_number": extracted.get("po_number") or "NONE",
            "total_amount": float(extracted.get("total_amount") or 0.0),
            "status": status,
            "reasoning": summary,
        }
        history.insert(0, record)
        save_history(history)

with tab2:
    st.subheader("Audit Ledger & Throughput Metrics")
    if history:
        df_hist = pd.DataFrame(history)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Invoices Processed", len(df_hist))
        auto_rate = (df_hist["status"] == "AUTO-APPROVED").mean() * 100
        c2.metric("Straight-Through Rate", f"{auto_rate:.0f}%")
        c3.metric(
            "Escalated / Rejected",
            int((df_hist["status"] != "AUTO-APPROVED").sum()),
        )
        st.dataframe(df_hist, use_container_width=True)
        if st.button("Reset Demo Ledger"):
            save_history([])
            st.rerun()
    else:
        st.info("No runs logged yet. Upload an invoice in Tab 1 to populate the audit trail.")

with tab3:
    st.subheader("ERP Purchase Order Reference Table")
    st.dataframe(po_df, use_container_width=True)
