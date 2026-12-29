import json
import os
from datetime import datetime
import pandas as pd
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader

st.set_page_config(page_title="AP Invoice Audit Engine", layout="wide")

HISTORY_FILE = "runs_history.json"
PO_FILE = "purchase_orders.csv"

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

def llm_extract_invoice(raw_text, api_key):
    client = OpenAI(api_key=api_key)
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
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(resp.choices[0].message.content)

def validate_invoice(extracted, po_df, history):
    checks = []
    reasons = []

    inv_num = extracted.get("invoice_number")
    po_num = extracted.get("po_number")
    vendor = (extracted.get("vendor_name") or "").strip()
    total = extracted.get("total_amount")

    # Rule 1: Mandatory Fields Check
    if not inv_num or total is None:
        checks.append(("Mandatory Fields", "FAIL", "Missing invoice number or total amount."))
        return "REJECTED", checks, "Critical fields (Invoice Number or Total Amount) could not be verified."
    checks.append(("Mandatory Fields", "PASS", f"Invoice #{inv_num} | Total ${total:,.2f}"))

    # Rule 2: Duplicate Invoice Check
    past_ids = {r["invoice_number"] for r in history if r["status"] != "REJECTED"}
    if inv_num in past_ids:
        checks.append(("Duplicate Detection", "FAIL", f"Invoice #{inv_num} already processed."))
        return "REJECTED", checks, f"Duplicate submission blocked: Invoice #{inv_num} already exists in ledger."
    checks.append(("Duplicate Detection", "PASS", "No prior ledger entry found."))

    # Rule 3: PO Existence & Vendor Match
    po_match = po_df[po_df["po_number"] == po_num]
    if po_match.empty:
        checks.append(("PO Lookup", "FAIL", f"PO '{po_num}' not found in procurement system."))
        return "NEEDS REVIEW", checks, f"Unmatched PO reference ({po_num}). Routed to AP specialist."

    po_row = po_match.iloc[0]
    if not bool(po_row["approved_vendor"]):
        checks.append(("Vendor Compliance", "FAIL", f"{vendor} is flagged as unapproved."))
        return "REJECTED", checks, f"Compliance block: {vendor} is not an approved vendor."

    if vendor.lower() != str(po_row["vendor_name"]).lower():
        checks.append(("Vendor Match", "FAIL", f"Invoice vendor '{vendor}' != PO vendor '{po_row['vendor_name']}'."))
        return "NEEDS REVIEW", checks, "Vendor name mismatch between invoice and purchase order."
    checks.append(("Vendor & PO Match", "PASS", f"Matched {vendor} against {po_num}."))

    # Rule 4: Cumulative Split-Invoice & Tolerance Logic
    prior_billed = sum(
        r["total_amount"] for r in history
        if r["po_number"] == po_num and r["status"] in ("AUTO-APPROVED", "NEEDS REVIEW")
    )
    cumulative_total = prior_billed + float(total)
    po_total = float(po_row["total_po_amount"])
    variance_pct = ((cumulative_total - po_total) / po_total) * 100

    if prior_billed > 0:
        checks.append(("Split-Invoice Ledger", "INFO", f"Prior billed: ${prior_billed:,.2f} + Current: ${total:,.2f} = ${cumulative_total:,.2f}"))

    if variance_pct <= 2.0:
        checks.append(("Tolerance Check (<=2%)", "PASS", f"Cumulative variance is {variance_pct:+.2f}% vs PO (${po_total:,.2f})."))
        status = "AUTO-APPROVED"
        summary = f"3-way check passed within 2% tolerance ({variance_pct:+.2f}% variance). Ready for ERP payout."
    elif variance_pct <= 10.0:
        checks.append(("Tolerance Check (<=2%)", "WARN", f"Variance {variance_pct:+.2f}% exceeds 2% auto-approval cap."))
        status = "NEEDS REVIEW"
        summary = f"Held for AP review: Cumulative billing (${cumulative_total:,.2f}) exceeds PO (${po_total:,.2f}) by {variance_pct:.2f}%."
    else:
        checks.append(("Tolerance Check (<=2%)", "FAIL", f"Variance {variance_pct:+.2f}% exceeds 10% hard ceiling."))
        status = "REJECTED"
        summary = f"Rejected: Billing exceeds PO total by {variance_pct:.2f}%, violating procurement cap."

    return status, checks, summary

st.title("Accounts Payable — Automated Invoice Decision Engine")
st.caption("Deterministic 3-way PO validation + structured LLM document extraction")

api_key = st.secrets.get("OPENAI_API_KEY", "") or st.sidebar.text_input("OpenAI API Key", type="password")
po_df = pd.read_csv(PO_FILE)
history = load_history()

tab1, tab2, tab3 = st.tabs(["1. Live Invoice Processor", "2. Run History & Audit Log", "3. Active Purchase Orders"])

with tab1:
    uploaded = st.file_uploader("Upload Vendor Invoice (PDF)", type=["pdf"])
    if uploaded and st.button("Run Automated Validation", type="primary"):
        if not api_key:
            st.error("Add your OpenAI API key in Streamlit Secrets or the left sidebar.")
            st.stop()

        with st.status("Executing AP Pipeline...", expanded=True) as stage:
            st.write("Stage 1: Extracting raw text from PDF...")
            raw_text = extract_pdf_text(uploaded)

            st.write("Stage 2: Parsing unstructured fields into schema...")
            extracted = llm_extract_invoice(raw_text, api_key)

            st.write("Stage 3: Running deterministic PO & compliance rules...")
            status, checks, summary = validate_invoice(extracted, po_df, history)
            stage.update(label=f"Pipeline Complete — Decision: {status}", state="complete")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Decision & Reasoning")
            if status == "AUTO-APPROVED":
                st.success(f"**{status}** — {summary}")
            elif status == "NEEDS REVIEW":
                st.warning(f"**{status}** — {summary}")
            else:
                st.error(f"**{status}** — {summary}")

            for rule_name, outcome, detail in checks:
                st.markdown(f"- **{rule_name}** `[{outcome}]`: {detail}")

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
        c3.metric("Escalated / Rejected", int((df_hist["status"] != "AUTO-APPROVED").sum()))
        st.dataframe(df_hist, use_container_width=True)
        if st.button("Reset Demo Ledger"):
            save_history([])
            st.rerun()
    else:
        st.info("No runs logged yet. Upload an invoice in Tab 1 to populate the audit trail.")

with tab3:
    st.subheader("ERP Purchase Order Reference Table")
    st.dataframe(po_df, use_container_width=True)
