# Autonomous AP & 3-Way Match Engine

Streamlit console for AI-assisted invoice capture and deterministic enterprise AP controls. Invoice runs are recorded in `runs_history.json`; the eight-row `purchase_orders.csv` provides vendor tax IDs, PO and GRN quantities, tax, terms, and ERP coding master data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The interface has three pages: Process for PDF/scenario/text input and the live decision timeline, Dashboard for metrics and searchable run history, and Purchase Orders for searchable master data and booked balances. Processed invoices include a source preview, PO/receipt/invoice comparison, audit trail, and vendor email draft.

For AI-assisted extraction, configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in Streamlit Secrets. PDF uploads use Gemini inline PDF data when `GEMINI_API_KEY` is configured; `GEMINI_MODEL` optionally selects the Gemini model and defaults to `gemini-3.8-flash`. Temporary Gemini errors are retried three times before trying `GEMINI_FALLBACK_MODEL` (default `gemini-3.5-flash-lite`). If both Gemini models fail, readable PDF text uses the local parser; scans without text are sent to review. Without keys, pasted text, text-based PDFs, and built-in scenarios use the local parser.

Generate the sample PDFs with `python scripts/generate_samples.py`. The `samples/` files cover a clean match, both invoices in a split delivery that exceeds the received quantity, a unit-price increase, a renumbered duplicate, and an image-only scan with no PO number.

## Process map and rule assumptions

**PDF/text input → field extraction → deterministic validation → recorded decision.** Gemini (when configured) and the local parser only extract invoice fields; Python rules make every approval, review, or block decision. A run is written to `runs_history.json`, and learned vendor exceptions are kept separately in `learned_rules.json`.

- **Cumulative quantities:** quantities on prior `AUTO-APPROVED` and `NEEDS REVIEW` runs for the same PO count as billed. The current invoice plus those quantities must not exceed the ordered quantity or (under the strict GRN policy) quantity received. Rejected runs do not consume either limit.
- **Line items:** at least one usable line item is required; the sum of quantity × unit price must match subtotal within $0.01.
- **Duplicates:** invoice numbers are compared case-insensitively after removing punctuation and whitespace, scoped by normalized vendor tax ID. A matching booked run is blocked. Same tax ID, PO, invoice date, and amount within $0.01 under another number is only a possible duplicate and goes to review. Only approved and review runs are compared; missing invoice numbers are ignored.
- **Missing PO:** suggestions require the same normalized vendor tax ID and an invoice amount no greater than the PO total, then rank by closeness to that total. A suggestion is never assigned automatically; a missing PO always goes to review.
- **Other existing controls:** vendor approval/tax ID, PO ceiling, price tolerance, tax, and payment terms remain Python-side checks. Learned exceptions can adjust only the existing eligible price and term checks; they do not override the quantity, duplicate, or line-item rules.

## Deploy on Streamlit Community Cloud

Choose this repository, the `main` branch, and `app.py` as the app entry point. Add either API key under the app's Secrets settings to enable AI-assisted invoice extraction.
