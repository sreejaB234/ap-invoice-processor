# Autonomous AP & 3-Way Match Engine

Streamlit console for AI-assisted invoice capture and deterministic enterprise AP controls. Invoice runs are recorded in `runs_history.json`; the eight-row `purchase_orders.csv` provides vendor tax IDs, PO and GRN quantities, tax, terms, and ERP coding master data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The console includes six one-click invoice scenarios, PDF upload, raw-text paste, an exception review queue, ERP journal previews, simulated ERP sync, vendor discrepancy drafts, and live PO balances.

For AI-assisted extraction, provide `OPENAI_API_KEY` or `GEMINI_API_KEY` in Streamlit Secrets or the app sidebar. If both are set, OpenAI is selected. Without a key, local text parsing and all sample scenarios continue to work; text-based PDFs are supported through `pypdf`.

## Deploy on Streamlit Community Cloud

Choose this repository, the `main` branch, and `app.py` as the app entry point. Add either API key under the app's Secrets settings to enable AI-assisted invoice extraction.
