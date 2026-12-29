# AP Invoice Processor

Streamlit app for extracting invoice fields with OpenAI or Gemini and validating them against `purchase_orders.csv`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

For live PDF extraction, provide `OPENAI_API_KEY` or `GEMINI_API_KEY` in Streamlit Secrets or the app sidebar. If both are set, OpenAI is selected. The built-in sample runner works without an API key and can also download four sample invoice text files.

## Deploy on Streamlit Community Cloud

Choose this repository, the `main` branch, and `app.py` as the app entry point. Add either API key under the app's Secrets settings to enable live PDF extraction.
