# STOCK MARKET EDUCATE BY AI

An educational Streamlit web app for exploring **Indian (NSE / BSE)** and **Global** stocks by company name, visualizing historical price trends and moving averages, and learning how a chronological `LogisticRegression` classifier estimates next-day direction.

> **Educational Demonstration Only:** This project is strictly for learning. It is **not** investment or trading advice, and stock price predictions are inherently uncertain.

## Features

- **India & Global Stock Search by Name:** Filter by region (`India`, `United States`, `Europe & UK`, `Asia-Pacific`, `Canada & Latin America`) and search companies by name or symbol via `yfinance`.
- **Leak-Free Past-Only Indicators:** Computes 1-day & 5-day returns, 5-day & 20-day moving averages, 20-day volatility, and daily volume change strictly from past and current trading days.
- **Chronological 80/20 Evaluation:** Trains `LogisticRegression` on the oldest 80% of days and evaluates on the newest 20% (`shuffle=False`) against a majority-class baseline.
- **Interactive Visuals:** Luxury dark-themed `matplotlib` charts for accuracy comparison, Bull vs. Bear probability, and closing price trends.
- **Built-in Beginner Guide, FAQ & Q&A Chatbot:** Step-by-step guidance, suggested questions, and plain-English answers with no external API keys required.

## Folder Structure

```text
stock_market_educate_by_ai/
├── app.py                     # Main Streamlit application entry point
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── DEPLOYMENT_GUIDE.txt       # Step-by-step GitHub & Streamlit Cloud guide
├── RUN_APP.bat                # Windows local launcher
├── .gitignore                 # Git ignore rules
├── .streamlit/
│   └── config.toml            # Luxury obsidian & gold Streamlit theme
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions syntax & unit check
├── source_code/
│   ├── __init__.py
│   ├── main_app.py            # Main Streamlit UI, ML pipeline & charts
│   ├── assistant.py           # Guidance, FAQ, suggested questions & chatbot
│   ├── stock_catalog.py       # India & global stock catalog + name search
│   └── ui_theme.py            # Luxury theme, Bull emblem & KPI cards
└── tests/
    └── test_app.py            # Unit tests for assistant, catalog & theme
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to GitHub & Streamlit Community Cloud

1. Create a new repository on GitHub and push the contents of this folder.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** to get your permanent public `https://...streamlit.app` link.
