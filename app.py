"""
STOCK MARKET EDUCATE BY AI - Complete Standalone Streamlit Web Application

Downloads historical daily stock data for Indian (NSE/BSE) and Global stocks
by company name via yfinance, builds features strictly from past and current
trading days, trains a LogisticRegression classifier on a chronological 80/20
split, and displays Bull/Bear visuals, charts, guidance, FAQ, and Q&A chatbot.
"""

import base64
from html import escape
from typing import Any

import matplotlib

# Use a non-interactive backend so matplotlib works safely inside Streamlit threads.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# 1. LUXURY THEME, SHARE-MARKET BACKGROUND & BULL/BEAR KPI CARDS
# =============================================================================

# Shared color palette for dark-mode luxury matplotlib charts.
CHART_THEME = {
    "fig_bg": "#111827",
    "ax_bg": "#111827",
    "grid": "#1F2937",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "gold": "#D4AF37",
    "price": "#38BDF8",
    "ma5": "#FBBF24",
    "ma20": "#10B981",
    "bull": "#10B981",
    "bear": "#EF4444",
    "baseline": "#64748B",
    "test_shade": "#1E293B",
}


def _build_share_market_bg_data_uri() -> str:
    """Build a crisp SVG share-market candlestick & trading-chart backdrop data URI."""
    # Candlestick specs: (x, wick_top, wick_bottom, body_y, body_h, is_bull)
    candles = [
        (70, 560, 690, 595, 65, True),
        (135, 530, 665, 555, 72, False),
        (200, 505, 635, 535, 68, True),
        (265, 470, 610, 495, 80, True),
        (330, 485, 620, 515, 62, False),
        (395, 440, 580, 465, 82, True),
        (460, 415, 550, 440, 74, True),
        (525, 435, 575, 468, 66, False),
        (590, 395, 530, 422, 78, True),
        (655, 360, 500, 385, 85, True),
        (720, 380, 520, 410, 64, False),
        (785, 335, 480, 365, 82, True),
        (850, 310, 455, 338, 76, True),
        (915, 330, 470, 360, 62, False),
        (980, 285, 430, 315, 84, True),
        (1045, 255, 405, 285, 88, True),
        (1110, 280, 425, 312, 68, False),
        (1175, 230, 380, 260, 86, True),
        (1240, 200, 350, 228, 84, True),
        (1305, 225, 365, 252, 65, False),
        (1370, 175, 320, 200, 90, True),
        (1435, 150, 295, 175, 82, True),
        (1500, 170, 310, 198, 66, False),
        (1565, 125, 270, 150, 88, True),
    ]

    candle_svg_parts = []
    volume_svg_parts = []
    for idx, (x, w_top, w_bot, b_y, b_h, is_bull) in enumerate(candles):
        color = "#10B981" if is_bull else "#EF4444"
        candle_svg_parts.append(
            f'<line x1="{x}" y1="{w_top}" x2="{x}" y2="{w_bot}" '
            f'stroke="{color}" stroke-width="2" opacity="0.28"/>'
            f'<rect x="{x - 11}" y="{b_y}" width="22" height="{b_h}" rx="3" '
            f'fill="{color}" opacity="0.22"/>'
        )
        vol_h = 42 + ((idx * 37) % 95)
        volume_svg_parts.append(
            f'<rect x="{x - 10}" y="{900 - vol_h}" width="20" height="{vol_h}" rx="2" '
            f'fill="{color}" opacity="0.14"/>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
  <defs>
    <linearGradient id="bgBase" x1="0" y1="0" x2="1600" y2="900" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#070B13"/>
      <stop offset="50%" stop-color="#0B1220"/>
      <stop offset="100%" stop-color="#070B13"/>
    </linearGradient>
    <linearGradient id="areaGlow" x1="0" y1="220" x2="0" y2="900" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#10B981" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#070B13" stop-opacity="0"/>
    </linearGradient>
    <pattern id="marketGrid" width="80" height="80" patternUnits="userSpaceOnUse">
      <path d="M 80 0 L 0 0 0 80" fill="none" stroke="#1E293B" stroke-width="1" opacity="0.45"/>
    </pattern>
  </defs>
  <rect width="1600" height="900" fill="url(#bgBase)"/>
  <rect width="1600" height="900" fill="url(#marketGrid)"/>
  <!-- Support & Resistance Market Reference Lines -->
  <line x1="0" y1="260" x2="1600" y2="260" stroke="#D4AF37" stroke-width="1" stroke-dasharray="8 8" opacity="0.22"/>
  <line x1="0" y1="520" x2="1600" y2="520" stroke="#38BDF8" stroke-width="1" stroke-dasharray="6 10" opacity="0.16"/>
  <!-- Rising Share Market Area & Moving Average Curves -->
  <path d="M 0 700 C 220 640, 340 530, 520 500 C 700 470, 820 390, 1020 340 C 1220 290, 1380 210, 1600 140 L 1600 900 L 0 900 Z"
        fill="url(#areaGlow)"/>
  <path d="M 0 700 C 220 640, 340 530, 520 500 C 700 470, 820 390, 1020 340 C 1220 290, 1380 210, 1600 140"
        fill="none" stroke="#10B981" stroke-width="2.5" opacity="0.34"/>
  <path d="M 0 740 C 250 700, 420 590, 620 555 C 830 520, 990 420, 1210 365 C 1380 320, 1490 255, 1600 215"
        fill="none" stroke="#D4AF37" stroke-width="2" stroke-dasharray="10 6" opacity="0.34"/>
  <!-- Share Market Candlesticks & Volume Histogram -->
  {''.join(candle_svg_parts)}
  {''.join(volume_svg_parts)}
  <!-- Subtle Exchange Watermark Labels -->
  <text x="48" y="248" fill="#D4AF37" opacity="0.24" font-family="Inter, sans-serif" font-size="14" letter-spacing="3">RESISTANCE · BULLISH BREAKOUT ZONE</text>
  <text x="48" y="508" fill="#38BDF8" opacity="0.20" font-family="Inter, sans-serif" font-size="14" letter-spacing="3">SUPPORT · INSTITUTIONAL ACCUMULATION</text>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


SHARE_MARKET_BG_URI = _build_share_market_bg_data_uri()


LUXURY_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

  .stApp {
    background-color: #070B13;
    background-image: linear-gradient(180deg, rgba(7, 11, 19, 0.56) 0%, rgba(10, 15, 28, 0.64) 55%, rgba(7, 11, 19, 0.76) 100%),
                      url("__BG_URI__");
    background-size: cover;
    background-position: center center;
    background-attachment: fixed;
    color: #F8FAFC;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }

  header[data-testid="stHeader"] {
    background: rgba(7, 11, 19, 0.45);
    backdrop-filter: blur(8px);
  }

  /* Sidebar luxury surface */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(13, 19, 34, 0.94) 0%, rgba(9, 13, 22, 0.96) 100%);
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(212, 175, 55, 0.24);
  }

  .lux-emblem {
    width: 78px;
    height: 78px;
    min-width: 78px;
    border-radius: 18px;
    background: linear-gradient(145deg, #162038 0%, #0A101D 100%);
    border: 2px solid #D4AF37;
    box-shadow: 0 8px 20px rgba(212, 175, 55, 0.22);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 2px;
    position: relative;
  }
  .lux-emblem-bull {
    font-size: 2rem;
    line-height: 1;
  }
  .lux-emblem-bars {
    display: flex;
    align-items: flex-end;
    gap: 4px;
    height: 16px;
  }
  .lux-bar-red { width: 5px; height: 7px; border-radius: 1.5px; background: #EF4444; }
  .lux-bar-grn1 { width: 5px; height: 11px; border-radius: 1.5px; background: #10B981; }
  .lux-bar-grn2 { width: 5px; height: 15px; border-radius: 1.5px; background: #34D399; }
  .lux-bar-gold { width: 5px; height: 13px; border-radius: 1.5px; background: #F3D37A; }

  .lux-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    padding: 1.35rem 1.65rem;
    margin-bottom: 1rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(19, 27, 46, 0.90) 0%, rgba(10, 15, 28, 0.93) 100%);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(212, 175, 55, 0.42);
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }
  .lux-hero-left {
    display: flex;
    align-items: center;
    gap: 1.15rem;
  }
  .lux-brand-kicker {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #E7C666;
    margin-bottom: 0.2rem;
  }
  .lux-brand-title {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.15;
    color: #FFFFFF;
    margin: 0;
  }
  .lux-brand-sub {
    font-size: 0.94rem;
    color: #CBD5E1;
    margin-top: 0.3rem;
  }
  .lux-hero-badges {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.45rem;
  }
  .lux-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    white-space: nowrap;
  }
  .lux-pill-bull {
    background: rgba(16, 185, 129, 0.14);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.4);
  }
  .lux-pill-bear {
    background: rgba(239, 68, 68, 0.14);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.4);
  }
  .lux-pill-gold {
    background: rgba(212, 175, 55, 0.14);
    color: #F3D37A;
    border: 1px solid rgba(212, 175, 55, 0.4);
  }

  /* Educational compliance strip */
  .lux-disclaimer {
    padding: 0.75rem 1.1rem;
    margin-bottom: 1.1rem;
    border-radius: 12px;
    background: rgba(212, 175, 55, 0.08);
    border: 1px solid rgba(212, 175, 55, 0.32);
    border-left: 4px solid #D4AF37;
    color: #F1F5F9;
    font-size: 0.88rem;
  }

  /* Executive stock title strip */
  .lux-stock-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
    border-radius: 14px;
    background: linear-gradient(90deg, rgba(19, 26, 43, 0.96), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.22);
  }
  .lux-stock-name {
    font-size: 1.32rem;
    font-weight: 700;
    color: #FFFFFF;
  }
  .lux-stock-meta {
    font-size: 0.86rem;
    color: #94A3B8;
    margin-top: 0.18rem;
  }

  /* 4-card KPI grid */
  .lux-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.95rem;
    margin-bottom: 1rem;
  }
  @media (max-width: 960px) {
    .lux-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .lux-hero { flex-direction: column; align-items: flex-start; }
    .lux-hero-badges { align-items: flex-start; flex-direction: row; flex-wrap: wrap; }
  }
  @media (max-width: 560px) {
    .lux-kpi-grid { grid-template-columns: 1fr; }
  }
  .lux-kpi-card {
    padding: 1rem 1.15rem;
    border-radius: 14px;
    background: linear-gradient(160deg, #161F33 0%, #101727 100%);
    border: 1px solid rgba(212, 175, 55, 0.24);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32);
  }
  .lux-kpi-card.bull {
    border-color: rgba(16, 185, 129, 0.48);
    box-shadow: 0 10px 26px rgba(16, 185, 129, 0.12);
  }
  .lux-kpi-card.bear {
    border-color: rgba(239, 68, 68, 0.48);
    box-shadow: 0 10px 26px rgba(239, 68, 68, 0.12);
  }
  .lux-kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
    margin-bottom: 0.35rem;
  }
  .lux-kpi-value {
    font-size: 1.5rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF;
    line-height: 1.2;
  }
  .lux-kpi-value.gain { color: #34D399; }
  .lux-kpi-value.loss { color: #F87171; }
  .lux-kpi-value.gold { color: #F3D37A; }
  .lux-kpi-sub {
    font-size: 0.8rem;
    color: #CBD5E1;
    margin-top: 0.35rem;
  }

  /* Polished buttons & tabs */
  .stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(212, 175, 55, 0.35);
    background: linear-gradient(180deg, #1A2338 0%, #121827 100%);
    color: #F8FAFC;
    font-weight: 500;
    transition: all 0.18s ease;
  }
  .stButton > button:hover {
    border-color: #F3D37A;
    color: #F3D37A;
    box-shadow: 0 4px 14px rgba(212, 175, 55, 0.18);
  }
  button[data-baseweb="tab"] {
    font-weight: 600;
    color: #CBD5E1;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #F3D37A !important;
  }

  /* Expanders & containers */
  div[data-testid="stExpander"] {
    background: rgba(18, 25, 41, 0.90);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(212, 175, 55, 0.22);
    border-radius: 12px;
  }
</style>
""".replace("__BG_URI__", SHARE_MARKET_BG_URI)


def _clean_html(raw: str) -> str:
    """Collapse HTML onto clean lines with zero leading spaces or comments."""
    lines = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            continue
        if stripped.startswith("/*") and stripped.endswith("*/"):
            continue
        lines.append(stripped)
    return " ".join(lines)


def inject_luxury_css() -> None:
    """Inject the custom luxury obsidian-and-gold stylesheet."""
    st.html(_clean_html(LUXURY_CSS))


def render_hero_banner() -> None:
    """Render the executive Bull & Candlestick luxury header and educational banner."""
    html = """
    <div class="lux-hero">
      <div class="lux-hero-left">
        <div class="lux-emblem" aria-label="Bull Market Emblem">
          <div class="lux-emblem-bull">🐂</div>
          <div class="lux-emblem-bars">
            <span class="lux-bar-red"></span>
            <span class="lux-bar-grn1"></span>
            <span class="lux-bar-gold"></span>
            <span class="lux-bar-grn2"></span>
          </div>
        </div>
        <div>
          <div class="lux-brand-kicker">AI-Powered Market Learning Platform · India &amp; Global</div>
          <h1 class="lux-brand-title">STOCK MARKET EDUCATE BY AI</h1>
          <div class="lux-brand-sub">
            Explore Indian (NSE / BSE) &amp; Global stocks by company name with clear
            Bull/Bear visuals, historical trends, and an interactive AI Q&amp;A guide.
          </div>
        </div>
      </div>
      <div class="lux-hero-badges">
        <span class="lux-pill lux-pill-bull">▲ BULL · Profit / Uptrend</span>
        <span class="lux-pill lux-pill-bear">▼ BEAR · Loss / Downtrend</span>
        <span class="lux-pill lux-pill-gold">◆ India &amp; Global Coverage</span>
      </div>
    </div>
    <div class="lux-disclaimer">
      <strong>Educational Demonstration Only:</strong> Created to help learners understand stock
      market trends and AI probability estimates. This is <strong>not</strong> investment or
      trading advice, and future stock prices are always uncertain.
    </div>
    """
    st.html(_clean_html(html))


def render_stock_header_and_kpis(
    stock_name: str,
    ticker: str,
    stock_region: str,
    stock_exchange: str,
    is_india: bool,
    context: dict[str, Any],
) -> None:
    """Render the selected stock banner and 4 luxury Bull/Bear/P&L KPI cards."""
    is_bull_guess = context["predicted_direction"] == "Higher (Up)"
    guess_card_cls = "bull" if is_bull_guess else "bear"
    guess_val_cls = "gain" if is_bull_guess else "loss"
    guess_text = "▲ BULLISH (UP)" if is_bull_guess else "▼ BEARISH (DOWN)"

    ret_1d = context["latest_features"]["Return_1d"]
    ret_5d = context["latest_features"]["Return_5d"]
    ret_1d_cls = "gain" if ret_1d >= 0 else "loss"
    ret_1d_arrow = "▲" if ret_1d >= 0 else "▼"
    ret_5d_arrow = "▲" if ret_5d >= 0 else "▼"

    acc_diff = context["test_accuracy"] - context["baseline_accuracy"]
    acc_arrow = "▲" if acc_diff >= 0 else "▼"
    majority_label = "Up (▲)" if context["majority_class"] == 1 else "Down (▼)"

    market_pill = (
        '<span class="lux-pill lux-pill-gold">🇮🇳 INDIA MARKET</span>'
        if is_india
        else '<span class="lux-pill lux-pill-gold">🌍 FOREIGN MARKET</span>'
    )
    bias_pill = (
        '<span class="lux-pill lux-pill-bull">🐂 BULLISH MODEL BIAS</span>'
        if is_bull_guess
        else '<span class="lux-pill lux-pill-bear">🐻 BEARISH MODEL BIAS</span>'
    )
    exch_text = f" · Exchange: {escape(stock_exchange)}" if stock_exchange else ""

    html = f"""
    <div class="lux-stock-banner">
      <div>
        <div class="lux-stock-name">{escape(stock_name)} ({escape(ticker)})</div>
        <div class="lux-stock-meta">
          Region: {escape(stock_region)}{exch_text} · Latest Day: {escape(context['latest_date'])} ·
          Adjusted Close: <strong>{context['latest_adj_close']:.2f}</strong>
        </div>
      </div>
      <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
        {market_pill}
        {bias_pill}
      </div>
    </div>
    <div class="lux-kpi-grid">
      <div class="lux-kpi-card {guess_card_cls}">
        <div class="lux-kpi-label">Next-Day Direction Guess</div>
        <div class="lux-kpi-value {guess_val_cls}">{guess_text}</div>
        <div class="lux-kpi-sub">Estimated chance: <strong>{context['confidence']:.1%}</strong> (uncertain)</div>
      </div>
      <div class="lux-kpi-card">
        <div class="lux-kpi-label">AI Test Score</div>
        <div class="lux-kpi-value gold">{context['test_accuracy']:.1%}</div>
        <div class="lux-kpi-sub">{acc_arrow} {acc_diff:+.1%} vs. baseline ({context['test_rows']} test days)</div>
      </div>
      <div class="lux-kpi-card">
        <div class="lux-kpi-label">Simple Baseline Score</div>
        <div class="lux-kpi-value">{context['baseline_accuracy']:.1%}</div>
        <div class="lux-kpi-sub">Always guessing {majority_label}</div>
      </div>
      <div class="lux-kpi-card">
        <div class="lux-kpi-label">Recent Profit / Loss Move</div>
        <div class="lux-kpi-value {ret_1d_cls}">{ret_1d_arrow} {ret_1d:+.2%}</div>
        <div class="lux-kpi-sub">1-Day move · 5-Day: {ret_5d_arrow} {ret_5d:+.2%}</div>
      </div>
    </div>
    """
    st.html(_clean_html(html))


# =============================================================================
# 2. INDIAN & GLOBAL STOCK CATALOG AND COMPANY-NAME SEARCH
# =============================================================================

REGION_OPTIONS = [
    "All Regions (India & Foreign)",
    "India (NSE / BSE)",
    "United States (NYSE / NASDAQ)",
    "Europe & UK",
    "Asia-Pacific (Ex-India)",
    "Canada & Latin America",
]


# Curated list of popular Indian and Foreign stocks & major indexes:
# (company_name, ticker_symbol, exchange, region)
CURATED_STOCKS: list[tuple[str, str, str, str]] = [
    # --- United States (default AAPL listed first for All Regions) ---
    ("Apple Inc.", "AAPL", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Microsoft Corporation", "MSFT", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Alphabet Inc. (Google)", "GOOGL", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Amazon.com, Inc.", "AMZN", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("NVIDIA Corporation", "NVDA", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Tesla, Inc.", "TSLA", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Meta Platforms, Inc.", "META", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Netflix, Inc.", "NFLX", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("JPMorgan Chase & Co.", "JPM", "NYSE", "United States (NYSE / NASDAQ)"),
    ("Visa Inc.", "V", "NYSE", "United States (NYSE / NASDAQ)"),
    ("Walmart Inc.", "WMT", "NYSE", "United States (NYSE / NASDAQ)"),
    ("The Coca-Cola Company", "KO", "NYSE", "United States (NYSE / NASDAQ)"),
    ("AMD (Advanced Micro Devices)", "AMD", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Intel Corporation", "INTC", "NASDAQ", "United States (NYSE / NASDAQ)"),
    ("Oracle Corporation", "ORCL", "NYSE", "United States (NYSE / NASDAQ)"),
    ("S&P 500 Index", "^GSPC", "INDEX", "United States (NYSE / NASDAQ)"),
    ("NASDAQ Composite Index", "^IXIC", "INDEX", "United States (NYSE / NASDAQ)"),
    # --- India (NSE / BSE) ---
    ("Reliance Industries Limited", "RELIANCE.NS", "NSE", "India (NSE / BSE)"),
    ("Tata Consultancy Services (TCS)", "TCS.NS", "NSE", "India (NSE / BSE)"),
    ("Infosys Limited", "INFY.NS", "NSE", "India (NSE / BSE)"),
    ("HDFC Bank Limited", "HDFCBANK.NS", "NSE", "India (NSE / BSE)"),
    ("ICICI Bank Limited", "ICICIBANK.NS", "NSE", "India (NSE / BSE)"),
    ("State Bank of India (SBI)", "SBIN.NS", "NSE", "India (NSE / BSE)"),
    ("Bharti Airtel Limited", "BHARTIARTL.NS", "NSE", "India (NSE / BSE)"),
    ("ITC Limited", "ITC.NS", "NSE", "India (NSE / BSE)"),
    ("Larsen & Toubro Limited", "LT.NS", "NSE", "India (NSE / BSE)"),
    ("Kotak Mahindra Bank Limited", "KOTAKBANK.NS", "NSE", "India (NSE / BSE)"),
    ("Axis Bank Limited", "AXISBANK.NS", "NSE", "India (NSE / BSE)"),
    ("Hindustan Unilever Limited", "HINDUNILVR.NS", "NSE", "India (NSE / BSE)"),
    ("Wipro Limited", "WIPRO.NS", "NSE", "India (NSE / BSE)"),
    ("HCL Technologies Limited", "HCLTECH.NS", "NSE", "India (NSE / BSE)"),
    ("Tata Motors Limited", "TATAMOTORS.NS", "NSE", "India (NSE / BSE)"),
    ("Tata Steel Limited", "TATASTEEL.NS", "NSE", "India (NSE / BSE)"),
    ("Maruti Suzuki India Limited", "MARUTI.NS", "NSE", "India (NSE / BSE)"),
    ("Mahindra & Mahindra Limited", "M&M.NS", "NSE", "India (NSE / BSE)"),
    ("Sun Pharmaceutical Industries", "SUNPHARMA.NS", "NSE", "India (NSE / BSE)"),
    ("Titan Company Limited", "TITAN.NS", "NSE", "India (NSE / BSE)"),
    ("Bajaj Finance Limited", "BAJFINANCE.NS", "NSE", "India (NSE / BSE)"),
    ("Bajaj Auto Limited", "BAJAJ-AUTO.NS", "NSE", "India (NSE / BSE)"),
    ("Asian Paints Limited", "ASIANPAINT.NS", "NSE", "India (NSE / BSE)"),
    ("Adani Enterprises Limited", "ADANIENT.NS", "NSE", "India (NSE / BSE)"),
    ("NTPC Limited", "NTPC.NS", "NSE", "India (NSE / BSE)"),
    ("Power Grid Corporation of India", "POWERGRID.NS", "NSE", "India (NSE / BSE)"),
    ("UltraTech Cement Limited", "ULTRACEMCO.NS", "NSE", "India (NSE / BSE)"),
    ("Coal India Limited", "COALINDIA.NS", "NSE", "India (NSE / BSE)"),
    ("Oil & Natural Gas Corp (ONGC)", "ONGC.NS", "NSE", "India (NSE / BSE)"),
    ("Eternal Limited (Zomato)", "ETERNAL.NS", "NSE", "India (NSE / BSE)"),
    ("Nifty 50 Index", "^NSEI", "NSE Index", "India (NSE / BSE)"),
    ("BSE Sensex Index", "^BSESN", "BSE Index", "India (NSE / BSE)"),
    # --- Europe & UK ---
    ("ASML Holding N.V.", "ASML.AS", "Euronext Amsterdam", "Europe & UK"),
    ("LVMH Moet Hennessy Louis Vuitton", "MC.PA", "Euronext Paris", "Europe & UK"),
    ("SAP SE", "SAP.DE", "XETRA", "Europe & UK"),
    ("Siemens AG", "SIE.DE", "XETRA", "Europe & UK"),
    ("Novo Nordisk A/S", "NOVO-B.CO", "Copenhagen", "Europe & UK"),
    ("Nestle S.A.", "NESN.SW", "SIX Swiss", "Europe & UK"),
    ("AstraZeneca PLC", "AZN.L", "London", "Europe & UK"),
    ("HSBC Holdings plc", "HSBA.L", "London", "Europe & UK"),
    ("Shell plc", "SHEL.L", "London", "Europe & UK"),
    ("BP p.l.c.", "BP.L", "London", "Europe & UK"),
    ("Unilever PLC", "ULVR.L", "London", "Europe & UK"),
    ("Ferrari N.V.", "RACE.MI", "Milan", "Europe & UK"),
    # --- Asia-Pacific (Ex-India) ---
    ("Toyota Motor Corporation", "7203.T", "Tokyo", "Asia-Pacific (Ex-India)"),
    ("Sony Group Corporation", "6758.T", "Tokyo", "Asia-Pacific (Ex-India)"),
    ("Nintendo Co., Ltd.", "7974.T", "Tokyo", "Asia-Pacific (Ex-India)"),
    ("SoftBank Group Corp.", "9984.T", "Tokyo", "Asia-Pacific (Ex-India)"),
    ("Samsung Electronics Co., Ltd.", "005930.KS", "Korea (KSE)", "Asia-Pacific (Ex-India)"),
    ("SK hynix Inc.", "000660.KS", "Korea (KSE)", "Asia-Pacific (Ex-India)"),
    ("TSMC (Taiwan Semiconductor)", "2330.TW", "Taiwan", "Asia-Pacific (Ex-India)"),
    ("Tencent Holdings Limited", "0700.HK", "Hong Kong", "Asia-Pacific (Ex-India)"),
    ("Alibaba Group Holding", "9988.HK", "Hong Kong", "Asia-Pacific (Ex-India)"),
    ("BYD Company Limited", "1211.HK", "Hong Kong", "Asia-Pacific (Ex-India)"),
    ("Commonwealth Bank of Australia", "CBA.AX", "ASX", "Asia-Pacific (Ex-India)"),
    ("BHP Group Limited", "BHP.AX", "ASX", "Asia-Pacific (Ex-India)"),
    # --- Canada & Latin America ---
    ("Shopify Inc.", "SHOP.TO", "Toronto", "Canada & Latin America"),
    ("Royal Bank of Canada", "RY.TO", "Toronto", "Canada & Latin America"),
    ("Toronto-Dominion Bank", "TD.TO", "Toronto", "Canada & Latin America"),
    ("Petrobras", "PETR4.SA", "Sao Paulo", "Canada & Latin America"),
    ("Vale S.A.", "VALE3.SA", "Sao Paulo", "Canada & Latin America"),
]


# Suffix-to-region mapping for classifying live Yahoo Finance search results.
SUFFIX_REGION_MAP = {
    ".NS": "India (NSE / BSE)",
    ".BO": "India (NSE / BSE)",
    ".L": "Europe & UK",
    ".DE": "Europe & UK",
    ".F": "Europe & UK",
    ".PA": "Europe & UK",
    ".AS": "Europe & UK",
    ".SW": "Europe & UK",
    ".MI": "Europe & UK",
    ".MC": "Europe & UK",
    ".CO": "Europe & UK",
    ".ST": "Europe & UK",
    ".OL": "Europe & UK",
    ".HE": "Europe & UK",
    ".BR": "Europe & UK",
    ".T": "Asia-Pacific (Ex-India)",
    ".HK": "Asia-Pacific (Ex-India)",
    ".KS": "Asia-Pacific (Ex-India)",
    ".KQ": "Asia-Pacific (Ex-India)",
    ".TW": "Asia-Pacific (Ex-India)",
    ".TWO": "Asia-Pacific (Ex-India)",
    ".AX": "Asia-Pacific (Ex-India)",
    ".NZ": "Asia-Pacific (Ex-India)",
    ".SI": "Asia-Pacific (Ex-India)",
    ".TO": "Canada & Latin America",
    ".V": "Canada & Latin America",
    ".SA": "Canada & Latin America",
    ".MX": "Canada & Latin America",
}

US_EXCHANGES = {"NASDAQ", "NYSE", "NYSE American", "NYSEArca", "BATS", "NMS", "NYQ", "NGM"}
INDIA_EXCHANGES = {"NSE", "BSE", "NSI", "BOM", "Bombay", "National Stock Exchange of India"}


def classify_region(symbol: str, exchange: str = "") -> str:
    """Classify a ticker symbol into India or a foreign market region."""
    upper_sym = symbol.upper().strip()
    exch = exchange.strip()

    if upper_sym in {"^NSEI", "^BSESN"} or exch in INDIA_EXCHANGES:
        return "India (NSE / BSE)"

    for suffix, region in SUFFIX_REGION_MAP.items():
        if upper_sym.endswith(suffix):
            return region

    if upper_sym in {"^GSPC", "^IXIC", "^DJI"} or exch in US_EXCHANGES:
        return "United States (NYSE / NASDAQ)"

    if "." not in upper_sym and not upper_sym.startswith("^"):
        return "United States (NYSE / NASDAQ)"

    return "Other Foreign Markets"


def is_indian_region(region: str) -> bool:
    """Return True when the classified region belongs to India."""
    return region == "India (NSE / BSE)"


def format_stock_label(name: str, symbol: str, exchange: str, region: str) -> str:
    """Format a clear display label with company name, ticker, exchange, and region."""
    market_tag = "India" if is_indian_region(region) else f"Foreign - {region}"
    exch_part = f" | {exchange}" if exchange else ""
    return f"{name} ({symbol}){exch_part} [{market_tag}]"


@st.cache_data(ttl=600, show_spinner=False)
def search_yahoo_by_name(query: str, max_results: int = 12) -> list[dict[str, str]]:
    """
    Search Yahoo Finance by company name or ticker symbol across Indian and
    foreign exchanges. Returns normalized dictionaries with name, symbol, exchange, region.
    """
    cleaned = query.strip()
    if len(cleaned) < 2:
        return []

    try:
        search = yf.Search(
            cleaned,
            max_results=max_results,
            news_count=0,
            lists_count=0,
            enable_fuzzy_query=True,
            raise_errors=False,
        )
        quotes = getattr(search, "quotes", []) or []
    except Exception:
        return []

    allowed_types = {"EQUITY", "ETF", "INDEX"}
    results: list[dict[str, str]] = []
    for item in quotes:
        symbol = str(item.get("symbol", "")).strip()
        quote_type = str(item.get("quoteType", "")).upper()
        if not symbol or (quote_type and quote_type not in allowed_types):
            continue

        name = str(
            item.get("shortname") or item.get("longname") or symbol
        ).strip()
        exchange = str(item.get("exchDisp") or item.get("exchange") or "").strip()
        region = classify_region(symbol, exchange)
        results.append(
            {
                "name": name,
                "symbol": symbol,
                "exchange": exchange,
                "region": region,
            }
        )
    return results


def find_matching_stocks(
    search_query: str,
    selected_region: str,
    include_live_search: bool = True,
) -> list[dict[str, Any]]:
    """
    Combine curated Indian & foreign stocks with live Yahoo Finance name search,
    filtered by the chosen region and deduplicated by ticker symbol.
    """
    query_lower = search_query.strip().lower()
    is_all_regions = selected_region == REGION_OPTIONS[0]

    matches: list[dict[str, Any]] = []
    seen_symbols: set[str] = set()

    # 1. Check curated catalog first (instantaneous, clean company names).
    for name, symbol, exchange, region in CURATED_STOCKS:
        if not is_all_regions and region != selected_region:
            continue
        if query_lower and (
            query_lower not in name.lower() and query_lower not in symbol.lower()
        ):
            continue
        if symbol not in seen_symbols:
            seen_symbols.add(symbol)
            matches.append(
                {
                    "name": name,
                    "symbol": symbol,
                    "exchange": exchange,
                    "region": region,
                    "label": format_stock_label(name, symbol, exchange, region),
                }
            )

    # 2. If user typed a stock name/query, also search Yahoo Finance globally.
    if include_live_search and len(query_lower) >= 2:
        live_hits = search_yahoo_by_name(search_query)
        for hit in live_hits:
            if not is_all_regions and hit["region"] != selected_region:
                continue
            sym = hit["symbol"]
            if sym not in seen_symbols:
                seen_symbols.add(sym)
                matches.append(
                    {
                        **hit,
                        "label": format_stock_label(
                            hit["name"], sym, hit["exchange"], hit["region"]
                        ),
                    }
                )

    return matches


# =============================================================================
# 3. BEGINNER GUIDANCE, FAQ, SUGGESTED QUESTIONS & Q&A CHATBOT
# =============================================================================

# Quick-click question buttons written in simple, everyday language.
SUGGESTED_QUESTIONS = [
    "What does today's AI guess mean in simple words?",
    "Did the AI beat simple guessing?",
    "What are the 6 market clues the AI looks at?",
    "Why do we test on the newest 20% of days?",
    "Which historical period should I choose?",
    "Should I buy or sell based on this?",
]


# Frequently Asked Questions (FAQ) written clearly without technical jargon.
FAQ_ITEMS = [
    {
        "question": "1. What does 'Adjusted Close' mean?",
        "answer": (
            "It is the day's ending share price after adjusting for stock splits and "
            "dividends. This keeps older and newer prices fair to compare. Our AI "
            "checks whether the next trading day's Adjusted Close may finish higher than today's."
        ),
    },
    {
        "question": "2. Why is accuracy usually around 50% to 55%?",
        "answer": (
            "Daily share prices move because of unexpected news, company earnings, and "
            "investor sentiment—not just past price charts. Because daily ups and downs are "
            "very noisy, even a careful probability estimate often lands near a 50/50 coin flip."
        ),
    },
    {
        "question": "3. Why do we split history into the oldest 80% and newest 20% in order?",
        "answer": (
            "In the real market, you only know past prices when thinking about tomorrow. "
            "The AI learns strictly from the oldest 80% of days and is tested on the newest "
            "20% of days in time order. Mixing future days into earlier training would give "
            "unrealistic results."
        ),
    },
    {
        "question": "4. What is the 'Simple Baseline' score?",
        "answer": (
            "Imagine a simple rule that never studies trends—it just guesses whichever "
            "direction happened most often in the past (always Up or always Down). "
            "Comparing our AI score against this baseline shows whether the 6 market clues "
            "added anything beyond simple guessing."
        ),
    },
    {
        "question": "5. What are the 6 market clues the AI uses?",
        "answer": (
            "- **1-Day & 5-Day Price Change:** Whether the share price moved up or down recently.\n"
            "- **5-Day & 20-Day Average Price:** The smooth average price over the last week vs. the last month.\n"
            "- **20-Day Price Volatility (Bumpiness):** How large the daily up-and-down swings have been.\n"
            "- **Daily Volume Change:** Whether more or fewer shares were traded compared to the day before."
        ),
    },
    {
        "question": "6. Which historical period should I pick?",
        "answer": (
            "2 years is a great starting choice—it provides roughly 500 trading days of "
            "examples. 5 years includes even more market cycles. Shorter periods like "
            "6 months leave fewer recent days for testing."
        ),
    },
    {
        "question": "7. Can I use this website to invest real money?",
        "answer": (
            "**No.** This is purely an educational tool designed to explain stock trends "
            "and AI probability concepts. Predictions are uncertain, and this site does not "
            "provide financial or trading advice."
        ),
    },
]


# Step-by-step beginner guide shown in the sidebar.
GUIDANCE_STEPS = [
    (
        "Step 1: Choose Region & Stock Name",
        "Select India or a global market, then search any company by name (such as Reliance, Tata Motors, Apple, or Toyota).",
    ),
    (
        "Step 2: Compare the Score Bars",
        "Check if the AI Test Score beats the Simple Baseline bar. Scores near 50% are normal for daily stock moves.",
    ),
    (
        "Step 3: Check Bull vs. Bear Chance",
        "Look at the Bullish (Up) vs. Bearish (Down) bars. Numbers close to 50% mean the outlook is highly uncertain.",
    ),
    (
        "Step 4: Read the Price & Trend Chart",
        "Watch whether the 5-day average line sits above the 20-day average line to spot recent upward or downward momentum.",
    ),
    (
        "Step 5: Educational Learning Only",
        "Use these visuals and the AI Q&A guide to learn how markets behave—never for real buying or selling.",
    ),
]


def _display_name(context: dict[str, Any]) -> str:
    """Format a readable company and symbol label from context."""
    name = context.get("stock_name", "")
    ticker = context["ticker"]
    return f"{name} ({ticker})" if name and name != ticker else ticker


def build_guided_interpretation(context: dict[str, Any]) -> str:
    """Create a simple, easy-to-read summary of the current stock results."""
    label = _display_name(context)
    test_acc = context["test_accuracy"]
    base_acc = context["baseline_accuracy"]
    diff = test_acc - base_acc
    prob_up = context["prob_up"]
    direction = context["predicted_direction"]
    ma_5 = context["latest_features"]["MA_5"]
    ma_20 = context["latest_features"]["MA_20"]
    vol_20 = context["latest_features"]["Volatility_20"]

    if diff > 0.01:
        score_line = (
            f"- **AI Score vs. Simple Guessing:** For **{label}**, the AI guessed right "
            f"**{test_acc:.1%}** of the time on recent test days—slightly ahead of the "
            f"simple baseline (**{base_acc:.1%}**). Even small leads can change anytime."
        )
    elif diff < -0.01:
        score_line = (
            f"- **AI Score vs. Simple Guessing:** For **{label}**, the AI scored **{test_acc:.1%}**, "
            f"which is below simply guessing the most common past direction (**{base_acc:.1%}**). "
            "This shows how unpredictable daily stock moves are."
        )
    else:
        score_line = (
            f"- **AI Score vs. Simple Guessing:** For **{label}**, the AI (**{test_acc:.1%}**) "
            f"and simple baseline guessing (**{base_acc:.1%}**) scored about the same."
        )

    trend_line = (
        f"- **Short-Term Trend:** The 5-day average price ({ma_5:.2f}) is **above** the 20-day "
        f"average ({ma_20:.2f}), showing recent **upward** momentum."
        if ma_5 >= ma_20
        else f"- **Short-Term Trend:** The 5-day average price ({ma_5:.2f}) is **below** the 20-day "
        f"average ({ma_20:.2f}), showing recent **downward** pressure."
    )

    bumpiness_label = "fairly calm" if vol_20 < 0.018 else "quite bumpy"
    vol_line = (
        f"- **Price Volatility (Bumpiness):** Daily swings over the last 20 trading days have been "
        f"**{bumpiness_label}** (typical daily swing around **{vol_20:.1%}**)."
    )

    guess_line = (
        f"- **Next-Day Outlook (Uncertain):** After **{context['latest_date']}**, the AI leans "
        f"**{direction}** (Up chance: **{prob_up:.1%}**). Because this is close to 50/50, treat it "
        "strictly as an educational example—not investment advice."
    )

    return "\n".join([score_line, trend_line, vol_line, guess_line])


def _format_prediction_reply(context: dict[str, Any] | None) -> str:
    """Explain the latest prediction in simple everyday words."""
    if not context:
        return (
            "No stock is loaded right now. Select a company from the list or search by name "
            "at the top, and I will explain its latest outlook in simple words."
        )

    label = _display_name(context)
    feats = context["latest_features"]
    prob_up = context["prob_up"]
    prob_down = 1.0 - prob_up
    return (
        f"Here is what the AI sees for **{label}** as of **{context['latest_date']}** "
        f"(Adjusted Close: **{context['latest_adj_close']:.2f}**):\n\n"
        f"- **Latest Guess:** **{context['predicted_direction']}**\n"
        f"- **Estimated Chances:** **{prob_up:.1%}** Bullish (Up) vs. **{prob_down:.1%}** Bearish (Down/Same)\n"
        f"- **Recent Move:** {feats['Return_1d']:+.2%} in 1 day and {feats['Return_5d']:+.2%} over 5 days\n"
        f"- **Trend Averages:** 5-day average is {feats['MA_5']:.2f} vs. 20-day average {feats['MA_20']:.2f}\n\n"
        "Because share prices react to real-world news and surprises, this is only an "
        "educational estimate—not a guarantee."
    )


def _format_accuracy_reply(context: dict[str, Any] | None) -> str:
    """Explain AI score vs. simple baseline in simple words."""
    if not context:
        return (
            "**Test Score** shows how often the AI guessed right on recent unseen days. "
            "**Simple Baseline** shows the score from always guessing the most common past "
            "direction. Select a stock above to see the live bar chart comparison."
        )

    label = _display_name(context)
    majority_label = "Up" if context["majority_class"] == 1 else "Down"
    return (
        f"Here is how **{label}** scored on the newest **{context['test_rows']}** test days:\n"
        f"- **AI Test Score:** **{context['test_accuracy']:.1%}** correct\n"
        f"- **Simple Baseline (always guess {majority_label}):** **{context['baseline_accuracy']:.1%}** correct\n\n"
        + build_guided_interpretation(context)
    )


def _format_features_reply(context: dict[str, Any] | None) -> str:
    """Explain the 6 market clues in plain English without code names."""
    base_text = (
        "The AI only looks at **6 simple market clues** from past and today's trading (never future data):\n"
        "1. **1-Day Price Change:** How much the price moved since yesterday.\n"
        "2. **5-Day Price Change:** How much the price moved over the past 5 trading days.\n"
        "3. **5-Day Average Price:** Average price over the past week.\n"
        "4. **20-Day Average Price:** Average price over the past month.\n"
        "5. **20-Day Price Volatility:** How big the daily up-and-down swings have been.\n"
        "6. **Daily Volume Change:** How much trading activity jumped or dropped today."
    )
    if not context:
        return base_text

    label = _display_name(context)
    feats = context["latest_features"]
    return (
        f"{base_text}\n\n"
        f"**Latest values for {label} ({context['latest_date']}):**\n"
        f"- 1-Day Price Change: **{feats['Return_1d']:+.2%}** | 5-Day Price Change: **{feats['Return_5d']:+.2%}**\n"
        f"- 5-Day Average: **{feats['MA_5']:.2f}** | 20-Day Average: **{feats['MA_20']:.2f}**\n"
        f"- 20-Day Volatility: **{feats['Volatility_20']:.2%}** | Volume Change: **{feats['Volume_Change']:+.2%}**"
    )


def _format_guidance_reply() -> str:
    """Return the easy 5-step walkthrough."""
    lines = ["**Easy 5-Step Guide:**"]
    for title, desc in GUIDANCE_STEPS:
        lines.append(f"- **{title}:** {desc}")
    return "\n".join(lines)


def _format_advice_refusal() -> str:
    """Clearly refuse investment advice in friendly, simple terms."""
    return (
        "I cannot tell you whether to buy, sell, or invest. This platform is **only for learning** "
        "how stock trends and probability estimates work.\n\n"
        "Real share prices are unpredictable and depend on company news, earnings, and the "
        "broader economy—not just 6 historical market clues."
    )


def _format_split_reply() -> str:
    """Explain the 80/20 chronological split in simple words."""
    return (
        "Think of it like studying for an exam:\n"
        "- The **oldest 80%** of trading days are used for **learning** historical patterns.\n"
        "- The **newest 20%** of trading days are kept separate as a **fair test**.\n\n"
        "We always keep dates in chronological order so the AI never peeks at future prices."
    )


def _format_model_reply() -> str:
    """Explain how the AI makes its estimate in simple words."""
    return (
        "The site uses a classic statistical classification method:\n"
        "- First, it balances the scale of all 6 clues so large share prices do not overpower "
        "small daily percentage changes.\n"
        "- Then it weighs those 6 clues to estimate the percentage chance that tomorrow's "
        "closing price will finish higher than today's."
    )


def _format_period_reply() -> str:
    """Explain how to pick a historical period simply."""
    return (
        "- **2 Years (recommended default):** About 500 trading days—plenty of history without going too far back.\n"
        "- **5 Years:** Roughly 1,250 trading days across multiple market cycles.\n"
        "- **6 Months / 1 Year:** Focuses only on recent months, leaving fewer days to test.\n"
        "- **10 Years:** Very long history, though older years may differ from today's market."
    )


def _format_ticker_help_reply() -> str:
    """Explain how to find Indian and global companies by name."""
    return (
        "You do not need to memorize stock codes—just pick a **Market Region** (India or Foreign) "
        "and type the company name in the **Search Any Stock by Name** box:\n"
        "- **Indian Companies:** Reliance, TCS, Infosys, Tata Motors, HDFC Bank, Zomato\n"
        "- **Global Companies:** Apple, Microsoft, Toyota, Samsung, ASML, HSBC\n\n"
        "If a stock has too few recent trading days, try choosing a longer period like 2 years or 5 years."
    )


# Ordered list of (keywords, response_builder) rules for clean intent matching.
INTENT_RULES = [
    (
        ("buy", "sell", "invest", "trade", "trading", "financial advice", "portfolio", "profit", "money", "reliable", "reliably"),
        lambda ctx: _format_advice_refusal(),
    ),
    (
        ("predict", "prediction", "guess", "direction", "tomorrow", "today", "up", "down", "higher", "lower", "probability", "confidence", "current", "simple words"),
        _format_prediction_reply,
    ),
    (
        ("accuracy", "baseline", "majority", "beat", "beating", "score", "perform", "performance", "good", "guessing"),
        _format_accuracy_reply,
    ),
    (
        ("feature", "features", "clue", "clues", "return", "moving average", "volatility", "volume", "numbers", "values"),
        _format_features_reply,
    ),
    (
        ("split", "80/20", "80", "20", "shuffle", "shuffling", "chronological", "leakage", "future", "newest"),
        lambda ctx: _format_split_reply(),
    ),
    (
        ("logistic", "regression", "model", "algorithm", "ai", "how does it work"),
        lambda ctx: _format_model_reply(),
    ),
    (
        ("period", "6mo", "1y", "2y", "5y", "10y", "history", "long", "short", "months", "years"),
        lambda ctx: _format_period_reply(),
    ),
    (
        ("guide", "guidance", "how to", "use", "start", "step", "beginner", "help", "walkthrough"),
        lambda ctx: _format_guidance_reply(),
    ),
    (
        ("ticker", "symbol", "error", "fail", "failed", "missing", "delisted", "no data", "search", "name"),
        lambda ctx: _format_ticker_help_reply(),
    ),
]


def generate_bot_response(question: str, context: dict[str, Any] | None = None) -> str:
    """
    Generate an easy-to-understand educational reply for the user's question
    using the currently loaded stock context when available.
    """
    cleaned = question.strip().lower()
    if not cleaned:
        return "Type a question below or click any suggested question button."

    if cleaned in {"hi", "hello", "hey", "thanks", "thank you"}:
        stock_note = (
            f" We currently have **{_display_name(context)}** loaded."
            if context
            else ""
        )
        return (
            f"Hello!{stock_note} Click any suggested question above or ask me in "
            "plain words about the outlook, charts, or market clues."
        )

    for keywords, builder in INTENT_RULES:
        if any(keyword in cleaned for keyword in keywords):
            return builder(context)

    return (
        "I am here to explain everything in simple words! Try asking:\n"
        "- *\"What does today's AI guess mean in simple words?\"*\n"
        "- *\"Did the AI beat simple guessing?\"*\n"
        "- *\"What are the 6 market clues the AI looks at?\"*\n"
        "- *\"How do I use this app step by step?\"*"
    )


# =============================================================================
# 4. STOCK DATA, PAST-ONLY FEATURES, MODEL, CHARTS & MAIN APP
# =============================================================================

# List of feature column names used by the model.
FEATURE_COLUMNS = [
    "Return_1d",
    "Return_5d",
    "MA_5",
    "MA_20",
    "Volatility_20",
    "Volume_Change",
]


@st.cache_data(ttl=300, show_spinner=False)
def download_stock_data(ticker: str, period: str) -> pd.DataFrame:
    """Download daily historical stock data from Yahoo Finance via yfinance."""
    # auto_adjust=False ensures both 'Close' and 'Adj Close' columns are returned.
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        return pd.DataFrame()

    # Newer versions of yfinance may return MultiIndex columns like ('Close', 'AAPL').
    # Flatten them so we have simple column names such as 'Close' and 'Adj Close'.
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        else:
            df.columns = df.columns.get_level_values(0)

    # Sort chronologically from oldest to newest and remove timezone info for plotting.
    df = df.sort_index().copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create model features strictly from past and current data (no future leakage).

    Features:
    - Return_1d: 1-day percentage return of Adjusted Close
    - Return_5d: 5-day percentage return of Adjusted Close
    - MA_5: 5-day trailing moving average of Adjusted Close
    - MA_20: 20-day trailing moving average of Adjusted Close
    - Volatility_20: 20-day rolling standard deviation of 1-day returns
    - Volume_Change: 1-day percentage change in trading Volume
    """
    data = df.copy()

    # Fall back to 'Close' only if 'Adj Close' is missing from the data source.
    if "Adj Close" not in data.columns and "Close" in data.columns:
        data["Adj Close"] = data["Close"]

    adj_close = data["Adj Close"]

    # pct_change(n) compares today's value to n trading days ago (past data only).
    data["Return_1d"] = adj_close.pct_change(1)
    data["Return_5d"] = adj_close.pct_change(5)

    # rolling(window=n) looks backward over the last n trading days (including today).
    data["MA_5"] = adj_close.rolling(window=5).mean()
    data["MA_20"] = adj_close.rolling(window=20).mean()
    data["Volatility_20"] = data["Return_1d"].rolling(window=20).std()

    # Track daily percentage change in volume.
    data["Volume_Change"] = data["Volume"].pct_change(1)

    # Replace infinite values (for example, if volume was 0 on a day) with NaN.
    data = data.replace([float("inf"), float("-inf")], float("nan"))

    # Shift Adjusted Close backward by 1 row so each day sees the NEXT day's price as the label.
    # The very last trading day will have NaN here because tomorrow's price is not known yet.
    data["Next_Adj_Close"] = adj_close.shift(-1)

    return data


def train_and_evaluate(model_df: pd.DataFrame) -> dict:
    """
    Train a LogisticRegression classifier using a chronological 80/20 split
    and compare its accuracy against a majority-class baseline.
    """
    X = model_df[FEATURE_COLUMNS]
    y = model_df["Target"]

    # shuffle=False keeps time order intact so we train on the past and test on newer data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    if y_train.nunique() < 2:
        raise ValueError(
            "The training set contains only one target class (all Up or all Down). "
            "Please select a longer historical period."
        )

    # StandardScaler is placed inside a Pipeline so it fits ONLY on X_train,
    # preventing test-set information from leaking into feature scaling.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)

    # Evaluate model predictions on the chronological test set.
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    # Majority-class baseline: always predict whichever class appeared most often in y_train.
    majority_class = int(y_train.mode().iloc[0])
    baseline_preds = [majority_class] * len(y_test)
    baseline_accuracy = accuracy_score(y_test, baseline_preds)

    return {
        "model": model,
        "test_accuracy": test_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "majority_class": majority_class,
        "X_train": X_train,
        "X_test": X_test,
    }


def _apply_dark_chart_style(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply consistent obsidian-and-gold dark styling to a matplotlib Axes."""
    ax.set_facecolor(CHART_THEME["ax_bg"])
    ax.tick_params(colors=CHART_THEME["text"], labelsize=9)
    ax.xaxis.label.set_color(CHART_THEME["muted"])
    ax.yaxis.label.set_color(CHART_THEME["muted"])
    ax.title.set_color("#FFFFFF")
    ax.grid(axis=grid_axis, color=CHART_THEME["grid"], linestyle="--", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")


def plot_closing_prices(
    df: pd.DataFrame,
    ticker: str,
    test_start_date: pd.Timestamp | None = None,
) -> plt.Figure:
    """
    Create a luxury dark-themed matplotlib chart of historical closing prices,
    5-day & 20-day trend averages, and the 80/20 train/test split boundary.
    """
    price_col = "Close" if "Close" in df.columns else "Adj Close"
    close_series = df[price_col]
    ma_5 = close_series.rolling(window=5).mean()
    ma_20 = close_series.rolling(window=20).mean()

    fig, ax = plt.subplots(figsize=(10, 4.4), facecolor=CHART_THEME["fig_bg"])
    ax.plot(
        df.index,
        close_series,
        color=CHART_THEME["price"],
        linewidth=2.1,
        label="Daily Closing Price",
    )
    ax.fill_between(
        df.index,
        close_series,
        close_series.min(),
        color=CHART_THEME["price"],
        alpha=0.08,
    )
    ax.plot(
        df.index,
        ma_5,
        color=CHART_THEME["ma5"],
        linewidth=1.4,
        linestyle="--",
        label="5-Day Avg (Short Trend)",
    )
    ax.plot(
        df.index,
        ma_20,
        color=CHART_THEME["ma20"],
        linewidth=1.6,
        alpha=0.95,
        label="20-Day Avg (Monthly Trend)",
    )

    if test_start_date is not None:
        ax.axvline(
            test_start_date,
            color=CHART_THEME["gold"],
            linestyle=":",
            linewidth=1.7,
            label="Train (80%) | Test (20%) Split",
        )
        ax.axvspan(
            test_start_date,
            df.index.max(),
            color=CHART_THEME["test_shade"],
            alpha=0.55,
        )

    ax.set_title(
        f"{ticker} — Closing Price & Trend Averages",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price")
    _apply_dark_chart_style(ax, grid_axis="both")
    legend = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color(CHART_THEME["text"])

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_model_overview(context: dict) -> plt.Figure:
    """
    Create a luxury 2-panel bar chart comparing model accuracy against
    the simple baseline and showing next-day Bullish (Up) vs. Bearish (Down) chances.
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10, 3.8), facecolor=CHART_THEME["fig_bg"]
    )

    # Panel 1: Accuracy comparison (%)
    acc_labels = ["Our Model\n(Test Score)", "Simple Baseline\n(Most Common)"]
    acc_values = [
        context["test_accuracy"] * 100,
        context["baseline_accuracy"] * 100,
    ]
    bars1 = ax1.bar(
        acc_labels,
        acc_values,
        color=[CHART_THEME["gold"], CHART_THEME["baseline"]],
        width=0.48,
    )
    ax1.axhline(
        50,
        color=CHART_THEME["muted"],
        linestyle="--",
        linewidth=1.1,
        label="50% Coin Flip",
    )
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Correct Guesses (%)")
    ax1.set_title("1. Model Score vs. Simple Baseline", fontsize=11, fontweight="bold")
    _apply_dark_chart_style(ax1, grid_axis="y")
    leg1 = ax1.legend(
        loc="upper right",
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.5,
    )
    for text in leg1.get_texts():
        text.set_color(CHART_THEME["text"])
    for bar, val in zip(bars1, acc_values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
            color="#FFFFFF",
        )

    # Panel 2: Next-day Bull vs. Bear probability (%)
    prob_up = context["prob_up"] * 100
    prob_down = 100.0 - prob_up
    dir_labels = ["Bullish (▲ Up)\nProfit Bias", "Bearish (▼ Down)\nLoss / Flat Bias"]
    dir_values = [prob_up, prob_down]
    bars2 = ax2.bar(
        dir_labels,
        dir_values,
        color=[CHART_THEME["bull"], CHART_THEME["bear"]],
        width=0.48,
    )
    ax2.axhline(
        50,
        color=CHART_THEME["muted"],
        linestyle="--",
        linewidth=1.1,
        label="50% Unsure Line",
    )
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Model Chance (%)")
    ax2.set_title("2. Bull vs. Bear Next-Day Chance", fontsize=11, fontweight="bold")
    _apply_dark_chart_style(ax2, grid_axis="y")
    leg2 = ax2.legend(
        loc="upper right",
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.5,
    )
    for text in leg2.get_texts():
        text.set_color(CHART_THEME["text"])
    for bar, val in zip(bars2, dir_values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
            color="#FFFFFF",
        )

    fig.tight_layout()
    return fig


def render_sidebar_guidance() -> bool:
    """Display the proper guidance toggle and step-by-step checklist in the sidebar."""
    with st.sidebar:
        st.markdown("### 🐂 STOCK MARKET EDUCATE BY AI")
        st.divider()
        st.header("📘 Guidance Options")
        show_guidance = st.checkbox(
            "Show Beginner Guidance & Interpretation",
            value=True,
            help="Displays step-by-step help and a plain-English summary of the results.",
        )

        if show_guidance:
            st.subheader("Step-by-Step Guide")
            for title, description in GUIDANCE_STEPS:
                st.markdown(f"**{title}**\n\n{description}")

        st.divider()
        st.caption(
            "Educational use only — no trading features and no guarantee of future stock performance."
        )
    return show_guidance


def render_faq_section() -> None:
    """Display expandable Frequently Asked Questions (F&A) for beginners."""
    st.subheader("❓ Frequently Asked Questions (FAQ)")
    for item in FAQ_ITEMS:
        with st.expander(item["question"]):
            st.write(item["answer"])


def _submit_chat_question(question: str, context: dict | None) -> None:
    """Append a user question and the educational assistant's reply to chat history."""
    st.session_state.chat_messages.append({"role": "user", "content": question})
    reply = generate_bot_response(question, context)
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})


def render_chatbot_section(context: dict | None) -> None:
    """Display suggested question buttons and the interactive Q&A chatbot."""
    st.subheader("💬 Q&A Chatbot & Suggested Questions")
    st.write(
        "Click a suggested question or type your own below to ask about the current "
        "prediction, accuracy vs. baseline, features, or how to use the app."
    )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I am your educational stock app assistant. Pick a suggested "
                    "question below or ask me anything about the model, features, or results."
                ),
            }
        ]

    # Show clickable suggested questions in a tidy 2-column layout.
    st.markdown("**Suggested Questions:**")
    col_left, col_right = st.columns(2)
    for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
        target_col = col_left if idx % 2 == 0 else col_right
        if target_col.button(suggestion, key=f"suggest_q_{idx}", width="stretch"):
            _submit_chat_question(suggestion, context)
            st.rerun()

    header_col, clear_col = st.columns([4, 1])
    with header_col:
        st.markdown("**Conversation:**")
    with clear_col:
        if st.button("Clear Chat", width="stretch"):
            st.session_state.chat_messages = [
                {
                    "role": "assistant",
                    "content": "Chat cleared! Click a suggestion or ask a new question.",
                }
            ]
            st.rerun()

    # Render chat history inside a scrollable container.
    chat_box = st.container(height=340)
    with chat_box:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Keep chat_input at top-level main flow for reliable Streamlit layout behavior.
    user_prompt = st.chat_input(
        "Ask a question (e.g., 'What are the 6 market clues?' or 'Did the AI beat simple guessing?')..."
    )
    if user_prompt:
        _submit_chat_question(user_prompt, context)
        st.rerun()


def load_and_evaluate_stock(ticker: str, period: str) -> tuple[dict | None, str | None]:
    """
    Download stock data, engineer past-only features, train LogisticRegression,
    and return (results_bundle, error_message).
    """
    try:
        raw_df = download_stock_data(ticker, period)
    except Exception as exc:
        return None, f"Failed to load data for {ticker}: {exc}"

    if raw_df.empty:
        hint = (
            f" Tip: Pick a company from the Select Stock list, or for Indian companies try {ticker}.NS (NSE) or {ticker}.BO (BSE)."
            if "." not in ticker and not ticker.startswith("^")
            else " Please check the company name or select another stock from the list."
        )
        return (
            None,
            f"No historical data was found for '{ticker}'.{hint}",
        )

    required_price_col = "Adj Close" in raw_df.columns or "Close" in raw_df.columns
    if not required_price_col or "Volume" not in raw_df.columns:
        return (
            None,
            f"Downloaded data for '{ticker}' is missing expected price or volume columns.",
        )

    featured_df = build_features(raw_df)
    feature_ready_df = featured_df.dropna(subset=FEATURE_COLUMNS)
    if feature_ready_df.empty:
        return (
            None,
            "Not enough historical trading days to compute 20-day features. "
            "Please select a longer historical period.",
        )

    latest_row = feature_ready_df.iloc[[-1]]
    latest_date = latest_row.index[0].strftime("%Y-%m-%d")
    latest_adj_close = float(latest_row["Adj Close"].iloc[0])

    # Training/testing rows must also have a known next-day adjusted close.
    model_df = feature_ready_df.dropna(subset=["Next_Adj_Close"]).copy()
    model_df["Target"] = (
        model_df["Next_Adj_Close"] > model_df["Adj Close"]
    ).astype(int)

    if len(model_df) < 25:
        return (
            None,
            f"Only {len(model_df)} usable rows remain after building 20-day features. "
            "Please select a longer historical period.",
        )

    try:
        results = train_and_evaluate(model_df)
    except ValueError as exc:
        return None, str(exc)

    model = results["model"]
    latest_features = latest_row[FEATURE_COLUMNS]
    latest_pred = int(model.predict(latest_features)[0])
    latest_proba = model.predict_proba(latest_features)[0]

    predicted_direction = (
        "Higher (Up)" if latest_pred == 1 else "Lower or Same (Down)"
    )

    context = {
        "ticker": ticker,
        "period": period,
        "latest_date": latest_date,
        "latest_adj_close": latest_adj_close,
        "predicted_direction": predicted_direction,
        "prob_up": float(latest_proba[1]),
        "confidence": float(latest_proba[latest_pred]),
        "test_accuracy": results["test_accuracy"],
        "baseline_accuracy": results["baseline_accuracy"],
        "majority_class": results["majority_class"],
        "train_rows": len(results["X_train"]),
        "test_rows": len(results["X_test"]),
        "test_start_date": results["X_test"].index.min(),
        "train_range": (
            f"{results['X_train'].index.min().strftime('%Y-%m-%d')} to "
            f"{results['X_train'].index.max().strftime('%Y-%m-%d')}"
        ),
        "test_range": (
            f"{results['X_test'].index.min().strftime('%Y-%m-%d')} to "
            f"{results['X_test'].index.max().strftime('%Y-%m-%d')}"
        ),
        "latest_features": {
            col: float(latest_features[col].iloc[0]) for col in FEATURE_COLUMNS
        },
    }

    return {
        "raw_df": raw_df,
        "context": context,
    }, None


def render_stock_selector() -> tuple[dict[str, str] | None, str]:
    """
    Render region filter, company-name search, matching stock dropdown,
    and historical period selector for Indian and foreign stocks.
    """
    row1_col1, row1_col2 = st.columns([1.2, 2])
    with row1_col1:
        selected_region = st.selectbox(
            "1. Market Region (India or Foreign)",
            options=REGION_OPTIONS,
            index=0,
            help="Filter stocks by India (NSE/BSE) or foreign markets (US, Europe, Asia-Pacific, Canada/LatAm).",
        )
    with row1_col2:
        search_query = st.text_input(
            "2. Search Any Stock by Name or Symbol",
            value="",
            placeholder="Type a company name (e.g., Reliance, Tata Motors, Toyota, Samsung, Apple)...",
            help="Search both Indian and foreign stocks by their company name or ticker symbol.",
        )

    matches = find_matching_stocks(search_query, selected_region, include_live_search=True)

    # If the user typed a symbol directly that didn't appear in search results, offer it as a fallback.
    raw_query = search_query.strip().strip(".,").upper()
    if raw_query and " " not in raw_query and not any(m["symbol"] == raw_query for m in matches):
        inferred_region = classify_region(raw_query)
        matches.append(
            {
                "name": raw_query,
                "symbol": raw_query,
                "exchange": "",
                "region": inferred_region,
                "label": f"Use exact symbol: {raw_query} [{inferred_region}]",
            }
        )

    row2_col1, row2_col2 = st.columns([2.2, 1])
    with row2_col1:
        if matches:
            label_to_item = {item["label"]: item for item in matches}
            selected_label = st.selectbox(
                "3. Select Stock by Name",
                options=list(label_to_item.keys()),
                index=0,
                help="Choose the stock you want to analyze.",
            )
            selected_stock = label_to_item[selected_label]
        else:
            st.selectbox(
                "3. Select Stock by Name",
                options=["No matching stocks found — try another name or region"],
                index=0,
                disabled=True,
            )
            selected_stock = None

    with row2_col2:
        period_labels = {
            "6mo": "6 Months",
            "1y": "1 Year",
            "2y": "2 Years",
            "5y": "5 Years",
            "10y": "10 Years",
        }
        period = st.selectbox(
            "4. Historical Period",
            options=list(period_labels.keys()),
            index=2,
            format_func=lambda key: period_labels[key],
            help="Choose how many years or months of past market history to study.",
        )

    return selected_stock, period


def main() -> None:
    """Run the Streamlit web application."""
    st.set_page_config(
        page_title="STOCK MARKET EDUCATE BY AI",
        page_icon="🐂",
        layout="wide",
    )

    inject_luxury_css()
    show_guidance = render_sidebar_guidance()
    render_hero_banner()

    # User input controls for region, stock-name search, and lookback period.
    selected_stock, period = render_stock_selector()
    stock_context = None
    raw_df = None
    stock_name = ""
    ticker = ""

    if selected_stock is None:
        st.warning("No matching stock selected. Try clearing the search box or choosing 'All Regions (India & Foreign)'.")
    else:
        ticker = selected_stock["symbol"]
        stock_name = selected_stock["name"]
        stock_region = selected_stock["region"]
        stock_exchange = selected_stock["exchange"]

        with st.spinner(f"Loading market data for {stock_name} ({ticker})..."):
            bundle, error_message = load_and_evaluate_stock(ticker, period)

        if error_message:
            st.error(error_message)
        elif bundle is not None:
            stock_context = bundle["context"]
            stock_context["stock_name"] = stock_name
            stock_context["region"] = stock_region
            raw_df = bundle["raw_df"]

            render_stock_header_and_kpis(
                stock_name=stock_name,
                ticker=ticker,
                stock_region=stock_region,
                stock_exchange=stock_exchange,
                is_india=is_indian_region(stock_region),
                context=stock_context,
            )

            st.caption(
                f"Training window (oldest 80%): **{stock_context['train_rows']}** days ({stock_context['train_range']}) · "
                f"Test window (newest 20%): **{stock_context['test_rows']}** days ({stock_context['test_range']})."
            )

    tab_charts, tab_guide = st.tabs(
        ["📊 Market Charts & Insights", "📘 Beginner Guide & FAQ"]
    )

    with tab_charts:
        if stock_context is None or raw_df is None:
            st.info("Select a valid Indian or foreign stock above to view charts and market insights.")
        else:
            if show_guidance:
                with st.expander(
                    "📘 Simple Summary: What Do These Numbers Mean?",
                    expanded=True,
                ):
                    st.markdown(build_guided_interpretation(stock_context))

            st.subheader("Visual Score & Bull / Bear Next-Day Chance")
            overview_fig = plot_model_overview(stock_context)
            st.pyplot(overview_fig)
            plt.close(overview_fig)
            st.caption(
                "How to read these bars: **Left** compares our model's test score against simple baseline guessing "
                "and a 50% coin flip. **Right** compares Bullish (▲ Up) vs. Bearish (▼ Down) chances for the next day."
            )

            st.subheader("Historical Closing Prices & Trend Lines")
            fig = plot_closing_prices(
                raw_df,
                f"{stock_name} ({ticker})" if stock_name != ticker else ticker,
                test_start_date=stock_context["test_start_date"],
            )
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "How to read this chart: The **blue line** is the daily closing price. When the **gold 5-day average** "
                "stays above the **emerald 20-day average**, recent prices are trending upward. The **shaded right section** "
                "shows the newest 20% of days used to test the model."
            )

            with st.expander("View Latest 6 Market Clues"):
                st.write(
                    "These 6 indicators are calculated only from past and current trading days as of "
                    f"**{stock_context['latest_date']}**:"
                )
                feats = stock_context["latest_features"]
                readable_rows = pd.DataFrame(
                    [
                        {
                            "Market Clue": "1-Day Price Change",
                            "Current Value": f"{feats['Return_1d']:+.2%}",
                            "Simple Meaning": "Price change from yesterday to today",
                        },
                        {
                            "Market Clue": "5-Day Price Change",
                            "Current Value": f"{feats['Return_5d']:+.2%}",
                            "Simple Meaning": "Price change over the past 5 trading days",
                        },
                        {
                            "Market Clue": "5-Day Average Price",
                            "Current Value": f"{feats['MA_5']:.2f}",
                            "Simple Meaning": "Average share price over the last week",
                        },
                        {
                            "Market Clue": "20-Day Average Price",
                            "Current Value": f"{feats['MA_20']:.2f}",
                            "Simple Meaning": "Average share price over the last month",
                        },
                        {
                            "Market Clue": "20-Day Price Volatility",
                            "Current Value": f"{feats['Volatility_20']:.2%}",
                            "Simple Meaning": "Typical size of daily up-and-down swings",
                        },
                        {
                            "Market Clue": "Daily Trading Volume Change",
                            "Current Value": f"{feats['Volume_Change']:+.2%}",
                            "Simple Meaning": "Change in shares traded vs. yesterday",
                        },
                    ]
                )
                st.dataframe(readable_rows, width="stretch", hide_index=True)

    with tab_guide:
        st.subheader("🧭 5-Step Beginner Walkthrough")
        for title, desc in GUIDANCE_STEPS:
            st.markdown(f"**{title}** — {desc}")
        st.divider()
        render_faq_section()

    st.divider()
    render_chatbot_section(stock_context)


if __name__ == "__main__":
    main()
