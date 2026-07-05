import os
from openai import OpenAI
from dotenv import load_dotenv

try:
    import streamlit as st
except ImportError:
    st = None

load_dotenv()


def get_openai_key():
    # First try Streamlit Cloud secrets
    if st is not None:
        try:
            if "OPENAI_API_KEY" in st.secrets:
                return st.secrets["OPENAI_API_KEY"]
        except Exception:
            pass

    # Then try local .env file
    return os.getenv("OPENAI_API_KEY")


def generate_llm_memo(ticker, company_name, metrics, news_titles, etfs, attention_text, short_text):
    """
    Real LLM memo generator.
    The LLM explains structured dashboard data.
    It does not execute trades or access financial accounts.
    """

    api_key = get_openai_key()

    if not api_key:
        return "No OpenAI API key found. Add OPENAI_API_KEY to your .env file."

    client = OpenAI(api_key=api_key)

    data_summary = f"""
Company: {company_name}
Ticker: {ticker}

Price and risk:
Latest price: {metrics.get("latest_price")}
Period return: {metrics.get("return_period")}
Volatility: {metrics.get("volatility")}
Max drawdown: {metrics.get("max_drawdown")}
Risk score: {metrics.get("risk_score")}

Technical indicators:
RSI: {metrics.get("latest_rsi")}
RSI signal: {metrics.get("rsi_signal")}
MACD: {metrics.get("latest_macd")}
MACD signal: {metrics.get("latest_macd_signal")}
MACD interpretation: {metrics.get("macd_signal_text")}
20-day moving average: {metrics.get("ma20")}
50-day moving average: {metrics.get("ma50")}
Trend signal: {metrics.get("trend_signal")}
Bollinger signal: {metrics.get("bollinger_signal")}
OBV signal: {metrics.get("obv_signal")}
ATR: {metrics.get("latest_atr")}

Entry and risk-control:
Support: {metrics.get("support")}
Resistance: {metrics.get("resistance")}
Conservative entry: {metrics.get("conservative_entry")}
Breakout entry: {metrics.get("breakout_entry")}
Stop-loss estimate: {metrics.get("stop_loss")}
Rule-based recommendation: {metrics.get("recommendation")}
Decision score: {metrics.get("decision_score")}

Other data:
ETF exposure: {etfs}
Attention interpretation: {attention_text}
Short float interpretation: {short_text}
Recent news titles: {news_titles}
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=f"""
You are an educational financial research assistant for a university project.

Use only the dashboard data below.
Do not invent numbers.
Do not claim certainty.
Do not execute trades.
Do not present this as professional financial advice.

Write a professional investment research memo with:

1. Executive summary
2. Bullish factors
3. Bearish factors
4. Technical analysis interpretation
5. Risk analysis
6. Possible entry strategy
7. Buy/Hold/Sell educational research signal
8. What extra data a human analyst should check
9. Final disclaimer

Dashboard data:
{data_summary}
"""
    )

    return response.output_text