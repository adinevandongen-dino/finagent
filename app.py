import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime
from ai_agent import generate_llm_memo
# -------------------------------------------------
# Page setup
# -------------------------------------------------
st.set_page_config(
    page_title="FinAgent Dashboard",
    page_icon="📊",
    layout="wide"
)

TICKERS = {
    "Tesla (TSLA)": "TSLA",
    "Nvidia (NVDA)": "NVDA",
    "Apple (AAPL)": "AAPL"
}

# -------------------------------------------------
# Helper functions
# -------------------------------------------------
@st.cache_data(ttl=3600)
def load_manual_csv(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(ttl=1800)
def get_price_data(ticker, period="1y"):
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)

    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    hist["Date"] = pd.to_datetime(hist["Date"])
    hist["MA20"] = hist["Close"].rolling(window=20).mean()
    hist["MA50"] = hist["Close"].rolling(window=50).mean()

    return hist


@st.cache_data(ttl=1800)
def get_company_info(ticker):
    stock = yf.Ticker(ticker)

    try:
        info = stock.info
    except Exception:
        info = {}

    return info


@st.cache_data(ttl=1800)
def get_news(ticker):
    stock = yf.Ticker(ticker)

    try:
        news = stock.news
    except Exception:
        news = []

    rows = []

    for item in news[:8]:
        content = item.get("content", item)

        title = content.get("title", item.get("title", "No title"))
        publisher = content.get("provider", {}).get("displayName", item.get("publisher", "Unknown"))
        link = content.get("canonicalUrl", {}).get("url", item.get("link", ""))
        pub_date = content.get("pubDate", item.get("providerPublishTime", ""))

        rows.append({
            "title": title,
            "publisher": publisher,
            "date": pub_date,
            "link": link
        })

    return pd.DataFrame(rows)


@st.cache_data(ttl=1800)
def get_recommendations(ticker):
    stock = yf.Ticker(ticker)

    try:
        rec = stock.recommendations
    except Exception:
        rec = pd.DataFrame()

    if rec is None or rec.empty:
        return pd.DataFrame()

    return rec.reset_index().tail(10)


def calculate_rsi(prices, window=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=window).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def calculate_macd(prices, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_histogram = macd - macd_signal

    return macd, macd_signal, macd_histogram


def calculate_bollinger_bands(prices, window=20, num_std=2):
    middle_band = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()

    upper_band = middle_band + (num_std * std)
    lower_band = middle_band - (num_std * std)

    return upper_band, middle_band, lower_band


def calculate_obv(close, volume):
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()

    return obv


def calculate_atr(hist, window=14):
    high_low = hist["High"] - hist["Low"]
    high_close = np.abs(hist["High"] - hist["Close"].shift())
    low_close = np.abs(hist["Low"] - hist["Close"].shift())

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=window).mean()

    return atr


def calculate_support_resistance(hist, window=60):
    recent = hist.tail(window)

    support = recent["Low"].min()
    resistance = recent["High"].max()

    return support, resistance


def calculate_metrics(hist):
    if hist.empty or len(hist) < 60:
        return {}

    close = hist["Close"]
    volume = hist["Volume"]

    latest_price = close.iloc[-1]
    start_price = close.iloc[0]
    return_period = ((latest_price / start_price) - 1) * 100

    daily_returns = close.pct_change().dropna()
    volatility = daily_returns.std() * np.sqrt(252) * 100

    max_price = close.cummax()
    drawdown = ((close / max_price) - 1) * 100
    max_drawdown = drawdown.min()

    hist["RSI"] = calculate_rsi(close)
    hist["MACD"], hist["MACD_signal"], hist["MACD_histogram"] = calculate_macd(close)
    hist["BB_upper"], hist["BB_middle"], hist["BB_lower"] = calculate_bollinger_bands(close)
    hist["OBV"] = calculate_obv(close, volume)
    hist["ATR"] = calculate_atr(hist)

    latest_rsi = hist["RSI"].iloc[-1]
    latest_macd = hist["MACD"].iloc[-1]
    latest_macd_signal = hist["MACD_signal"].iloc[-1]
    latest_macd_histogram = hist["MACD_histogram"].iloc[-1]

    latest_obv = hist["OBV"].iloc[-1]
    previous_obv = hist["OBV"].iloc[-20] if len(hist) >= 20 else hist["OBV"].iloc[0]

    latest_atr = hist["ATR"].iloc[-1]

    ma20 = hist["MA20"].iloc[-1]
    ma50 = hist["MA50"].iloc[-1]

    bb_upper = hist["BB_upper"].iloc[-1]
    bb_middle = hist["BB_middle"].iloc[-1]
    bb_lower = hist["BB_lower"].iloc[-1]

    support, resistance = calculate_support_resistance(hist)

    # Trend signal
    if latest_price > ma20 > ma50:
        trend_signal = "Bullish"
    elif latest_price < ma20 < ma50:
        trend_signal = "Bearish"
    else:
        trend_signal = "Mixed"

    # RSI signal
    if latest_rsi > 70:
        rsi_signal = "Overbought"
    elif latest_rsi < 30:
        rsi_signal = "Oversold"
    else:
        rsi_signal = "Neutral"

    # MACD signal
    if latest_macd > latest_macd_signal and latest_macd_histogram > 0:
        macd_signal_text = "Bullish momentum"
    elif latest_macd < latest_macd_signal and latest_macd_histogram < 0:
        macd_signal_text = "Bearish momentum"
    else:
        macd_signal_text = "Mixed momentum"

    # Bollinger signal
    if latest_price >= bb_upper:
        bollinger_signal = "Near upper band / possibly extended"
    elif latest_price <= bb_lower:
        bollinger_signal = "Near lower band / possibly oversold"
    else:
        bollinger_signal = "Within normal band range"

    # OBV signal
    if latest_obv > previous_obv:
        obv_signal = "Positive volume pressure"
    elif latest_obv < previous_obv:
        obv_signal = "Negative volume pressure"
    else:
        obv_signal = "Neutral volume pressure"

    # Risk score
    risk_score = min(10, max(1, round((volatility / 10) + abs(max_drawdown) / 20, 1)))

    # Simple decision score
    decision_score = 0

    if trend_signal == "Bullish":
        decision_score += 2
    elif trend_signal == "Bearish":
        decision_score -= 2

    if rsi_signal == "Oversold":
        decision_score += 1
    elif rsi_signal == "Overbought":
        decision_score -= 1

    if macd_signal_text == "Bullish momentum":
        decision_score += 2
    elif macd_signal_text == "Bearish momentum":
        decision_score -= 2

    if obv_signal == "Positive volume pressure":
        decision_score += 1
    elif obv_signal == "Negative volume pressure":
        decision_score -= 1

    if risk_score > 7:
        decision_score -= 1

    if decision_score >= 3:
        recommendation = "Buy / Accumulate"
    elif decision_score <= -3:
        recommendation = "Sell / Avoid"
    else:
        recommendation = "Hold / Wait"

    conservative_entry = max(support, bb_lower)
    breakout_entry = resistance

    if pd.isna(latest_atr):
        stop_loss = latest_price * 0.92
    else:
        stop_loss = latest_price - (2 * latest_atr)

    return {
        "latest_price": latest_price,
        "return_period": return_period,
        "volatility": volatility,
        "max_drawdown": max_drawdown,
        "latest_rsi": latest_rsi,
        "ma20": ma20,
        "ma50": ma50,
        "trend_signal": trend_signal,
        "rsi_signal": rsi_signal,
        "latest_macd": latest_macd,
        "latest_macd_signal": latest_macd_signal,
        "latest_macd_histogram": latest_macd_histogram,
        "macd_signal_text": macd_signal_text,
        "bb_upper": bb_upper,
        "bb_middle": bb_middle,
        "bb_lower": bb_lower,
        "bollinger_signal": bollinger_signal,
        "latest_obv": latest_obv,
        "obv_signal": obv_signal,
        "latest_atr": latest_atr,
        "support": support,
        "resistance": resistance,
        "risk_score": risk_score,
        "decision_score": decision_score,
        "recommendation": recommendation,
        "conservative_entry": conservative_entry,
        "breakout_entry": breakout_entry,
        "stop_loss": stop_loss
    }


def create_price_chart(hist, ticker):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["Close"],
        mode="lines",
        name="Close Price"
    ))

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["MA20"],
        mode="lines",
        name="20-day MA"
    ))

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["MA50"],
        mode="lines",
        name="50-day MA"
    ))

    if "BB_upper" in hist.columns:
        fig.add_trace(go.Scatter(
            x=hist["Date"],
            y=hist["BB_upper"],
            mode="lines",
            name="Bollinger Upper",
            line=dict(dash="dot")
        ))

        fig.add_trace(go.Scatter(
            x=hist["Date"],
            y=hist["BB_lower"],
            mode="lines",
            name="Bollinger Lower",
            line=dict(dash="dot")
        ))

    fig.update_layout(
        title=f"{ticker} Price Chart with Moving Averages and Bollinger Bands",
        xaxis_title="Date",
        yaxis_title="Price",
        height=500
    )

    return fig


def create_macd_chart(hist, ticker):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["MACD"],
        mode="lines",
        name="MACD"
    ))

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["MACD_signal"],
        mode="lines",
        name="Signal Line"
    ))

    fig.add_trace(go.Bar(
        x=hist["Date"],
        y=hist["MACD_histogram"],
        name="MACD Histogram"
    ))

    fig.update_layout(
        title=f"{ticker} MACD",
        xaxis_title="Date",
        yaxis_title="MACD",
        height=400
    )

    return fig


def create_rsi_chart(hist, ticker):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist["Date"],
        y=hist["RSI"],
        mode="lines",
        name="RSI"
    ))

    fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold")

    fig.update_layout(
        title=f"{ticker} RSI",
        xaxis_title="Date",
        yaxis_title="RSI",
        height=350
    )

    return fig


def make_rule_based_memo(ticker, company_name, metrics, attention_row, short_row, etf_df, news_df):
    news_titles = []

    if not news_df.empty and "title" in news_df.columns:
        news_titles = news_df["title"].head(3).tolist()

    etfs = []

    if not etf_df.empty and "etf" in etf_df.columns:
        etfs = etf_df["etf"].tolist()

    attention_text = "Not available"

    if attention_row is not None and not attention_row.empty:
        attention_text = attention_row.iloc[0].get("interpretation", "Not available")

    short_text = "Not available"

    if short_row is not None and not short_row.empty:
        short_text = short_row.iloc[0].get("interpretation", "Not available")

    recommendation = metrics.get("recommendation", "Hold / Wait")
    latest_price = metrics.get("latest_price", np.nan)
    conservative_entry = metrics.get("conservative_entry", np.nan)
    breakout_entry = metrics.get("breakout_entry", np.nan)
    stop_loss = metrics.get("stop_loss", np.nan)

    memo = f"""
### Rule-Based Investment Memo: {company_name} ({ticker})

**1. Dashboard Recommendation**  
**Current signal: {recommendation}**

This recommendation is based on a transparent scoring model using trend, RSI, MACD, OBV, volatility and drawdown. It is for educational use only and is not financial advice.

**2. Current Price and Possible Entry Zones**  
- Latest price: **${latest_price:.2f}**
- Conservative entry zone: around **${conservative_entry:.2f}**
- Breakout entry level: above **${breakout_entry:.2f}**
- Stop-loss estimate: around **${stop_loss:.2f}**

**3. Technical Indicators**  
- RSI: **{metrics.get("latest_rsi", np.nan):.2f}** → {metrics.get("rsi_signal", "N/A")}
- MACD: **{metrics.get("latest_macd", np.nan):.2f}**
- MACD signal line: **{metrics.get("latest_macd_signal", np.nan):.2f}**
- MACD interpretation: **{metrics.get("macd_signal_text", "N/A")}**
- 20-day moving average: **${metrics.get("ma20", np.nan):.2f}**
- 50-day moving average: **${metrics.get("ma50", np.nan):.2f}**
- Trend signal: **{metrics.get("trend_signal", "N/A")}**
- Bollinger Band signal: **{metrics.get("bollinger_signal", "N/A")}**
- OBV volume signal: **{metrics.get("obv_signal", "N/A")}**

**4. Risk Profile**  
- Annualised volatility: **{metrics.get("volatility", np.nan):.2f}%**
- Maximum drawdown: **{metrics.get("max_drawdown", np.nan):.2f}%**
- ATR: **${metrics.get("latest_atr", np.nan):.2f}**
- Dashboard risk score: **{metrics.get("risk_score", "N/A")}/10**

**5. Market Attention**  
{attention_text}

**6. ETF Exposure**  
This asset appears in these ETF/sector exposure groups: {", ".join(etfs) if etfs else "No ETF data available"}.

**7. Short Float Interpretation**  
{short_text}

**8. Recent News Themes**  
{chr(10).join(["- " + title for title in news_titles]) if news_titles else "No recent news pulled from yfinance."}

**9. Final Educational Research Idea**  
For this dashboard, the current output is **{recommendation}**.

- If the signal is Buy/Accumulate, the asset may be interesting near the conservative entry zone or after a confirmed breakout.
- If the signal is Hold/Wait, the dashboard suggests waiting for a clearer technical setup.
- If the signal is Sell/Avoid, the dashboard suggests avoiding new entries until trend or momentum improves.

**10. Limitations**  
This memo does not fully include valuation, earnings quality, macroeconomic conditions, geopolitical risk or real-time institutional trading activity. It is a research-support tool, not a final investment decision.

**Not financial advice. Educational use only.**
"""

    return memo


# -------------------------------------------------
# Load manual CSV data
# -------------------------------------------------
manual_13f = load_manual_csv("data/manual_13f.csv")
manual_etf = load_manual_csv("data/manual_etf_exposure.csv")
manual_short = load_manual_csv("data/manual_short_float.csv")
manual_attention = load_manual_csv("data/manual_attention.csv")

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.title("📊 FinAgent Settings")

selected_name = st.sidebar.selectbox("Select company", list(TICKERS.keys()))
ticker = TICKERS[selected_name]

period = st.sidebar.selectbox(
    "Select price period",
    ["6mo", "1y", "2y", "5y"],
    index=1
)

st.sidebar.markdown("---")
st.sidebar.write("**Project cases:** TSLA, NVDA, AAPL")
st.sidebar.write("**Purpose:** AI-assisted investment research dashboard")

# -------------------------------------------------
# Main dashboard
# -------------------------------------------------
st.title("FinAgent: AI-Assisted Investment Research Dashboard")
st.caption("Educational fintech dashboard for Tesla, Nvidia and Apple")

hist = get_price_data(ticker, period)
info = get_company_info(ticker)
news_df = get_news(ticker)
rec_df = get_recommendations(ticker)

company_name = info.get("longName", selected_name)
sector = info.get("sector", "N/A")
industry = info.get("industry", "N/A")
market_cap = info.get("marketCap", None)

metrics = calculate_metrics(hist)

# Filter manual data
f_13f = manual_13f[manual_13f["ticker"] == ticker] if not manual_13f.empty else pd.DataFrame()
f_etf = manual_etf[manual_etf["ticker"] == ticker] if not manual_etf.empty else pd.DataFrame()
f_short = manual_short[manual_short["ticker"] == ticker] if not manual_short.empty else pd.DataFrame()
f_attention = manual_attention[manual_attention["ticker"] == ticker] if not manual_attention.empty else pd.DataFrame()

# -------------------------------------------------
# Overview section
# -------------------------------------------------
st.header(f"{company_name} ({ticker})")

if metrics:
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Latest price", f"${metrics.get('latest_price', 0):.2f}")
    col2.metric("Period return", f"{metrics.get('return_period', 0):.2f}%")
    col3.metric("Volatility", f"{metrics.get('volatility', 0):.2f}%")
    col4.metric("Recommendation", metrics.get("recommendation", "N/A"))
else:
    st.warning("Not enough price data available to calculate metrics.")

st.write(f"**Sector:** {sector} | **Industry:** {industry}")

if market_cap:
    st.write(f"**Market cap:** ${market_cap:,.0f}")

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tabs = st.tabs([
    "1. Price",
    "2. News",
    "3. 13F / Institutions",
    "4. ETF Data",
    "5. Attention Gauge",
    "6. Analyst Coverage",
    "7. Short Float",
    "8. Technical Analysis",
    "9. Risk + Entry",
    "10. Rule-Based Memo",
    "11. LLM Memo"
])
# 1 Price
with tabs[0]:
    st.subheader("Price Data")

    if hist.empty:
        st.error("No price data available.")
    else:
        st.plotly_chart(create_price_chart(hist, ticker), use_container_width=True)
        st.dataframe(hist.tail(10), use_container_width=True)

# 2 News
with tabs[1]:
    st.subheader("Recent News")

    if news_df.empty:
        st.warning("No recent news pulled from yfinance. Add manual headlines if needed.")
    else:
        for _, row in news_df.iterrows():
            st.markdown(f"**{row['title']}**")
            st.write(f"Publisher: {row['publisher']}")
            if row["link"]:
                st.write(row["link"])
            st.markdown("---")

# 3 13F
with tabs[2]:
    st.subheader("13F / Institutional Ownership")

    st.write(
        "This section shows institutional holders. In this prototype, this uses a manual fallback dataset. "
        "For the final report, verify with SEC 13F or another current source."
    )

    if f_13f.empty:
        st.warning("No 13F/institutional data available.")
    else:
        st.dataframe(f_13f, use_container_width=True)

# 4 ETF
with tabs[3]:
    st.subheader("ETF Exposure")

    st.write("This shows which major ETFs/sectors create indirect exposure to the selected company.")

    if f_etf.empty:
        st.warning("No ETF exposure data available.")
    else:
        st.dataframe(f_etf, use_container_width=True)

# 5 Attention
with tabs[4]:
    st.subheader("Attention Gauge")

    st.write("This is a proxy for retail/public attention. Version 1 uses manual scores.")

    if f_attention.empty:
        st.warning("No attention data available.")
    else:
        score = int(f_attention.iloc[0]["reddit_attention_score"])
        st.progress(score / 10)
        st.metric("Attention score", f"{score}/10")
        st.dataframe(f_attention, use_container_width=True)

# 6 Analyst
with tabs[5]:
    st.subheader("Analyst Coverage")

    st.write("Analyst recommendations are pulled from yfinance when available.")

    if rec_df.empty:
        st.warning("No analyst recommendation data pulled. Use manual/current source for report if needed.")
    else:
        st.dataframe(rec_df, use_container_width=True)

# 7 Short float
with tabs[6]:
    st.subheader("Short Float")

    st.write("Version 1 uses manual interpretation. For final submission, verify short float with current market data.")

    if f_short.empty:
        st.warning("No short float data available.")
    else:
        st.dataframe(f_short, use_container_width=True)

# 8 Technical analysis
with tabs[7]:
    st.subheader("Technical Analysis")

    if not metrics:
        st.warning("Not enough price data for technical analysis.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("RSI", f"{metrics['latest_rsi']:.2f}", metrics["rsi_signal"])
        c2.metric("MACD", f"{metrics['latest_macd']:.2f}", metrics["macd_signal_text"])
        c3.metric("Trend", metrics["trend_signal"])

        c4, c5, c6 = st.columns(3)
        c4.metric("20-day MA", f"${metrics['ma20']:.2f}")
        c5.metric("50-day MA", f"${metrics['ma50']:.2f}")
        c6.metric("OBV signal", metrics["obv_signal"])

        st.markdown("### RSI Chart")
        st.plotly_chart(create_rsi_chart(hist, ticker), use_container_width=True)

        st.markdown("### MACD Chart")
        st.plotly_chart(create_macd_chart(hist, ticker), use_container_width=True)

        st.markdown("### Bollinger Bands")
        b1, b2, b3 = st.columns(3)
        b1.metric("Upper Band", f"${metrics['bb_upper']:.2f}")
        b2.metric("Middle Band", f"${metrics['bb_middle']:.2f}")
        b3.metric("Lower Band", f"${metrics['bb_lower']:.2f}")

        st.info(
            "RSI measures overbought/oversold conditions. MACD measures momentum. "
            "Moving averages show trend direction. Bollinger Bands show price extremes. "
            "OBV estimates volume pressure. ATR helps estimate volatility-based stop-loss levels."
        )

# 9 Risk and entry
with tabs[8]:
    st.subheader("Risk Score and Entry Levels")

    if not metrics:
        st.warning("Not enough data to calculate risk.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk score", f"{metrics['risk_score']}/10")
        c2.metric("Decision score", metrics["decision_score"])
        c3.metric("Recommendation", metrics["recommendation"])

        st.write(f"Annualised volatility: **{metrics['volatility']:.2f}%**")
        st.write(f"Maximum drawdown: **{metrics['max_drawdown']:.2f}%**")
        st.write(f"ATR: **${metrics['latest_atr']:.2f}**")

        st.markdown("### Entry and Risk-Control Levels")

        e1, e2, e3 = st.columns(3)
        e1.metric("Conservative entry", f"${metrics['conservative_entry']:.2f}")
        e2.metric("Breakout entry", f"${metrics['breakout_entry']:.2f}")
        e3.metric("Stop-loss estimate", f"${metrics['stop_loss']:.2f}")

        s1, s2 = st.columns(2)
        s1.metric("Support", f"${metrics['support']:.2f}")
        s2.metric("Resistance", f"${metrics['resistance']:.2f}")

        st.warning(
            "The recommendation is generated by a simple project-level scoring model. "
            "It is not professional financial advice. Fundamental analysis, valuation, earnings data "
            "and macroeconomic context should also be considered."
        )

# 10 Memo
with tabs[9]:
    st.subheader("Rule-Based Investment Memo")

    if not metrics:
        st.warning("Not enough data to generate memo.")
    else:
        memo = make_rule_based_memo(
            ticker=ticker,
            company_name=company_name,
            metrics=metrics,
            attention_row=f_attention,
            short_row=f_short,
            etf_df=f_etf,
            news_df=news_df
        )

        st.markdown(memo)

        st.download_button(
            label="Download memo as text",
            data=memo,
            file_name=f"{ticker}_rule_based_memo.txt",
            mime="text/plain"
        )
# 11 LLM Memo
with tabs[10]:
    st.subheader("Real LLM Investment Memo")

    st.write(
        "This section sends the structured dashboard data to an LLM. "
        "The LLM explains the data but does not execute trades or access financial accounts."
    )

    if not metrics:
        st.warning("Not enough data to generate LLM memo.")
    else:
        if st.button("Generate LLM memo"):
            news_titles = news_df["title"].head(5).tolist() if not news_df.empty and "title" in news_df.columns else []
            etfs = f_etf["etf"].tolist() if not f_etf.empty and "etf" in f_etf.columns else []

            attention_text = "Not available"
            if not f_attention.empty:
                attention_text = f_attention.iloc[0].get("interpretation", "Not available")

            short_text = "Not available"
            if not f_short.empty:
                short_text = f_short.iloc[0].get("interpretation", "Not available")

            with st.spinner("Generating LLM memo..."):
                llm_memo = generate_llm_memo(
                    ticker=ticker,
                    company_name=company_name,
                    metrics=metrics,
                    news_titles=news_titles,
                    etfs=etfs,
                    attention_text=attention_text,
                    short_text=short_text
                )

            st.markdown(llm_memo)

            st.download_button(
                label="Download LLM memo",
                data=llm_memo,
                file_name=f"{ticker}_llm_memo.txt",
                mime="text/plain"
            )
# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("---")
st.caption(
    f"FinAgent prototype generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
    "Educational use only. Not financial advice. No trades are executed."
)