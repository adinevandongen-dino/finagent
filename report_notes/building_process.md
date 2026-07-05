# FinAgent Building Process Log

## Project goal
We are building an AI-assisted fintech dashboard for Tesla, Nvidia and Apple. The dashboard supports financial research, investment/trade idea generation, and practice in gathering and processing financial data.

## Selected tickers
- TSLA: Tesla
- NVDA: Nvidia
- AAPL: Apple

## Dashboard layers
- Price
- News
- 13F / institutional ownership
- ETF exposure
- Attention gauge
- Analyst coverage
- Short float
- Technical analysis indicators
- Risk and entry scoring
- Rule-based / LLM investment memo

## Tools used
- Python
- VS Code
- Streamlit
- yfinance
- pandas
- numpy
- plotly
- manual CSV fallback files
- later: OpenAI or Gemini API for LLM memo

## Version 1: Rule-based dashboard
The first version uses yfinance for live price/company/news data and manual CSV files for data that is difficult to collect reliably through free APIs. The dashboard calculates RSI, MACD, Bollinger Bands, OBV, ATR, support, resistance, risk score, entry zones and a rule-based Buy/Hold/Sell research signal.

## Why rule-based first?
We started with a rule-based model because it is transparent, reproducible and easier to debug. It also reduces hallucination risk because the recommendation is based on visible calculations instead of hidden AI reasoning.

## Planned Version 2: LLM memo
After the dashboard works, we will add a real LLM API layer. The LLM will not calculate the indicators. It will only explain the structured dashboard data in a professional investment memo.

## Errors and issues encountered
- Issue:
- Cause:
- Solution:

## Shortcomings
- Some free APIs have limited access.
- 13F, ETF exposure and short float may require manual fallback data.
- yfinance data may be delayed or incomplete.
- The dashboard is educational and does not execute trades.

## Next improvements
- Add real LLM memo button.
- Improve manual CSVs with verified sources.
- Deploy dashboard on Streamlit Community Cloud.
- Compare models such as GPT, Gemini, Claude and possibly local Llama.