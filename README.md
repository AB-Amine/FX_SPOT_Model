# Amine Bazaoui | Institutional AI Analytics Terminal

A Streamlit-based AI trading dashboard for EUR/USD market analysis. The project combines live market data ingestion, technical feature engineering, a trained Bi-LSTM deep learning model, and account-aware risk management into one interactive financial analytics terminal.

## Overview

This dashboard is designed as a decision-support system for quantitative trading research. It fetches live EUR/USD data from Yahoo Finance, engineers the same features used by the model pipeline, standardizes the data with a saved scaler, and sends a 60-step feature tensor into a trained Bi-LSTM model.

The dashboard then converts model output and live market structure into a clear trading decision: BUY, SELL, or HOLD. It also calculates risk-based position sizing and projected profit/loss using the user's account settings.

## Key Features

- Live EUR/USD data ingestion using `yfinance`
- Bi-LSTM inference with a saved Keras model
- Feature engineering for:
  - Log returns
  - 10-period volatility
  - MACD
  - RSI 14
  - Distance from SMA 50
- Robust preprocessing with NaN handling before inference
- Interactive Streamlit sidebar for account balance, risk %, stop loss, reward multiple, and data interval
- Signal decision cards showing model confidence and signal strength
- Dynamic risk-reward table with:
  - Entry price
  - Position size
  - Risk amount
  - Stop-loss price
  - Take-profit price
  - Projected profit
  - Projected loss
- Plotly candlestick chart with SMA 20 and SMA 50 overlays
- Market snapshot showing spot price, latest move, 24-bar range, and trend state
- Backtest credibility metrics displayed in the dashboard

## Project Structure

```text
.
├── app.py                # Main Streamlit dashboard
├── eurusd_model.keras    # Trained Bi-LSTM model
├── scaler.gz             # Saved feature scaler
├── README.md             # Project documentation
└── .gitignore            # Git ignore rules
```

## Model Feature List

The model expects the following feature order:

```python
["Log_Ret", "Vol_10", "MACD", "RSI_14", "Dist_SMA_50"]
```

The inference tensor shape is:

```text
(1, 60, 5)
```

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install streamlit tensorflow yfinance pandas numpy plotly joblib scikit-learn
```

## Running the Dashboard

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How It Works

1. The dashboard downloads EUR/USD candles from Yahoo Finance.
2. The feature pipeline calculates log returns, volatility, MACD, RSI, and SMA distance.
3. Rows with missing feature values are removed before inference.
4. The latest 60 clean observations are standardized using `scaler.gz`.
5. The Bi-LSTM model generates predictive outputs.
6. The app calculates a final signal strength using model output and market structure.
7. A BUY, SELL, or HOLD decision is displayed.
8. The risk engine calculates trade size and projected outcomes based on the user's sidebar inputs.

## Risk Management Logic

The risk amount is calculated as:

```text
Risk Amount = Account Balance x Risk Per Trade
```

Position size is calculated from the risk amount and stop-loss distance. For BUY trades, the stop loss is below the entry price and the take profit is above it. For SELL trades, the stop loss is above the entry price and the take profit is below it.

## Dashboard Metrics

The terminal displays the following validation metrics:

- Annualized Sharpe Ratio: 41.07
- Profit Factor: 15.35
- Executed Win Rate: 25.00%
- Model Class: Bi-LSTM

## Disclaimer

This project is for educational, research, and portfolio demonstration purposes only. It is not financial advice and should not be used as a live trading system without further validation, risk controls, and professional review.

