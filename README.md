# Portfolio Lab Optimizer

Interactive portfolio construction, risk analytics, and cost-aware rebalancing platform.

## Live Demo
[Open the live application](https://portfolio-lab-optimizer-justus.streamlit.app)

## Overview
Portfolio Lab Optimizer is an interactive web application for analyzing,
optimizing, and rebalancing investment portfolios using historical market data.

## Features
- Import a portfolio using tickers or CSV/XLSX files
- Retrieve historical price data through Yahoo Finance
- Calculate return, volatility, Sharpe ratio, and maximum drawdown
- Run Monte-Carlo portfolio optimization
- Compare maximum-Sharpe and minimum-volatility portfolios
- Generate cost-aware rebalancing recommendations
- Backtest portfolio allocations and export results as CSV

## Tech Stack
- Python
- Streamlit
- pandas and NumPy
- yfinance
- Plotly
- SciPy

## Run Locally
```bash
git clone https://github.com/Justus-Philippsen/portfolio-lab-optimizer.git
cd portfolio-lab-optimizer
pip install -r requirements.txt
streamlit run app.py
```

## Deployment
The application is deployed with Streamlit Community Cloud.

**Live app:** https://portfolio-lab-optimizer-justus.streamlit.app

## Disclaimer
This project is for educational and analytical purposes only. It does not constitute financial advice.

## License
MIT
