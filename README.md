# Multimodal Trading Analysis Dashboard

A full-stack trading analysis project that combines market price data, technical indicators, social/tweet sentiment features, machine learning classification, trading signal generation, backtesting, MLflow experiment tracking, Evidently monitoring, and a React dashboard.

> **Important:** This project is for education and portfolio demonstration. It is not financial advice. Backtest results do not guarantee future performance.

---

## Project Overview

This project predicts short-term market direction and converts model probabilities into realistic trading signals. The pipeline can be run from the command line or through a FastAPI backend connected to a React dashboard.

The main workflow is:

1. Download historical market data with `yfinance`.
2. Load and filter stock-related tweets/social data.
3. Create technical indicators such as RSI, moving averages, volatility, ATR percentage, and returns.
4. Build tweet/social sentiment features using FinBERT-based sentiment scoring.
5. Train a walk-forward machine learning classifier.
6. Convert predicted probabilities into long/short/cash trading signals.
7. Backtest the strategy with fees, slippage, volatility targeting, cooldown logic, and position sizing.
8. Save performance metrics, equity curves, MLflow runs, and Evidently monitoring reports.
9. Serve results to the React dashboard through FastAPI.

---

## Key Features

- **Multimodal data**: price data, technical indicators, tweets, social sentiment, and optional news sentiment.
- **Walk-forward validation**: avoids training on future data.
- **Calibrated Random Forest model**: produces probability estimates for direction prediction.
- **Realistic trading simulation**: includes fees, slippage, volatility targeting, cooldowns, and max position sizing.
- **MLflow tracking**: logs backtest metrics, classification metrics, artifacts, and trained models.
- **Evidently monitoring**: generates drift and classification monitoring reports.
- **FastAPI backend**: exposes the pipeline to the frontend through `/run`.
- **React dashboard**: visualizes metrics, equity curve, price, signals, comparison tickers, watchlist, and exports.

---

## Project Structure

```text
multimodal_trading_project/
├── src/
│   ├── api.py                    # FastAPI backend
│   ├── config_trading.py         # Trading and risk settings
│   ├── data_utils.py             # Price loading and merge utilities
│   ├── download_data.py          # yfinance + tweet cache download
│   ├── download_social.py        # Optional Hugging Face social datasets
│   ├── experiment_tracking.py    # MLflow helpers
│   ├── indicators.py             # Technical indicators
│   ├── model.py                  # ML model and walk-forward classification
│   ├── monitor_evidently.py      # Evidently monitoring report
│   ├── portfolio.py              # Portfolio/backtest helpers
│   ├── run_pipeline.py           # Main pipeline runner
│   ├── signals.py                # Trading signal generation and performance metrics
│   ├── social_features.py        # Social sentiment feature engineering
│   ├── taxes_germany.py          # Optional German tax calculations
│   └── tweets_features.py        # Tweet filtering and sentiment features
│
├── trading_ui/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
│
├── data/
│   ├── raw/                      # Downloaded market/tweet data
│   ├── social/                   # Optional social parquet/csv files
│   ├── news/                     # Optional ticker news CSV files
│   └── cache/                    # Cached model/features
│
├── outputs/                      # Equity curves, performance JSON, Evidently reports
├── mlruns/                       # Local MLflow runs
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Create and activate a virtual environment

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install the React dashboard dependencies

```powershell
cd trading_ui
npm install
```

---

## Data Setup

From the backend/source folder:

```powershell
cd src
python download_data.py
```

This downloads historical price data and saves files such as:

```text
data/raw/AAPL.csv
data/raw/NVDA.csv
```

Optional social datasets:

```powershell
python download_social.py
```

The pipeline also uses a cached tweet file when available:

```text
data/raw/stock_tweets_filtered.csv
```

Large raw data files should usually **not** be committed to GitHub. Keep them local and explain the source in the README.

---

## Run the Pipeline from the Command Line

From the `src` folder:

```powershell
python run_pipeline.py
```

The script will:

- load price data,
- create indicators,
- create tweet/social sentiment features,
- train the walk-forward classifier,
- generate signals,
- run the backtest,
- log results to MLflow,
- save outputs to the `outputs/` folder.

Expected outputs include:

```text
outputs/equity_AAPL.csv
outputs/performance.json
outputs/performance_formatted.json
outputs/evidently_AAPL.html
```

---

## Run the Backend API

From the `src` folder:

```powershell
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Then open:

```text
http://localhost:8000/docs
```

Main API endpoint:

```text
POST /run
```

Example JSON body:

```json
{
  "ticker": "AAPL"
}
```

---

## Run the React Dashboard

Open a second terminal:

```powershell
cd trading_ui
npm run dev
```

Open the local Vite URL, usually:

```text
http://localhost:5173
```

In the dashboard, set the backend URL to:

```text
http://localhost:8000
```

Then select a ticker and click **Analyze**.

---

## MLflow Tracking

This project uses local MLflow tracking by default:

```text
file:./mlruns
```

To open the MLflow UI from the `src` folder:

```powershell
python -m mlflow ui --backend-store-uri file:./mlruns --port 5000
```

Then open:

```text
http://localhost:5000
```

Optional SQLite backend:

```powershell
$env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
python run_pipeline.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## Model Details

The current model uses a walk-forward classification setup with:

- `RandomForestClassifier`
- calibrated probabilities using `CalibratedClassifierCV`
- technical features
- tweet/social sentiment features
- optional FinBERT news sentiment

The model predicts whether the future return is positive and stores the probability as `P_UP`. The trading logic then converts this probability into long, short, or cash positions.

---

## Example Metrics

A previous AAPL run produced results similar to:

```text
CAGR:          20.3894%
Annual Vol:    12.7404%
Sharpe:         1.82
Max Drawdown: -22.13%
Turnover:       4.59x/year
Avg Trade Ret:  4.403%
Accuracy:      57.40%
Log Loss:       0.6850
```

These results are from a backtest and should not be interpreted as future expected performance.

---

## Data Quality Checks

A helper script can be used to inspect missing values, duplicate dates, suspicious price moves, numeric outliers, and target noise:

```powershell
python check_data_quality.py
```

Example output files:

```text
outputs/data_quality/AAPL_missing_values.csv
outputs/data_quality/AAPL_duplicate_dates.csv
outputs/data_quality/AAPL_suspicious_price_moves.csv
outputs/data_quality/AAPL_numeric_outliers.csv
outputs/data_quality/AAPL_target_noise.csv
```

---

## Notes About Large Files

Do not commit large generated files such as:

```text
data/raw/*.csv
data/social/*.parquet
data/cache/*
outputs/*.csv
mlruns/
```

Recommended `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.pyc
mlruns/
mlflow.db
outputs/
data/raw/
data/social/
data/cache/
*.log
```

---

## Portfolio / GitHub Notes

This repository can be presented as a machine learning engineering project because it includes:

- data ingestion,
- feature engineering,
- NLP sentiment extraction,
- model training,
- walk-forward validation,
- backtesting,
- experiment tracking,
- monitoring,
- API serving,
- frontend dashboard.

For a public GitHub repository, keep the code and README, but avoid uploading large raw datasets. Mention the data sources instead.

---

## Disclaimer

This project is for educational and portfolio purposes only. It is not investment advice, financial advice, or a recommendation to buy or sell any asset. Trading involves risk, and historical backtest performance does not guarantee future results.
