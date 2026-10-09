# BISTSenseAI

### Financial Volatility Prediction & AI-Powered Market Analytics

**BISTSenseAI** is a Python-based financial analytics and machine learning project focused on identifying potential **five-trading-day volatility expansion** in a selected set of 10 Borsa Istanbul (BIST) stocks. It combines historical market data analysis, feature engineering, classification models, an interactive Streamlit dashboard, an OpenAI-powered finance Q&A assistant, and an RSS news feed.

> **Project scope:** An educational and portfolio-oriented risk analytics prototype, not a production trading or investment advisory system. The model estimates volatility-expansion signals, **not stock price direction or guaranteed returns**.

## Project Highlights

- Historical financial time-series analysis for **10 selected BIST stocks**, using a dataset covering **January 2006–May 2026** (subject to each stock's available trading history).
- Data cleaning and validation, including zero-volume filtering, OHLC consistency checks, and duplicate checks.
- **Feature engineering** for returns, moving averages, momentum, volatility, RSI, MFI, calendar cycles, and lagged signals.
- **Predictive modeling** with Logistic Regression, Random Forest, and XGBoost for a binary volatility-expansion target.
- Hyperparameter search with `RandomizedSearchCV`, classification evaluation, and probability-threshold analysis.
- Four-section **Streamlit dashboard** for exploratory analysis, feature engineering, modeling, and results.
- Domain-specific finance assistant using **OpenAI API (`gpt-4o-mini`)** and market-related headlines from **Google News RSS**.

## Problem Definition

The central research question is:

> Can historical market features help classify whether a selected stock will experience relatively high volatility over the next five trading days?

The project frames this as a **binary classification task**:

- **0:** Volatility below the project's high-volatility threshold.
- **1:** Volatility above the project's high-volatility threshold.

The intended target is based on the standard deviation of forward returns over a five-session horizon, with the **80th percentile** used to distinguish high-volatility observations. The application also presents current volatility regimes (LOW / MID / HIGH) and stock-level risk scores.

**Validation note:** The label alignment, stock-boundary handling, time-based splitting, and reported test metrics should be independently rechecked before the results are interpreted as out-of-sample forecasting performance. For this reason, no definitive accuracy or trading-performance claim is made in this README.

## Data & Preparation

**Historical data source:** Yahoo Finance / `yfinance`.

The dataset includes price and trading-volume information (e.g., Open, High, Low, Close, Volume) for the selected stocks. The repository includes `bist_stock_data.csv`, which is loaded by the Streamlit app.

The preparation workflow includes:

1. Parse and order observations by stock and date.
2. Inspect missing values, duplicate stock-date records, and data types.
3. Exclude zero-volume observations according to the project's preprocessing approach.
4. Validate the consistency of OHLC records.
5. Explore distributions, trends, correlations, and trading-volume anomalies.

## Feature Engineering

Features are derived from historical prices, returns, and volume:

| Feature family | Examples |
| --- | --- |
| Returns | 1-, 3-, and 7-day returns; logarithmic returns |
| Trend | 7- and 35-day moving averages; moving-average differences, ratios, and crossover signals |
| Momentum | 3- and 7-day momentum |
| Volatility | Rolling 7- and 14-day volatility; current volatility |
| Technical indicators | RSI (14), MFI (14), overbought/oversold flags |
| Temporal features | Month, day of week, cyclical sine/cosine encoding |
| Lagged features | Previous return, previous RSI, previous signal |

These features represent historical patterns only; their predictive value must be assessed on appropriately separated future observations.

## Modeling & Evaluation

The project compares three classifiers:

- **Logistic Regression** — linear baseline.
- **Random Forest** — tree-ensemble benchmark.
- **XGBoost** — gradient-boosted tree model used for further tuning.

The workflow explores hyperparameter optimization with `RandomizedSearchCV` and evaluates classification predictions using metrics such as precision, recall, F1 score, accuracy, and ROC-AUC. Probability thresholds are also examined alongside a risk-adjusted, trading-style simulation.

**Important:** A backtested threshold or Sharpe ratio is an experimental result, not evidence of profitable live trading. Reported figures are intentionally omitted here pending a reproducible, leakage-checked evaluation.

## Streamlit Application

The dashboard in [`app.py`](app.py) is organized around four tabs:

| Tab | Purpose |
| --- | --- |
| **EDA** | Dataset exploration, quality checks, distributions, and historical patterns |
| **Feature Engineering** | Explanation and visualization of engineered indicators |
| **Modeling & Optimization** | Model comparison, tuning, and evaluation workflow |
| **Results** | Volatility regimes, probability-based risk analysis, and supporting tools |

### AI Assistant

The app integrates **OpenAI's `gpt-4o-mini` through the Chat Completions API**. A system prompt guides the assistant toward BIST stocks, technical indicators, volatility, and risk-related questions, while instructing it not to give investment advice.

The currently documented chatbot interaction sends the **system prompt and the user's question** to the model. It **does not demonstrate retrieval-augmented generation (RAG), model fine-tuning, or automatic access to the trained classifier's outputs**. Answers should not be interpreted as live, data-grounded model explanations.

### Market-Moving Headlines

The application uses `feedparser` and Google News RSS to present headlines related to BIST and the Turkish economy. The news feed is a **separate application feature**; showing headlines does not mean the AI assistant has read or incorporated them into its response.

## Technology Stack

**Language & analysis:** Python, Pandas, NumPy  
**Machine learning:** scikit-learn, XGBoost  
**Visualization & app:** Streamlit, Plotly, Matplotlib, Seaborn  
**Data collection & news:** yfinance, feedparser  
**AI integration:** OpenAI API, GPT-4o mini, system prompting

## Repository Structure

```text
BISTSenseAI/
├── app.py                         # Streamlit dashboard
├── bist_stock_data.csv            # Historical BIST dataset
├── BISTSenseAI_EDASonSunum.py     # Analysis and modeling source
├── BISTSenseAI_EDASonSunum.ipynb  # Analysis notebook
├── UcModelChatGbt.ipynb           # Additional experimentation notebook
├── requirements.txt               # Python dependencies
├── .gitignore
└── README.md
```

## Getting Started

**Prerequisites:** Python 3.10+ is a suggested environment; actual compatibility has not been verified across Python versions. An OpenAI API key is needed for the chatbot and may incur charges.

```bash
git clone https://github.com/gizemsenturk/BISTSenseAI.git
cd BISTSenseAI
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

For the AI assistant, set an environment variable named `OPENAI_API_KEY` or place it in a **local, untracked** `.env` file:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

**Never commit a real API key to GitHub.** The code currently constructs the OpenAI client from this environment variable; without a valid key, the assistant may fail. News feed availability also depends on an external RSS service.

Run the Streamlit dashboard:

```bash
streamlit run app.py
```

These steps describe the repository's intended startup path. They have **not been verified by a clean installation test** in this README preparation.

## Limitations & Next Steps

- Recheck forward-target construction within each stock and verify time-series validation without look-ahead or cross-stock leakage.
- Reproduce model metrics with a clearly defined holdout period and documented training procedure.
- Compare predictions against simple volatility baselines; assess calibration and class imbalance.
- Test the threshold-selection procedure strictly on validation data, separate from the final test set.
- Optionally connect the AI assistant to validated model outputs and referenced source data before calling it context-aware.
- Add reproducible experiment results, dashboard screenshots, and, if available, a public demo URL.

## Author

**Gizem Şentürk**  
[GitHub profile](https://github.com/gizemsenturk) · [LinkedIn](https://www.linkedin.com/in/senturkgizem91/)

---

## Application Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/01-dashboard-overview.png)

### Data Cleaning & Volume Analysis
![Data Cleaning](screenshots/02-data-cleaning.png)

### Model Performance
![Model Performance](screenshots/03-model-performance.png)

### Final Risk Predictions
![Risk Predictions](screenshots/04-risk-predictions.png)

### AI Assistant & Market News
![AI Assistant](screenshots/05-ai-assistant-news.png)
  

*For educational, research, and portfolio demonstration purposes only. Not financial advice.*
