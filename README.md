# 📊 Bitcoin Sentiment vs Trader Performance Analysis

## 🚀 Assignment Submission for Primetrade.ai Hiring Process

This project explores the relationship between **Bitcoin market sentiment (Fear & Greed Index)** and **trader performance using Hyperliquid historical trading data**.

The goal is to uncover patterns that can help design smarter trading strategies.

---

# 📁 Datasets Used

## 1️⃣ Fear & Greed Index
Columns:
- date
- classification
- sentiment score

## 2️⃣ Hyperliquid Historical Trader Data
Columns include:
- Account
- Coin
- Execution Price
- Size USD
- Side
- Closed PnL
- Fee
- Timestamp
- Direction

---

# 🎯 Objectives

- Analyze how sentiment impacts trader profitability
- Identify profitable market conditions
- Discover trader behavior patterns
- Build ML model to predict profitable trades
- Deliver actionable insights

---

# ⚙️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

# ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

# 📂 Outputs Generated

Inside `outputs/`

- summary_metrics.csv
- sentiment_performance.csv
- top_traders.csv
- feature_importance.csv
- avg_pnl_by_sentiment.png
- hourly_pnl.png
- feature_importance.png
- insights.txt

---

# 🔍 Key Insights

## ✅ Sentiment Drives Performance
Certain sentiment regimes show significantly higher average profitability.

## ✅ Extreme Emotions Create Opportunity
Fear / Greed extremes often lead to stronger trading moves.

## ✅ Time Matters
Some trading hours outperform others.

## ✅ Smart Traders Are Consistent
Top accounts generate strong repeatable returns.

## ✅ Predictive Modeling Works
Machine learning can classify profitable trades using:
- sentiment
- trade size
- fees
- execution price
- trading hour

---

# 📈 Future Improvements

- Add BTC price data
- Use XGBoost / LightGBM
- Build Streamlit dashboard
- Real-time sentiment strategy bot

---

# 🙋 Candidate

**Piyush Tiwari**  
Aspiring Data Scientist | ML Engineer | GenAI Enthusiast

---