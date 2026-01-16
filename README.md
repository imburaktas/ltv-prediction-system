# 🎮 Player Value & Marketing Intelligence System

A comprehensive data science project for mobile game analytics, focusing on LTV prediction, player segmentation, and user acquisition optimization.

## 📊 Project Overview

This project demonstrates key skills required for a Data Scientist role at mobile gaming companies like Peak Games, Supercell, and Zynga.

### Key Components

| Component | Description | Status |
|-----------|-------------|--------|
| **LTV Prediction** | Predict player lifetime value using ML models | ✅ Complete |
| **Player Segmentation** | RFM-based clustering (Whale/Dolphin/Minnow/Free) | ✅ Complete |
| **UA & ROAS Analysis** | Channel performance, CAC, LTV/CAC optimization | ✅ Complete |
| **Dashboard** | Interactive Streamlit dashboard | ✅ Complete |
| **API** | FastAPI endpoint for real-time predictions | ✅ Complete |

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ltv-prediction-system.git
cd ltv-prediction-system

# Install dependencies
pip install -r requirements.txt
```

### Run Analysis

```bash
cd src
python ltv_analysis.py
```

### Run Dashboard

```bash
cd dashboard
streamlit run app.py
```

### Run API

```bash
cd api
uvicorn api:app --reload --port 8000
```

## 📁 Project Structure

```
ltv_project/
├── data/
│   ├── raw/                    # Original data files
│   │   ├── ad_spend.csv
│   │   ├── user_source.csv
│   │   └── purchases.tsv
│   ├── processed_users.csv     # Processed user data with segments
│   ├── ua_metrics.csv          # UA channel metrics
│   └── model_results.csv       # Model comparison results
├── models/
│   ├── ltv_model.pkl          # Trained LTV model
│   ├── le_source.pkl          # Source label encoder
│   └── le_platform.pkl        # Platform label encoder
├── src/
│   └── ltv_analysis.py        # Main analysis script
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── api/
│   └── api.py                 # FastAPI endpoints
├── requirements.txt
└── README.md
```

## 📈 Key Metrics & Results

### Business Metrics
- **Total Users:** 15,155
- **Paying Users:** 1,378 (9.1%)
- **Total Revenue:** $1,855.10
- **ARPU:** $0.12
- **ARPPU:** $1.35

### Player Segments
| Segment | Users | % Users | Revenue | % Revenue |
|---------|-------|---------|---------|-----------|
| 🐋 Whale | 315 | 2.1% | $410 | 22.1% |
| 🐬 Dolphin | 49 | 0.3% | $127 | 6.9% |
| 🐟 Minnow | 545 | 3.6% | $708 | 38.2% |
| 🐠 Small Fish | 469 | 3.1% | $610 | 32.9% |
| 🆓 Free | 13,777 | 90.9% | $0 | 0% |

### UA Channel Performance
| Channel | Users | CAC | Avg LTV | LTV/CAC | ROAS |
|---------|-------|-----|---------|---------|------|
| TikTok Ads | 1,361 | $2.94 | $0.46 | 0.157 | 0.049 |
| Google Ads | 2,502 | $3.04 | $0.36 | 0.120 | 0.045 |
| Facebook Ads | 2,479 | $3.39 | $0.32 | 0.095 | 0.035 |

### Model Performance
| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| XGBoost | 0.614 | 1.446 | 0.016 |
| LightGBM | 0.614 | 1.446 | 0.016 |
| Random Forest | 0.614 | 1.446 | 0.016 |

> **Note:** Low R² is due to limited features in the dataset. Real-world LTV models use Day 1-7 behavioral data (sessions, levels, IAP attempts) for better predictions.

## 🔧 API Usage

### Predict Single User LTV

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"source": "Facebook Ads", "platform": "ios", "days_since_install": 7, "version_major": 2}'
```

### Response

```json
{
  "predicted_ltv": 0.32,
  "predicted_segment": "Small Fish",
  "confidence": "low",
  "input_data": {
    "source": "Facebook Ads",
    "platform": "ios",
    "days_since_install": 7,
    "version_major": 2
  }
}
```

## 🛠️ Technologies Used

- **Python 3.10+**
- **pandas, numpy** - Data manipulation
- **scikit-learn** - Machine learning
- **XGBoost, LightGBM** - Gradient boosting models
- **Streamlit** - Interactive dashboard
- **FastAPI** - REST API
- **Plotly** - Visualizations

## 📚 Skills Demonstrated

This project covers the following skills commonly requested in mobile gaming Data Scientist roles:

- ✅ LTV Prediction modeling
- ✅ ROAS modeling and analysis
- ✅ User Acquisition optimization
- ✅ Player Segmentation (RFM, K-Means)
- ✅ CAC vs LTV analysis
- ✅ Marketing KPI analysis
- ✅ Machine Learning (regression, clustering)
- ✅ API development
- ✅ Dashboard creation

## 👤 Author

**Burak**  
Junior Database Analyst | Data Science Enthusiast  
Izmir, Turkey

## 📄 License

MIT License
