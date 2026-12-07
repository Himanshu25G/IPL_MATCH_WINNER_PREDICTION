# 🏏 IPL Match Winner Prediction

A machine learning project that predicts the **live win probability** of an IPL team during the second innings of a match, based on the current match situation — target, score, overs, and wickets. Trained on real historical IPL data (`matches.csv` + `deliveries.csv`) and deployed as an interactive **Streamlit** app.

live link= https://ipl-match-winner-prediction.streamlit.app/


---

## 🚀 Overview

Given the current state of a chase — target score, runs scored so far, overs completed, and wickets fallen — this project calculates the real-time win probability for both the batting and bowling teams. It covers the full pipeline:

- Cleaning and merging ball-by-ball delivery data with match-level data
- Engineering key cricket features (runs left, balls left, current/required run rate)
- Training and comparing Logistic Regression and Random Forest classifiers
- Deploying the best model in a simple, interactive web app

---

## 🧠 How It Works

1. **Data Loading** – Loads `matches.csv` (match-level info) and `deliveries.csv` (ball-by-ball data)
2. **Data Cleaning** – Standardizes renamed/relocated franchises (e.g. Delhi Daredevils → Delhi Capitals), drops D/L-affected matches
3. **Feature Engineering** – For every ball of the second innings, computes:
   - `runs_left` – runs still needed
   - `balls_left` – balls remaining in the innings
   - `wickets` – wickets in hand
   - `current_run_rate` – run rate so far
   - `Req_run_rate` – run rate required to win
   - `result` – 1 if batting team won, 0 otherwise (the prediction target)
4. **Preprocessing** – One-hot encodes categorical columns (`batting_team`, `bowling_team`, `city`) via `ColumnTransformer`
5. **Model Training** – Trains and compares Logistic Regression vs. Random Forest inside a Scikit-learn `Pipeline`
6. **Deployment** – Best pipeline saved with `pickle` and served through a Streamlit app

---

## 📊 Model Performance

| Model | Accuracy |
|---|---|
| Logistic Regression | 84.9% |
| **Random Forest** | **99.9%** |

Both trained pipelines are saved (`lgPipeline.pkl`, `RFPileline.pkl`); the Streamlit app currently uses the Logistic Regression pipeline for probability estimates.

---

## 🗂️ Project Structure

```
IPL_MATCH_WINNER_PREDICTION/
├── notebooks/
│   └── notebook.ipynb        # EDA, feature engineering, model training & evaluation
├── frontend/
│   └── app.py                  # Streamlit app for live win prediction
├── models/
│   ├── lgPipeline.pkl            # Trained Logistic Regression pipeline
│   └── RFPileline.pkl             # Trained Random Forest pipeline
├── data/
│   ├── matches.csv                 # Match-level IPL data
│   └── deliveries.csv               # Ball-by-ball IPL data
├── requirements.txt                   # Project dependencies
└── LICENSE                              # MIT License
```

---

## ⚙️ Tech Stack

- **Python**
- **pandas**, **numpy** – data handling
- **matplotlib**, **seaborn** – EDA and visualization
- **scikit-learn** – `ColumnTransformer`, `Pipeline`, Logistic Regression, Random Forest
- **xgboost** – included for further model experimentation
- **Streamlit** – interactive web app
- **FastAPI** + **uvicorn** – included for API-based deployment
- **joblib / pickle** – model persistence

---

## 🛠️ Installation & Usage

**1. Clone the repository**
```bash
git clone https://github.com/Himanshu25G/IPL_MATCH_WINNER_PREDICTION.git
cd IPL_MATCH_WINNER_PREDICTION
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the notebook**

Open `notebooks/notebook.ipynb` to walk through EDA, feature engineering, model training, and evaluation.

**4. Run the Streamlit app**
```bash
cd frontend
streamlit run app.py
```

Select the batting team, bowling team, city, target score, current score, overs completed, and wickets fallen — click **Predict Probability** to see the live win probability for both teams.

---

## 📌 Dataset

- **Source:** Historical IPL match data (`matches.csv`) and ball-by-ball delivery data (`deliveries.csv`), covering matches from 2008 onward
- Franchise name changes (e.g. Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings) are standardized before training
- Only the 10 most frequent/current IPL teams are retained for prediction

---

## 🔮 Future Improvements

- Switch the Streamlit app to use the higher-accuracy Random Forest pipeline
- Add XGBoost as a third model for comparison (already listed in dependencies)
- Deploy the FastAPI backend alongside the Streamlit frontend for API access
- Add a live win-probability graph that updates ball-by-ball across an innings

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Himanshu Ranjan**
[GitHub](https://github.com/Himanshu25G) · [LinkedIn](https://linkedin.com/in/himanshu-ranjan-25g/)
