<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Plotly-6.x-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

# 🏦 LoanIQ — Smart Loan Approval Prediction Dashboard

> An AI-powered, visually stunning loan approval prediction system that leverages **Decision Tree** and **Random Forest** classifiers to predict whether a loan application will be approved or rejected — with real-time comparative analysis.

---

## 📸 Screenshots

### Dashboard Overview
![Dashboard](screenshots/dashboard.png)

### Prediction Results
![Predictions](screenshots/predictions.png)

### Interactive Charts & Analysis
![Charts](screenshots/charts.png)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🌳 **Dual Model Prediction** | Simultaneously predicts using Decision Tree & Random Forest classifiers |
| 📊 **Real-time Metrics** | Dynamic metric cards showing Total Income, Loan Amount, Loan Term & Debt-to-Income ratio |
| 📈 **Interactive Plotly Charts** | Probability comparison, horizontal feature importance, and radar analysis — all interactive |
| 🎯 **Model Agreement Check** | Instantly see if both models agree on the prediction |
| 🌙 **Dark Glassmorphism UI** | Premium dark theme with gradient accents, glass cards, and smooth hover animations |
| 📋 **Applicant Summary** | Expandable section to review all input parameters at a glance |
| 📱 **Responsive Layout** | Sidebar-based input form with a clean, wide main content area |

---

## 🧠 Models Used

### 1. Decision Tree Classifier
- A single tree-based model that makes predictions by learning simple decision rules from the training features.
- Fast inference, highly interpretable.

### 2. Random Forest Classifier
- An ensemble of multiple decision trees that aggregates predictions via majority voting.
- More robust and generally more accurate than a single decision tree.

Both models were trained on the same preprocessed dataset and are compared side-by-side in the dashboard.

---

## 📁 Project Structure

```
dmbi/
├── app.py                       # Streamlit dashboard application
├── train.csv                    # Training dataset (614 records, 13 columns)
├── model_rf.ipynb               # Jupyter notebook for Random Forest training
│
├── loan_model.pkl               # Trained Decision Tree model
├── loan_scaler.pkl              # StandardScaler for Decision Tree
├── loan_label_encoders.pkl      # Label encoders for categorical features (DT)
├── loan_target_encoder.pkl      # Target label encoder (DT)
├── loan_feature_names.pkl       # Feature names list (DT)
│
├── loan_rf_model.pkl            # Trained Random Forest model
├── loan_rf_scaler.pkl           # StandardScaler for Random Forest
├── loan_rf_label_encoders.pkl   # Label encoders for categorical features (RF)
├── loan_rf_target_encoder.pkl   # Target label encoder (RF)
├── loan_rf_feature_names.pkl    # Feature names list (RF)
│
├── screenshots/                 # UI screenshots for documentation
│   ├── dashboard.png
│   ├── predictions.png
│   └── charts.png
│
└── README.md                    # This file
```

---

## 📊 Dataset

The project uses the **Loan Prediction** dataset with **614 records** and **13 features**.

| Feature | Type | Description |
|---------|------|-------------|
| `Loan_ID` | String | Unique loan identifier |
| `Gender` | Categorical | Male / Female |
| `Married` | Categorical | Yes / No |
| `Dependents` | Categorical | 0, 1, 2, 3+ |
| `Education` | Categorical | Graduate / Not Graduate |
| `Self_Employed` | Categorical | Yes / No |
| `ApplicantIncome` | Numeric | Applicant's monthly income |
| `CoapplicantIncome` | Numeric | Co-applicant's monthly income |
| `LoanAmount` | Numeric | Loan amount (in thousands) |
| `Loan_Amount_Term` | Numeric | Term of loan (in days) |
| `Credit_History` | Binary | 1.0 (Good) / 0.0 (Bad) |
| `Property_Area` | Categorical | Rural / Semiurban / Urban |
| `Loan_Status` | Target | Y (Approved) / N (Rejected) |

**Target Distribution:** 422 Approved (68.7%) · 192 Rejected (31.3%)

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/LoanIQ-Dashboard.git
   cd LoanIQ-Dashboard
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit pandas numpy scikit-learn plotly
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**
   ```
   Local URL:   http://localhost:8501
   Network URL: http://<your-ip>:8501
   ```

---

## 🔧 How It Works

```
┌──────────────┐     ┌────────────────┐     ┌─────────────────┐
│  User Input  │────▶│  Encode &      │────▶│  Predict with   │
│  (Sidebar)   │     │  Scale Data    │     │  DT & RF Models │
└──────────────┘     └────────────────┘     └────────┬────────┘
                                                     │
                     ┌────────────────┐     ┌────────▼────────┐
                     │  Interactive   │◀────│  Compare Results│
                     │  Visualizations│     │  & Probabilities│
                     └────────────────┘     └─────────────────┘
```

1. **Input** — Applicant details are entered via the sidebar form (personal + financial info).
2. **Encoding** — Categorical features are label-encoded; numerical features are standardized.
3. **Prediction** — Both models independently predict the loan status with probability scores.
4. **Comparison** — Results are compared side-by-side with agreement/disagreement analysis.
5. **Visualization** — Interactive Plotly charts display probabilities, feature importance, and radar analysis.

---

## 📈 Analysis Tabs

| Tab | Description |
|-----|-------------|
| **Probability Comparison** | Grouped bar chart comparing approval/rejection probabilities across both models |
| **Feature Importance** | Horizontal bar chart showing which features matter most to each model |
| **Radar Analysis** | Polar/spider chart overlaying feature importance patterns for visual comparison |

---

## 🎨 UI Design

The dashboard features a **premium dark glassmorphism** design language:

- 🌌 **Deep indigo-to-navy gradient** background
- 💎 **Frosted glass cards** with `backdrop-filter: blur()`
- ✨ **Gradient accent colors** (indigo → violet → purple)
- 🖋️ **Inter font family** from Google Fonts
- 🪄 **Hover micro-animations** on cards and buttons
- 📐 **Sidebar layout** separating inputs from results

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| **Streamlit** | Web framework & UI components |
| **Scikit-learn** | Machine learning models & preprocessing |
| **Plotly** | Interactive data visualizations |
| **Pandas** | Data manipulation & encoding |
| **NumPy** | Numerical computations |
| **Pickle** | Model serialization & loading |

---

## 📝 Future Enhancements

- [ ] Add XGBoost / LightGBM models for broader comparison
- [ ] Implement SHAP explanations for individual predictions
- [ ] Add batch prediction via CSV upload
- [ ] Deploy to Streamlit Cloud for public access
- [ ] Add historical prediction logging & analytics

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

<p align="center">
  Built with ❤️ using Streamlit & Scikit-Learn
</p>
