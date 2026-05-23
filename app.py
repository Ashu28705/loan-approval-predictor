import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.graph_objects as go

# ---------- Load Decision Tree files ----------
dt_model = pickle.load(open("loan_model.pkl", "rb"))
dt_scaler = pickle.load(open("loan_scaler.pkl", "rb"))
dt_label_encoders = pickle.load(open("loan_label_encoders.pkl", "rb"))
dt_target_encoder = pickle.load(open("loan_target_encoder.pkl", "rb"))
dt_features = pickle.load(open("loan_feature_names.pkl", "rb"))

# ---------- Load Random Forest files ----------
rf_model = pickle.load(open("loan_rf_model.pkl", "rb"))
rf_scaler = pickle.load(open("loan_rf_scaler.pkl", "rb"))
rf_label_encoders = pickle.load(open("loan_rf_label_encoders.pkl", "rb"))
rf_target_encoder = pickle.load(open("loan_rf_target_encoder.pkl", "rb"))
rf_features = pickle.load(open("loan_rf_feature_names.pkl", "rb"))

# ---------- Page Config ----------
st.set_page_config(page_title="LoanIQ — Smart Approval Engine", layout="wide", page_icon="🏦")

# ---------- Custom CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* === Global === */
.stApp {
    background: linear-gradient(135deg, #0a0e27 0%, #1a1f4e 40%, #0d1137 70%, #090c1f 100%);
    font-family: 'Inter', sans-serif;
}

/* Hide default header/footer */
header[data-testid="stHeader"] { background: transparent; }
footer { display: none; }
#MainMenu { display: none; }

/* === Sidebar === */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,20,60,0.95) 0%, rgba(10,14,39,0.98) 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2);
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] label {
    color: #a5b4fc !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.3px;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e0e7ff !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span {
    color: #c7d2fe !important;
}

/* Sidebar inputs */
section[data-testid="stSidebar"] .stSelectbox > div > div,
section[data-testid="stSidebar"] .stNumberInput > div > div > input {
    background: rgba(99,102,241,0.1) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 10px !important;
    color: #e0e7ff !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div:hover,
section[data-testid="stSidebar"] .stNumberInput > div > div > input:hover {
    border-color: rgba(99,102,241,0.5) !important;
}

/* === Main Content Text === */
.stApp h1, .stApp h2, .stApp h3 { color: #e0e7ff !important; }
.stApp p, .stApp span, .stApp label, .stApp li { color: #c7d2fe !important; }

/* === Glass Card === */
.glass-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 20px;
    transition: all 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(99,102,241,0.35);
    box-shadow: 0 8px 32px rgba(99,102,241,0.1);
    transform: translateY(-2px);
}

/* === Hero Section === */
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
    letter-spacing: -1px;
}
.hero-sub {
    font-size: 1.05rem;
    color: #94a3b8 !important;
    font-weight: 400;
    margin-bottom: 30px;
}

/* === Metric Card === */
.metric-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 18px;
    padding: 24px;
    text-align: center;
    transition: all 0.35s ease;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #818cf8, #a78bfa, #c084fc);
    border-radius: 18px 18px 0 0;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(99,102,241,0.15);
    border-color: rgba(99,102,241,0.4);
}
.metric-icon { font-size: 2rem; margin-bottom: 8px; }
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #e0e7ff;
    margin: 4px 0;
}
.metric-label {
    font-size: 0.8rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 600;
}

/* === Status Badge === */
.status-approved {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(52,211,153,0.08));
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 16px;
    padding: 20px 28px;
    text-align: center;
}
.status-rejected {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(248,113,113,0.08));
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 16px;
    padding: 20px 28px;
    text-align: center;
}
.status-text-approved { color: #34d399 !important; font-size: 1.5rem; font-weight: 700; }
.status-text-rejected { color: #f87171 !important; font-size: 1.5rem; font-weight: 700; }
.status-prob { color: #94a3b8 !important; font-size: 0.9rem; margin-top: 6px; }

/* === Button === */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 14px 36px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.5px;
    transition: all 0.3s ease !important;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(99,102,241,0.4) !important;
}

/* === Section Divider === */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(99,102,241,0.3), transparent);
    margin: 30px 0;
}

/* === Tabs === */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255,255,255,0.03);
    border-radius: 14px;
    padding: 6px;
    border: 1px solid rgba(99,102,241,0.12);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #94a3b8;
    font-weight: 500;
    padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.2) !important;
    color: #e0e7ff !important;
}
.stTabs [data-baseweb="tab-highlight"] { background-color: transparent !important; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Plotly chart container */
.stPlotlyChart { border-radius: 16px; overflow: hidden; }

/* Expander */
.streamlit-expanderHeader { color: #a5b4fc !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar Inputs ----------
with st.sidebar:
    st.markdown("### 🏦 LoanIQ")
    st.markdown('<p style="color:#94a3b8;font-size:0.85rem;margin-top:-10px;">Smart Approval Engine</p>', unsafe_allow_html=True)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown("#### 👤 Personal Info")
    Gender = st.selectbox("Gender", ["Male", "Female"])
    Married = st.selectbox("Married", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### 💰 Financial Info")
    ApplicantIncome = st.number_input("Applicant Income ($)", min_value=0, value=5000)
    CoapplicantIncome = st.number_input("Co-applicant Income ($)", min_value=0, value=0)
    LoanAmount = st.number_input("Loan Amount (thousands $)", min_value=1, value=100)
    Loan_Amount_Term = st.number_input("Loan Term (days)", min_value=1, value=360)
    Credit_History = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Good (1)" if x == 1.0 else "Bad (0)")
    Property_Area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])

input_dict = {
    "Gender": Gender, "Married": Married, "Dependents": Dependents,
    "Education": Education, "Self_Employed": Self_Employed,
    "ApplicantIncome": ApplicantIncome, "CoapplicantIncome": CoapplicantIncome,
    "LoanAmount": LoanAmount, "Loan_Amount_Term": Loan_Amount_Term,
    "Credit_History": Credit_History, "Property_Area": Property_Area
}

# ---------- Encoding Function ----------
def encode_input(input_data, feature_names, encoders):
    row = {}
    for col in feature_names:
        value = input_data[col]
        if col in encoders:
            row[col] = encoders[col].transform([value])[0]
        else:
            row[col] = float(value)
    return pd.DataFrame([row], columns=feature_names)

# ---------- Hero Section ----------
st.markdown('<div class="hero-title">LoanIQ Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">AI-powered loan approval predictions using Decision Tree & Random Forest models</div>', unsafe_allow_html=True)

# ---------- Quick Stats ----------
total_income = ApplicantIncome + CoapplicantIncome
emi_approx = (LoanAmount * 1000 * 0.085 / 12) / (1 - (1 + 0.085/12)**(-Loan_Amount_Term/30)) if Loan_Amount_Term > 0 else 0
dti = (emi_approx / total_income * 100) if total_income > 0 else 0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-icon">💵</div>
        <div class="metric-value">${total_income:,.0f}</div>
        <div class="metric-label">Total Income</div>
    </div>''', unsafe_allow_html=True)
with c2:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-icon">🏠</div>
        <div class="metric-value">${LoanAmount}K</div>
        <div class="metric-label">Loan Amount</div>
    </div>''', unsafe_allow_html=True)
with c3:
    st.markdown(f'''<div class="metric-card">
        <div class="metric-icon">📅</div>
        <div class="metric-value">{Loan_Amount_Term//30}mo</div>
        <div class="metric-label">Loan Term</div>
    </div>''', unsafe_allow_html=True)
with c4:
    dti_color = "#34d399" if dti < 40 else "#fbbf24" if dti < 55 else "#f87171"
    st.markdown(f'''<div class="metric-card">
        <div class="metric-icon">📊</div>
        <div class="metric-value" style="color:{dti_color}">{dti:.1f}%</div>
        <div class="metric-label">Debt-to-Income</div>
    </div>''', unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ---------- Predict Button ----------
predict = st.button("🚀  Run Prediction Engine", use_container_width=True)

if predict:
    # DT Prediction
    dt_input = encode_input(input_dict, dt_features, dt_label_encoders)
    dt_scaled = dt_scaler.transform(dt_input)
    dt_pred = dt_model.predict(dt_scaled)[0]
    dt_proba = dt_model.predict_proba(dt_scaled)[0]
    dt_label = dt_target_encoder.inverse_transform([dt_pred])[0]

    # RF Prediction
    rf_input = encode_input(input_dict, rf_features, rf_label_encoders)
    rf_scaled = rf_scaler.transform(rf_input)
    rf_pred = rf_model.predict(rf_scaled)[0]
    rf_proba = rf_model.predict_proba(rf_scaled)[0]
    rf_label = rf_target_encoder.inverse_transform([rf_pred])[0]

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ===== Results =====
    st.markdown("### 🎯 Prediction Results")
    colA, colB = st.columns(2)

    with colA:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🌳 Decision Tree")
        if dt_label == "Y":
            st.markdown(f'<div class="status-approved"><div class="status-text-approved">✅ APPROVED</div><div class="status-prob">Confidence: {max(dt_proba)*100:.1f}%</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-rejected"><div class="status-text-rejected">❌ REJECTED</div><div class="status-prob">Confidence: {max(dt_proba)*100:.1f}%</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with colB:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🌲 Random Forest")
        if rf_label == "Y":
            st.markdown(f'<div class="status-approved"><div class="status-text-approved">✅ APPROVED</div><div class="status-prob">Confidence: {max(rf_proba)*100:.1f}%</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-rejected"><div class="status-text-rejected">❌ REJECTED</div><div class="status-prob">Confidence: {max(rf_proba)*100:.1f}%</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ===== Agreement =====
    if dt_label == rf_label:
        st.success("✅ Both models agree on the prediction!")
    else:
        st.warning("⚠️ Models disagree — Random Forest is generally more reliable.")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ===== Charts in Tabs =====
    st.markdown("### 📈 Detailed Analysis")
    tab1, tab2, tab3 = st.tabs(["Probability Comparison", "Feature Importance", "Radar Analysis"])

    plot_bg = "rgba(0,0,0,0)"
    grid_color = "rgba(99,102,241,0.1)"
    text_color = "#c7d2fe"

    with tab1:
        classes = dt_target_encoder.classes_
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Decision Tree", x=[f"Class: {c}" for c in classes], y=dt_proba,
            marker=dict(color=["#818cf8","#6366f1"], cornerradius=8),
            text=[f"{p:.1%}" for p in dt_proba], textposition="outside", textfont=dict(color=text_color)
        ))
        fig.add_trace(go.Bar(
            name="Random Forest", x=[f"Class: {c}" for c in classes], y=rf_proba,
            marker=dict(color=["#a78bfa","#8b5cf6"], cornerradius=8),
            text=[f"{p:.1%}" for p in rf_proba], textposition="outside", textfont=dict(color=text_color)
        ))
        fig.update_layout(
            barmode="group", paper_bgcolor=plot_bg, plot_bgcolor=plot_bg,
            font=dict(color=text_color, family="Inter"),
            xaxis=dict(gridcolor=grid_color), yaxis=dict(gridcolor=grid_color, range=[0,1.15]),
            legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(t=30,b=30), height=380
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        dt_imp = dt_model.feature_importances_
        rf_imp = rf_model.feature_importances_
        sorted_idx = np.argsort(rf_imp)

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            y=[dt_features[i] for i in sorted_idx], x=dt_imp[sorted_idx],
            name="Decision Tree", orientation="h",
            marker=dict(color="rgba(129,140,248,0.7)", line=dict(color="#818cf8", width=1), cornerradius=6)
        ))
        fig2.add_trace(go.Bar(
            y=[dt_features[i] for i in sorted_idx], x=rf_imp[sorted_idx],
            name="Random Forest", orientation="h",
            marker=dict(color="rgba(167,139,250,0.7)", line=dict(color="#a78bfa", width=1), cornerradius=6)
        ))
        fig2.update_layout(
            barmode="group", paper_bgcolor=plot_bg, plot_bgcolor=plot_bg,
            font=dict(color=text_color, family="Inter"),
            xaxis=dict(gridcolor=grid_color, title="Importance"),
            yaxis=dict(gridcolor=grid_color),
            legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=10,t=30,b=30),
            height=420
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        top_n = min(8, len(dt_features))
        top_idx = np.argsort(rf_imp)[-top_n:]
        cats = [dt_features[i] for i in top_idx]

        fig3 = go.Figure()
        fig3.add_trace(go.Scatterpolar(
            r=[dt_imp[i] for i in top_idx] + [dt_imp[top_idx[0]]],
            theta=cats + [cats[0]],
            name="Decision Tree", fill="toself",
            fillcolor="rgba(129,140,248,0.15)", line=dict(color="#818cf8", width=2),
            marker=dict(size=6)
        ))
        fig3.add_trace(go.Scatterpolar(
            r=[rf_imp[i] for i in top_idx] + [rf_imp[top_idx[0]]],
            theta=cats + [cats[0]],
            name="Random Forest", fill="toself",
            fillcolor="rgba(167,139,250,0.15)", line=dict(color="#a78bfa", width=2),
            marker=dict(size=6)
        ))
        fig3.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(gridcolor=grid_color, color=text_color, showticklabels=False),
                angularaxis=dict(gridcolor=grid_color, color=text_color)
            ),
            paper_bgcolor=plot_bg, font=dict(color=text_color, family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(t=40,b=40), height=440
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ===== Applicant Summary =====
    with st.expander("📋 Applicant Summary"):
        sum_c1, sum_c2 = st.columns(2)
        with sum_c1:
            for k in ["Gender","Married","Dependents","Education","Self_Employed"]:
                st.markdown(f"**{k.replace('_',' ')}:** {input_dict[k]}")
        with sum_c2:
            for k in ["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term","Credit_History","Property_Area"]:
                label = k.replace("_"," ")
                val = input_dict[k]
                if isinstance(val, (int, float)) and k != "Credit_History":
                    val = f"${val:,.0f}" if "Income" in k else val
                st.markdown(f"**{label}:** {val}")
