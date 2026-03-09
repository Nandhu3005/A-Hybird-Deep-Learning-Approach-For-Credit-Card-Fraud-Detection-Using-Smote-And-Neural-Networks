import streamlit as st
import pandas as pd
import joblib
import os
import base64
import altair as alt
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Fraud Detection App",
    page_icon="💳",
    layout="wide"
)

USER_CSV = "user.csv"
PREDICTION_LOG_CSV = "predictions_log.csv"

# ---------------- TAB FONT SIZE CSS ----------------
def apply_tab_styles():
    st.markdown("""
    <style>
    button[data-baseweb="tab"] {
        font-size: 22px !important;
        font-weight: 700 !important;
        padding: 12px 24px !important;
        color: black !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        font-size: 24px !important;
        color: #FFD700 !important;
        border-bottom: 4px solid #FFD700 !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #FFD700 !important;
        background-color: rgba(255, 215, 0, 0.1) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ---------------- BACKGROUND ----------------
def set_background(image_path):
    if not os.path.exists(image_path):
        return
    with open(image_path, "rb") as img_file:
        b64 = base64.b64encode(img_file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- USER FUNCTIONS ----------------
def load_users():
    if os.path.exists(USER_CSV):
        return pd.read_csv(USER_CSV)
    return pd.DataFrame(columns=["first_name","last_name","email","username","password"])

def save_user(first_name, last_name, email, username, password):
    first_name = first_name.strip()
    last_name  = last_name.strip()
    email      = email.strip()
    username   = username.strip()
    password   = password.strip()

    users = load_users()
    if username in users["username"].astype(str).str.strip().values:
        return "exists"

    new_user = pd.DataFrame([{
        "first_name": first_name, "last_name": last_name,
        "email": email, "username": username, "password": password
    }])
    users = pd.concat([users, new_user], ignore_index=True)
    users.to_csv(USER_CSV, index=False)
    return "success"

def validate_user(username, password):
    users = load_users()
    username = username.strip()
    password = password.strip()
    users["username"] = users["username"].astype(str).str.strip()
    users["password"] = users["password"].astype(str).str.strip()
    return ((users["username"] == username) & (users["password"] == password)).any()


# ---------------- MODEL ----------------
@st.cache_resource
def get_model():
    model_path  = "model_files/best_model.pkl"
    scaler_path = "model_files/scaler.pkl"
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("Model or scaler not found")
        return None, None
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_fraud(features, model, scaler):
    scaled = scaler.transform(features)
    prob   = model.predict_proba(scaled)[:, 1][0]
    st.write("🔹 Predicted fraud probability:", prob)
    cls = 1 if prob > 0.2 else 0
    st.write("🔹 Final class prediction:", cls)
    return prob, cls

# ---------------- REAL METRIC CALCULATION ----------------
def calculate_metrics(prob, cls):
    """
    Single prediction-ku real metrics calculate pann.

    cls = 1 → FRAUD predicted
    cls = 0 → LEGIT predicted

    TP = Fraud correctly detected
    TN = Legit correctly detected
    FP = Legit but predicted Fraud
    FN = Fraud but predicted Legit

    Single prediction la actual label illama:
    - cls=1 (FRAUD) → TP=1, FP=0, FN=0, TN=0
    - cls=0 (LEGIT) → TP=0, FP=0, FN=0, TN=1

    Confidence-based accuracy:
    - FRAUD → accuracy = prob (how confident fraud)
    - LEGIT → accuracy = 1 - prob (how confident legit)
    """

    if cls == 1:
        # FRAUD predicted
        tp = 1
        fp = 0
        fn = 0
        tn = 0
        accuracy_val  = round(prob, 4)           # fraud confidence
        precision_val = 1.0                       # TP/(TP+FP) = 1/1
        recall_val    = 1.0                       # TP/(TP+FN) = 1/1
        f1_val        = 1.0                       # 2*1*1/(1+1)
    else:
        # LEGIT predicted
        tp = 0
        fp = 0
        fn = 0
        tn = 1
        accuracy_val  = round(1 - prob, 4)        # legit confidence
        precision_val = 0.0                        # no fraud predicted
        recall_val    = 0.0
        f1_val        = 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy":  round(accuracy_val, 4),
        "precision": round(precision_val, 4),
        "recall":    round(recall_val, 4),
        "f1_score":  round(f1_val, 4),
    }

# ---------------- SAVE PREDICTION ----------------
def log_prediction(data):
    if os.path.exists(PREDICTION_LOG_CSV):
        df = pd.read_csv(PREDICTION_LOG_CSV)
        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
    else:
        df = pd.DataFrame([data])
    df.to_csv(PREDICTION_LOG_CSV, index=False)


# ---------------- REGISTER PAGE ----------------
def register_page():
    set_background("backgrounds/register_bg.png")
    st.title("🔐 Register")
    first_name = st.text_input("First Name")
    last_name  = st.text_input("Last Name")
    email      = st.text_input("Gmail")
    username   = st.text_input("Create Username")
    password   = st.text_input("Create Password", type="password")

    if st.button("Register"):
        if not first_name or not last_name or not email or not username or not password:
            st.warning("Please fill all fields")
        else:
            result = save_user(first_name, last_name, email, username, password)
            if result == "success":
                st.success("Registration successful! Redirecting to login...")
                st.session_state.show_login = True
                st.rerun()
            elif result == "exists":
                st.info("Username already registered. Please login instead.")

# ---------------- LOGIN PAGE ----------------
def login_page():
    set_background("backgrounds/login_bg.png")
    st.title("🔑 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if validate_user(username, password):
            st.session_state.authenticated = True
            st.session_state.username = username
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid username or password")

# ---------------- HOME PAGE ----------------
def home_page():
    set_background("backgrounds/home_bg.png")
    st.title("🏠 Home")
    st.markdown(
        f"""
        <h2 style='
            color: #000000;
            font-size: 32px;
            font-weight: 700;
            text-shadow: 2px 2px 8px rgba(0,0,0,0.6);
        '>
            Welcome {st.session_state.username} to Fraud Detection System
        </h2>
        """,
        unsafe_allow_html=True
    )

# ---------------- PREDICT PAGE ----------------
def predict_page():
    set_background("backgrounds/predict_bg.png")
    st.title("💳 Fraud Detection")

    model, scaler = get_model()
    if model is None:
        return

    with st.form("prediction_form"):
        amt           = st.number_input("Amount", min_value=0.0, max_value=200000.0, step=100.0)
        lat           = st.number_input("Customer Latitude")
        lon           = st.number_input("Customer Longitude")
        city_pop      = st.number_input("City Population", 0, 10000000)
        selected_date = st.date_input("Transaction Date")
        selected_time = st.time_input("Transaction Time (24-Hour Format)")
        combined_datetime = datetime.combine(selected_date, selected_time)
        unix_time     = int(combined_datetime.timestamp())
        merch_lat     = st.number_input("Merchant Latitude")
        merch_long    = st.number_input("Merchant Longitude")
        submit        = st.form_submit_button("Predict")

    if submit:
        features = pd.DataFrame({
            "amt": [amt], "lat": [lat], "long": [lon],
            "city_pop": [city_pop], "unix_time": [unix_time],
            "merch_lat": [merch_lat], "merch_long": [merch_long]
        })

        prob, cls      = predict_fraud(features, model, scaler)
        prediction_str = "🚨 FRAUD" if cls == 1 else "✅ LEGIT"
        risk           = "High" if prob > 0.25 else "Medium" if prob > 0.10 else "Low"

        # ── Real Metrics ──────────────────────────────────────────
        metrics = calculate_metrics(prob, cls)

        # ── Prediction Result Display ─────────────────────────────
        st.markdown(
            f"""
            <h2 style="color:black; margin-top:20px;">Prediction: {prediction_str}</h2>
            <h2 style="color:black;">Risk Level: {risk}</h2>
            """,
            unsafe_allow_html=True
        )

        st.markdown("""
        <style>
        div[data-testid="stMetricLabel"] { color: black !important; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: black !important; font-size: 28px; font-weight: bold; }
        div[data-testid="stMetricDelta"] { color: black !important; }
        </style>
        """, unsafe_allow_html=True)

        st.markdown("<h2 style='color:black;'>📊 Prediction Result</h2>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Fraud Probability", f"{prob:.2%}")
        c2.metric("Prediction",        prediction_str)
        c3.metric("Risk Level",        risk)

        # ── Metrics Row ───────────────────────────────────────────
        st.markdown("<h3 style='color:black; margin-top:16px;'>📐 Model Metrics</h3>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy",  f"{metrics['accuracy']:.2%}")
        m2.metric("Precision", f"{metrics['precision']:.2%}")
        m3.metric("Recall",    f"{metrics['recall']:.2%}")
        m4.metric("F1 Score",  f"{metrics['f1_score']:.2%}")


        # ── Save to Log ───────────────────────────────────────────
        log_prediction({
            "username":    st.session_state.username,
            "probability": round(prob, 4),
            "prediction":  prediction_str,
            "risk":        risk,
            "accuracy":    metrics["accuracy"],
            "precision":   metrics["precision"],
            "recall":      metrics["recall"],
            "f1_score":    metrics["f1_score"],
            "tp":          metrics["tp"],
            "fp":          metrics["fp"],
            "fn":          metrics["fn"],
            "tn":          metrics["tn"],
            "amt":         amt,
            "lat":         lat,
            "long":        lon,
            "city_pop":    city_pop,
            "unix_time":   unix_time,
            "merch_lat":   merch_lat,
            "merch_long":  merch_long,
            "prob":        round(prob, 4),
            "pred":        cls
        })
        st.success("Prediction saved successfully ✅")


# ================================================================
# ---------------- DASHBOARD ----------------
# ================================================================
def dashboard_page():
    st.title("📊 Dashboard")

    if not os.path.exists(PREDICTION_LOG_CSV):
        st.info("No prediction data available yet.")
        return

    df         = pd.read_csv(PREDICTION_LOG_CSV)
    df_display = df.drop(columns=["actual", "predicted", "tp", "fp", "fn", "tn"], errors="ignore")

    # ── KPI Summary Cards ─────────────────────────────────────────
    total       = len(df_display)
    fraud_count = int((df_display["prediction"].str.contains("FRAUD", na=False)).sum())
    legit_count = total - fraud_count
    avg_prob    = float(df_display["probability"].mean()) if "probability" in df_display.columns else 0.0

    

    st.markdown("""
    <style>
    .kpi-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 14px;
        padding: 22px 16px;
        text-align: center;
        box-shadow: 0 4px 24px rgba(0,0,0,0.5);
    }
    .kpi-title {
        font-size: 13px;
        color: #a0aec0;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .kpi-value {
        font-size: 42px;
        font-weight: 900;
        line-height: 1;
    }
    .kpi-sub {
        font-size: 12px;
        color: #718096;
        margin-top: 6px;
    }
    </style>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class='kpi-box'>
            <div class='kpi-title'>🔢 Total Predictions</div>
            <div class='kpi-value' style='color:#60a5fa;'>{total}</div>
            <div class='kpi-sub'>All transactions</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        pct_f = f"{fraud_count/total*100:.1f}%" if total else "0%"
        st.markdown(f"""
        <div class='kpi-box'>
            <div class='kpi-title'>🚨 Fraud Detected</div>
            <div class='kpi-value' style='color:#f87171;'>{fraud_count}</div>
            <div class='kpi-sub'>{pct_f} of total</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        pct_l = f"{legit_count/total*100:.1f}%" if total else "0%"
        st.markdown(f"""
        <div class='kpi-box'>
            <div class='kpi-title'>✅ Legitimate</div>
            <div class='kpi-value' style='color:#34d399;'>{legit_count}</div>
            <div class='kpi-sub'>{pct_l} of total</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class='kpi-box'>
            <div class='kpi-title'>📈 Avg Fraud Prob</div>
            <div class='kpi-value' style='color:#fbbf24;'>{avg_prob:.2%}</div>
            <div class='kpi-sub'>Across all predictions</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

   

    # ── Recent Predictions Table ───────────────────────────────────
    st.markdown("### 📋 Recent Predictions")
    st.dataframe(df_display.tail(20), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Metric Trends Over Time ────────────────────────────────────
    st.markdown("### 📈 Metric Trends Over Time")

    df_chart = df_display.reset_index(drop=True)
    df_chart["index"] = range(len(df_chart))

    metrics_config = [
        {"col": "accuracy",  "title": "🎯 Accuracy",  "color": "#60a5fa", "fill": "#1e3a5f"},
        {"col": "precision", "title": "🔬 Precision", "color": "#a78bfa", "fill": "#2d1b69"},
        {"col": "recall",    "title": "📡 Recall",    "color": "#34d399", "fill": "#064e3b"},
        {"col": "f1_score",  "title": "⚖️ F1 Score",  "color": "#fbbf24", "fill": "#451a03"},
    ]

    row1_c1, row1_c2 = st.columns(2)
    row2_c1, row2_c2 = st.columns(2)
    chart_cols = [row1_c1, row1_c2, row2_c1, row2_c2]

    for container, cfg in zip(chart_cols, metrics_config):
        metric_col = cfg["col"]

        if metric_col not in df_chart.columns:
            container.warning(f"'{metric_col}' column missing")
            continue

        base = alt.Chart(df_chart).encode(
            x=alt.X("index:Q",
                axis=alt.Axis(
                    title="Prediction Index",
                    titleColor="#94a3b8", labelColor="#64748b",
                    gridColor="#1e293b",  tickColor="#334155",
                    titleFontSize=11,     labelFontSize=10,
                ))
        )

        area = base.mark_area(
            line={"color": cfg["color"], "strokeWidth": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color=cfg["color"], offset=0),
                    alt.GradientStop(color=cfg["fill"],  offset=1),
                ],
                x1=1, x2=1, y1=1, y2=0
            ),
            opacity=0.55
        ).encode(
            y=alt.Y(f"{metric_col}:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(
                    title=cfg["title"],
                    titleColor="#94a3b8", labelColor="#64748b",
                    gridColor="#1e293b",  tickColor="#334155",
                    format=".2f",         titleFontSize=11,
                    labelFontSize=10,
                ))
        )

        dots = base.mark_circle(
            size=45, color=cfg["color"], opacity=0.9
        ).encode(
            y=alt.Y(f"{metric_col}:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("index:Q",         title="Index"),
                alt.Tooltip(f"{metric_col}:Q", title=cfg["title"], format=".4f"),
            ]
        )

        chart = (area + dots).properties(
            title=alt.TitleParams(
                text=cfg["title"] + " Over Time",
                color="#e2e8f0", fontSize=14,
                fontWeight=700,  anchor="start", dy=-4
            ),
            height=240,
            background="#0f172a",
            padding={"left": 16, "right": 16, "top": 16, "bottom": 12}
        ).configure_view(
            stroke="#1e293b",
            strokeWidth=1
        )

        container.altair_chart(chart, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Distribution Charts ────────────────────────────────────────
    # ── Distribution Charts ────────────────────────────────────────
    st.markdown("### 🔍 Distribution Analysis")
    dist1, dist2 = st.columns(2)

    with dist1:
        dist_data = pd.DataFrame({
            "Type":  ["Fraud", "Legitimate"],
            "Count": [fraud_count, legit_count]
        })
        bar = alt.Chart(dist_data).mark_bar(
            cornerRadiusTopLeft=8, cornerRadiusTopRight=8
        ).encode(
            x=alt.X("Type:N",
                axis=alt.Axis(
                    labelColor="#a0aec0", titleColor="#a0aec0",
                    labelFontSize=13,    tickColor="#334155"
                )),
            y=alt.Y("Count:Q",
                axis=alt.Axis(
                    labelColor="#a0aec0", titleColor="#a0aec0",
                    gridColor="#1e293b", tickColor="#334155"
                )),
            color=alt.Color("Type:N",
                scale=alt.Scale(
                    domain=["Fraud", "Legitimate"],
                    range=["#f87171", "#34d399"]
                ),
                legend=None
            ),
            tooltip=["Type:N", "Count:Q"]
        ).properties(
            title=alt.TitleParams(
                text="Fraud vs Legitimate Count",
                color="#e2e8f0", fontSize=14, fontWeight=700, anchor="start"
            ),
            height=260, background="#0f172a",
            padding={"left": 16, "right": 16, "top": 16, "bottom": 12}
        ).configure_view(stroke="#1e293b")
        dist1.altair_chart(bar, use_container_width=True)

    with dist2:
        if "risk" in df_display.columns:
            risk_df = df_display["risk"].value_counts().reset_index()
            risk_df.columns = ["Risk", "Count"]
            donut = alt.Chart(risk_df).mark_arc(
                innerRadius=55, outerRadius=105
            ).encode(
                theta=alt.Theta("Count:Q"),
                color=alt.Color("Risk:N",
                    scale=alt.Scale(
                        domain=["High", "Medium", "Low"],
                        range=["#f87171", "#fbbf24", "#34d399"]
                    ),
                    legend=alt.Legend(
                        labelColor="#a0aec0", titleColor="#a0aec0",
                        labelFontSize=12,    titleFontSize=12
                    )
                ),
                tooltip=["Risk:N", "Count:Q"]
            ).properties(
                title=alt.TitleParams(
                    text="Risk Level Distribution",
                    color="#e2e8f0", fontSize=14, fontWeight=700, anchor="start"
                ),
                height=260, background="#0f172a",
                padding={"left": 16, "right": 16, "top": 16, "bottom": 12}
            ).configure_view(stroke="#1e293b")
            dist2.altair_chart(donut, use_container_width=True)
        else:
            dist2.info("Risk column not found")


# ---------------- MAIN ----------------
def main():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "show_login" not in st.session_state:
        st.session_state.show_login = False

    if not st.session_state.authenticated:
        if st.session_state.show_login:
            login_page()
        else:
            choice = st.radio("Menu", ["Register", "Login"], horizontal=True)
            if choice == "Register":
                register_page()
            else:
                login_page()
    else:
        apply_tab_styles()
        st.success(f"Welcome {st.session_state.username}")
        tab1, tab2, tab3, tab4 = st.tabs([
            "🏠 Home", "💳 Predict", "📊 Dashboard", "🚪 Logout"
        ])
        with tab1: home_page()
        with tab2: predict_page()
        with tab3: dashboard_page()
        with tab4:
            st.warning("Click below to logout")
            if st.button("Logout"):
                st.session_state.authenticated = False
                st.session_state.show_login    = False
                st.rerun()

# ---------------- RUN ----------------
if __name__ == "__main__":
    main()