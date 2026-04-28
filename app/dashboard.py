import os, sys, json
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "src"))
from preprocess import clean_text

MODEL_PATH  = os.path.join(ROOT, "models", "sentiment_model.pkl")
VEC_PATH    = os.path.join(ROOT, "models", "vectorizer.pkl")
REPORT_PATH = os.path.join(ROOT, "outputs", "training_report.json")

st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ── Theme toggle ──────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# ── Theme colors ──────────────────────────────────────────────────────────────
if st.session_state.dark_mode:
    BG        = "#0f1117"
    CARD_BG   = "#1e2130"
    CARD_BG2  = "#2a2d3e"
    BORDER    = "#2e3250"
    TEXT      = "#ffffff"
    SUBTEXT   = "#8892b0"
    ACCENT    = "#00d4ff"
    PLOT_BG   = "#0f1117"
    PAPER_BG  = "#0f1117"
    BTN_GRAD  = "linear-gradient(135deg, #00d4ff, #0099cc)"
    TOGGLE_LABEL = "☀️ Light Mode"
else:
    BG        = "#f4f6fb"
    CARD_BG   = "#ffffff"
    CARD_BG2  = "#eef1f8"
    BORDER    = "#d0d7e8"
    TEXT      = "#1a1a2e"
    SUBTEXT   = "#555e7a"
    ACCENT    = "#0066cc"
    PLOT_BG   = "#f4f6fb"
    PAPER_BG  = "#f4f6fb"
    BTN_GRAD  = "linear-gradient(135deg, #0066cc, #004499)"
    TOGGLE_LABEL = "🌙 Dark Mode"

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    background-color: {BG} !important;
    color: {TEXT} !important;
}}
.main {{ background-color: {BG} !important; }}
.block-container {{ padding: 2rem 3rem; }}

h1 {{ color: {ACCENT}; font-size: 2.4rem; font-weight: 800; }}
h2, h3 {{ color: {TEXT}; }}

.metric-card {{
    background: linear-gradient(135deg, {CARD_BG}, {CARD_BG2});
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid {BORDER};
    margin-bottom: 1rem;
    transition: transform 0.2s;
}}
.metric-card:hover {{ transform: translateY(-4px); }}
.metric-value {{ font-size: 2.2rem; font-weight: 800; color: {ACCENT}; }}
.metric-label {{ font-size: 0.85rem; color: {SUBTEXT}; margin-top: 0.3rem; }}

.result-box {{
    background: {CARD_BG};
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    border-left: 5px solid {ACCENT};
    font-size: 1.3rem;
    font-weight: 700;
    color: {TEXT};
}}

section[data-testid="stSidebar"] {{
    background-color: {CARD_BG} !important;
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{
    color: {TEXT} !important;
}}

.stTextArea textarea {{
    background-color: {CARD_BG} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
}}

.stButton > button {{
    background: {BTN_GRAD};
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-size: 1rem;
    transition: all 0.2s;
}}
.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,150,255,0.3);
}}

.stDataFrame {{ background-color: {CARD_BG} !important; }}
.stRadio > label {{ color: {TEXT} !important; }}
div[data-testid="stMetricValue"] {{ color: {ACCENT} !important; }}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    return model, vectorizer

@st.cache_data
def load_report():
    with open(REPORT_PATH) as f:
        return json.load(f)

def predict(text, model, vectorizer):
    cleaned = clean_text(text)
    vec     = vectorizer.transform([cleaned])
    pred    = model.predict(vec)[0]
    proba   = model.predict_proba(vec)[0]
    return pred, dict(zip(model.classes_, proba))

EMOJI = {"positive": "😊", "negative": "😡", "neutral": "😐"}
COLOR = {"positive": "#00cc66", "negative": "#ff4b6e", "neutral": "#f0a500"}

# ── Header row ────────────────────────────────────────────────────────────────
col_title, col_toggle = st.columns([6, 1])
with col_title:
    st.markdown("# 🧠 Social Media Sentiment Dashboard")
    st.markdown(f"<span style='color:{SUBTEXT}'>Analyze emotions from posts using Machine Learning</span>",
                unsafe_allow_html=True)
with col_toggle:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(TOGGLE_LABEL):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown("---")

# ── Load assets ───────────────────────────────────────────────────────────────
try:
    model, vectorizer = load_model()
    report            = load_report()
    model_loaded      = True
except:
    model_loaded = False
    st.error("❌ Model not found! Run: python src/train_model.py")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Navigation")
    page = st.radio("Go to", ["🔍 Analyze Text", "📂 Bulk CSV Analysis", "📊 Model Performance"])
    st.markdown("---")
    st.markdown("## ℹ️ About")
    st.markdown(f"""
    <span style='color:{SUBTEXT}'>
    Built with:<br>
    🔹 TF-IDF Vectorization<br>
    🔹 Logistic Regression<br>
    🔹 Streamlit + Plotly
    </span>
    """, unsafe_allow_html=True)
    if model_loaded:
        st.success(f"✅ Model Accuracy: **{report['accuracy']}%**")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Analyze Text
# ══════════════════════════════════════════════════════════════════════════════
if page == "🔍 Analyze Text" and model_loaded:
    st.markdown("## 🔍 Analyze a Single Post")
    col1, col2 = st.columns([2, 1])

    with col1:
        text_input = st.text_area(
            "Enter a tweet, comment or review:",
            placeholder="e.g. This product is absolutely amazing!",
            height=150
        )
        if st.button("🚀 Analyze Sentiment"):
            if text_input.strip():
                pred, proba = predict(text_input, model, vectorizer)
                color = COLOR[pred]
                st.markdown(f"""
                <div class="result-box">
                    Predicted Sentiment:
                    <span style="color:{color}"> {EMOJI[pred]} {pred.upper()}</span>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### Confidence Scores")
                fig = go.Figure(go.Bar(
                    x=list(proba.keys()),
                    y=[round(v * 100, 2) for v in proba.values()],
                    marker_color=["#00cc66", "#ff4b6e", "#f0a500"],
                    text=[f"{v*100:.1f}%" for v in proba.values()],
                    textposition="outside"
                ))
                fig.update_layout(
                    paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                    font_color=TEXT,
                    yaxis_title="Confidence (%)",
                    yaxis=dict(range=[0, 110]),
                    height=350
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("⚠️ Please enter some text.")

    with col2:
        st.markdown("#### 💡 Try These Examples")
        examples = [
            "This product is absolutely amazing!",
            "Worst experience ever. Total scam!",
            "Delivery was on time. Nothing special.",
            "Incredible service, exceeded all expectations!",
            "The app keeps crashing. Very frustrating.",
        ]
        for ex in examples:
            if st.button(ex[:38] + "...", key=ex):
                pred, _ = predict(ex, model, vectorizer)
                st.markdown(f"**{EMOJI[pred]} {pred.upper()}**")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Bulk CSV Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Bulk CSV Analysis" and model_loaded:
    st.markdown("## 📂 Bulk CSV Analysis")
    st.info("Upload a CSV with a column named **text**")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("❌ CSV must have a 'text' column")
        else:
            df["sentiment"] = df["text"].apply(lambda t: predict(t, model, vectorizer)[0])
            st.markdown(f"### ✅ Analyzed **{len(df)}** posts")
            st.dataframe(df[["text", "sentiment"]].head(20), use_container_width=True)

            counts = df["sentiment"].value_counts().reset_index()
            counts.columns = ["Sentiment", "Count"]

            col1, col2, col3 = st.columns(3)
            for col, label in zip([col1, col2, col3], ["positive", "negative", "neutral"]):
                count = df[df["sentiment"] == label].shape[0]
                pct   = round(count / len(df) * 100, 1)
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value" style="color:{COLOR[label]}">{pct}%</div>
                        <div class="metric-label">{EMOJI[label]} {label.capitalize()} ({count} posts)</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                fig_pie = px.pie(
                    counts, names="Sentiment", values="Count",
                    color="Sentiment",
                    color_discrete_map={"positive": "#00cc66", "negative": "#ff4b6e", "neutral": "#f0a500"},
                    title="Sentiment Distribution"
                )
                fig_pie.update_layout(paper_bgcolor=PAPER_BG, font_color=TEXT)
                st.plotly_chart(fig_pie, use_container_width=True)

            with col2:
                fig_bar = px.bar(
                    counts, x="Sentiment", y="Count",
                    color="Sentiment",
                    color_discrete_map={"positive": "#00cc66", "negative": "#ff4b6e", "neutral": "#f0a500"},
                    title="Sentiment Count"
                )
                fig_bar.update_layout(
                    paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                    font_color=TEXT, showlegend=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            csv_out = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results", csv_out, "results.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Performance" and model_loaded:
    st.markdown("## 📊 Model Performance")

    col1, col2, col3 = st.columns(3)
    for col, (label, value, color) in zip([col1, col2, col3], [
        ("Model Accuracy",  f"{report['accuracy']}%",   ACCENT),
        ("Algorithm",       "Logistic Regression",       "#00cc66"),
        ("Feature Method",  "TF-IDF (5000)",             "#f0a500"),
    ]):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{color}">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔲 Confusion Matrix")
    cm     = report["confusion_matrix"]
    labels = report["labels"]
    fig_cm = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale="Blues",
        text=cm, texttemplate="%{text}",
        textfont={"size": 18}
    ))
    fig_cm.update_layout(
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        font_color=TEXT,
        xaxis_title="Predicted", yaxis_title="Actual",
        height=400
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("### 📋 Per-Class Metrics")
    rpt  = report["report"]
    rows = []
    for label in ["positive", "negative", "neutral"]:
        rows.append({
            "Class":     label.capitalize(),
            "Precision": round(rpt[label]["precision"] * 100, 1),
            "Recall":    round(rpt[label]["recall"] * 100, 1),
            "F1-Score":  round(rpt[label]["f1-score"] * 100, 1),
            "Support":   int(rpt[label]["support"]),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)