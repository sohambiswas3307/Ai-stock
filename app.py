import streamlit as st
import yfinance as yf
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Stock Analyzer", page_icon="📈", layout="centered")

# =========================
# DARK THEME CSS
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 860px;
    margin: auto;
    padding-top: 2rem;
}

header, footer { visibility: hidden; }

/* App background */
.stApp {
    background: #0d1117;
}

/* Sidebar / secondary bg */
section[data-testid="stSidebar"] {
    background: #161b22;
}

/* Inputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    color: #e6edf3 !important;
}

/* Selectbox dropdown menu */
ul[data-baseweb="menu"] {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
}
li[role="option"]:hover {
    background: #1f2937 !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
    transition: all 0.2s ease;
    box-shadow: 0 0 12px rgba(56,139,253,0.25);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 0 20px rgba(56,139,253,0.45) !important;
}

/* Divider */
hr {
    border-color: #21262d !important;
    margin: 0.8rem 0 !important;
}

/* Metric / header text */
h2 {
    color: #e6edf3 !important;
    font-weight: 700 !important;
    font-size: 2.2rem !important;
}

/* Caption */
.stCaption {
    color: #8b949e !important;
}

/* Expander */
details {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    padding: 4px 12px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #58a6ff; }

/* Spinner */
.stSpinner > div { border-top-color: #58a6ff !important; }

/* Labels */
label, .stSelectbox label, .stTextInput label {
    color: #8b949e !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
</style>
""", unsafe_allow_html=True)


# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

# =========================
# INPUT
# =========================

STOCK_OPTIONS = {
    "🇮🇳 Reliance Industries": "RELIANCE.NS",
    "🇮🇳 TCS": "TCS.NS",
    "🇮🇳 Infosys": "INFY.NS",
    "🇮🇳 HDFC Bank": "HDFCBANK.NS",
    "🇮🇳 ICICI Bank": "ICICIBANK.NS",
    "🇮🇳 Wipro": "WIPRO.NS",
    "🇮🇳 Bajaj Finance": "BAJFINANCE.NS",
    "🇮🇳 Adani Ports": "ADANIPORTS.NS",
    "🇮🇳 Tata Motors": "TATAMOTORS.NS",
    "🇮🇳 SBI": "SBIN.NS",
    "🇺🇸 Apple": "AAPL",
    "🇺🇸 Microsoft": "MSFT",
    "🇺🇸 Tesla": "TSLA",
    "🇺🇸 Google": "GOOGL",
    "🇺🇸 Amazon": "AMZN",
    "🇺🇸 NVIDIA": "NVDA",
    "✏️ Custom Symbol": "__custom__",
}

stock_labels = list(STOCK_OPTIONS.keys())

col1, col2 = st.columns([3, 2])

# key= lets Streamlit own the widget state — no manual index fighting
selected_label = col1.selectbox("Stock", stock_labels, key="stock_dropdown")
selected_symbol = STOCK_OPTIONS[selected_label]

if selected_symbol == "__custom__":
    custom = col1.text_input("Enter symbol (e.g. NIFTY50.NS)", key="custom_symbol")
    active_stock = custom.strip().upper() or "RELIANCE.NS"
else:
    active_stock = selected_symbol

active_timeframe = col2.selectbox(
    "Timeframe",
    ["1 Year", "3 Years", "5 Years"],
    key="timeframe_dropdown"
)

# Map timeframe
period_map = {
    "1 Year": "1y",
    "3 Years": "3y",
    "5 Years": "5y"
}
period = period_map[active_timeframe]

st.markdown("---")



# =========================
# LOAD DATA
# =========================
with st.spinner(f"Loading data for **{active_stock}**..."):
    data = yf.download(active_stock, period=period, auto_adjust=True)

if data is None or data.empty:
    st.error("❌ Invalid stock symbol or no data available.")
    st.stop()

# Flatten MultiIndex columns returned by newer yfinance versions
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.droplevel(1)

data = data[[c for c in ['Open','High','Low','Close','Volume'] if c in data.columns]].dropna()

if len(data) < 60:
    st.error("Not enough data")
    st.stop()

# =========================
# SCALE (for prediction)
# =========================
scaled = scaler.transform(data[['Close']])

# =========================
# PREDICT
# =========================
def predict(model, data, scaler, days=7):
    out = []
    cur = data[-60:]
    for _ in range(days):
        p = model.predict(cur.reshape(1,60,1), verbose=0)
        out.append(p[0][0])
        cur = np.append(cur[1:], p, axis=0)
    return scaler.inverse_transform(np.array(out).reshape(-1,1))

pred = predict(model, scaled, scaler, 7)
pred_vals = pred.flatten()
future_dates = pd.date_range(data.index[-1], periods=8, freq='B')[1:]

# =========================
# HEADER METRICS
# =========================
price    = float(data['Close'].values[-1])
prev     = float(data['Close'].values[-2])
change   = price - prev
pct      = (change / prev) * 100
pct_pred = ((pred_vals[0] - price) / price) * 100
trend_up = pred_vals[-1] > price

color = "#3fb950" if change >= 0 else "#f85149"
arrow = "▲" if change >= 0 else "▼"

st.markdown(
    f"<h2 style='margin-bottom:0'>{arrow} ₹{price:,.2f} "
    f"<span style='font-size:1rem;color:{color}'>{change:+.2f} ({pct:+.2f}%)</span></h2>",
    unsafe_allow_html=True
)
st.caption(f"{active_stock}  ·  {active_timeframe}")

# =========================
# MOVING AVERAGES
# =========================
data = data.copy()
data['MA20'] = data['Close'].rolling(20).mean()
data['MA50'] = data['Close'].rolling(50).mean()

# =========================
# CHART — subplots: price + volume
# =========================
from plotly.subplots import make_subplots

has_volume = 'Volume' in data.columns and data['Volume'].sum() > 0
row_heights = [0.72, 0.28] if has_volume else [1]
rows = 2 if has_volume else 1

fig = make_subplots(
    rows=rows, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=row_heights
)

# — Candlestick —
fig.add_trace(go.Candlestick(
    x=data.index,
    open=data['Open'], high=data['High'],
    low=data['Low'],   close=data['Close'],
    name="Price",
    increasing_line_color="#3fb950",
    decreasing_line_color="#f85149",
    increasing_fillcolor="#3fb950",
    decreasing_fillcolor="#f85149",
), row=1, col=1)

# — MA20 —
fig.add_trace(go.Scatter(
    x=data.index, y=data['MA20'],
    line=dict(color="#f0883e", width=1.4),
    name="MA20", hovertemplate="MA20: %{y:.2f}<extra></extra>"
), row=1, col=1)

# — MA50 —
fig.add_trace(go.Scatter(
    x=data.index, y=data['MA50'],
    line=dict(color="#a371f7", width=1.4),
    name="MA50", hovertemplate="MA50: %{y:.2f}<extra></extra>"
), row=1, col=1)

# — Prediction connector (last candle → first pred) —
fig.add_trace(go.Scatter(
    x=[data.index[-1], future_dates[0]],
    y=[price, pred_vals[0]],
    line=dict(color="#58a6ff", width=1.5, dash="dot"),
    showlegend=False, hoverinfo="skip"
), row=1, col=1)

# — Prediction line —
fig.add_trace(go.Scatter(
    x=future_dates, y=pred_vals,
    mode="lines+markers",
    line=dict(color="#58a6ff", width=2.5),
    marker=dict(size=6, color="#58a6ff", symbol="circle",
                line=dict(color="#0d1117", width=1.5)),
    name="7-Day Forecast",
    fill="tozeroy",
    fillcolor="rgba(88,166,255,0.06)",
    hovertemplate="Forecast: ₹%{y:,.2f}<extra></extra>"
), row=1, col=1)

# — Shaded forecast zone —
fig.add_vrect(
    x0=str(data.index[-1].date()), x1=str(future_dates[-1].date()),
    fillcolor="rgba(88,166,255,0.05)", layer="below",
    line_width=0, row=1, col=1
)

# — Volume —
if has_volume:
    vol_colors = [
        "#3fb950" if c >= o else "#f85149"
        for c, o in zip(data['Close'], data['Open'])
    ]
    fig.add_trace(go.Bar(
        x=data.index, y=data['Volume'],
        name="Volume",
        marker_color=vol_colors,
        opacity=0.6,
        hovertemplate="Vol: %{y:,.0f}<extra></extra>"
    ), row=2, col=1)

# — Layout —
fig.update_layout(
    template="plotly_dark",
    height=520 if has_volume else 420,
    xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=10, t=10, b=10),
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    font=dict(family="Inter", color="#8b949e", size=12),
    legend=dict(
        orientation="h", yanchor="bottom", y=1.01,
        xanchor="left", x=0,
        bgcolor="rgba(22,27,34,0.8)",
        bordercolor="#30363d", borderwidth=1,
        font=dict(size=11)
    ),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#161b22", bordercolor="#30363d", font_color="#e6edf3")
)
fig.update_xaxes(gridcolor="#21262d", zeroline=False, showspikes=True, spikecolor="#30363d")
fig.update_yaxes(gridcolor="#21262d", zeroline=False, tickprefix="₹" if "." not in active_stock else "$")

st.plotly_chart(fig, use_container_width=True)

# =========================
# METRICS ROW
# =========================
col_a, col_b, col_c = st.columns(3)
col_a.metric("Current Price",  f"₹{price:,.2f}",   f"{change:+.2f}")
col_b.metric("Next Day Forecast", f"₹{pred_vals[0]:,.2f}", f"{pct_pred:+.2f}%")
col_c.metric("7-Day Outlook", "Bullish 📈" if trend_up else "Bearish 📉",
             f"₹{pred_vals[-1]:,.2f}")

# =========================
# DATA TABLE
# =========================
with st.expander("📊 Show Raw Data"):
    st.dataframe(data[['Open','High','Low','Close']].tail(15), use_container_width=True)

if __name__ == "__main__":
    import os
    import sys
    import subprocess
    import streamlit.runtime as st_runtime

    if st_runtime.exists():
        pass
    else:
        print("========================================")
        print("Starting Streamlit Application...")
        print("========================================")
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        venv_python = os.path.join(base_dir, "venv", "Scripts", "python.exe")
        executable = venv_python if os.path.exists(venv_python) else sys.executable
        
        try:
            # We explicitly run python.exe -m streamlit instead of relying on cli invocation which can deadlock stdout reading.
            subprocess.run([executable, "-m", "streamlit", "run", __file__, "--server.port", "8501"])
        except Exception as e:
            print(f"Failed to run Streamlit: {e}")

