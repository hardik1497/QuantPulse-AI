"""Streamlit frontend for AI-ROBO-ADVISOR."""

import pandas as pd
import streamlit as st
from local_app import MODEL_PARAMS, TICKER_DATA, recommend

st.set_page_config(page_title="AI Robo Advisor", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
      .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #172554 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 1.25rem;
      }
      .hero h1 { margin: 0; font-size: 2rem; color: #f8fafc; }
      .hero p { margin: 0.35rem 0 0; color: #94a3b8; font-size: 0.95rem; }
      .signal-card {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        margin: 0.75rem 0 1rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
      }
      .signal-buy { background: rgba(20, 83, 45, 0.35); border-color: rgba(74, 222, 128, 0.4); }
      .signal-hold { background: rgba(124, 45, 18, 0.35); border-color: rgba(251, 146, 60, 0.4); }
      .signal-title { font-size: 1.15rem; font-weight: 700; margin-bottom: 0.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>📈 AI Robo Advisor</h1>
      <p>Serverless-ready ML stock signal &amp; explanation engine powered by Logistic Regression</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tickers = sorted(TICKER_DATA.keys())

with st.sidebar:
    st.header("Controls")
    selected = st.selectbox(
        "Stock Ticker",
        tickers,
        format_func=lambda t: f"{t}  •  ${TICKER_DATA[t]['close']}",
    )
    st.caption(f"Latest data: **{TICKER_DATA[selected]['date']}**")
    st.divider()
    st.markdown("**Model:** Logistic Regression (`model_params.json`)")
    st.markdown("**Universe:** Top 50 US Equities")

info = TICKER_DATA[selected]
result = recommend(selected, info["features"])
is_buy = result["recommendation"] == "BUY"
ret_1d, sma_10, sma_30, vol_10, mom_10 = result["features"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Last Close", f"${info['close']:.2f}", f"{ret_1d:+.2%} (1d)")
m2.metric("Signal", result["recommendation"])
m3.metric("Probability Up", f"{result['probability_up']:.1%}")
m4.metric("10-Day Momentum", f"{mom_10:+.2f}")

card_cls = "signal-buy" if is_buy else "signal-hold"
emoji = "🟢" if is_buy else "🟠"
st.markdown(
    f"""
    <div class="signal-card {card_cls}">
      <div class="signal-title">{emoji} {result['ticker']} — {result['recommendation']} ({result['probability_up']:.1%} confidence)</div>
      <div>{result['explanation']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_chart, col_feat = st.columns([3, 2])

with col_chart:
    st.subheader("Recent 60-Day Close Price")
    hist_df = pd.DataFrame({"Close ($)": info["history"]})
    st.line_chart(hist_df, height=280, use_container_width=True)

with col_feat:
    st.subheader("Model Features")
    feat_df = pd.DataFrame(
        {"Feature": MODEL_PARAMS["feature_order"], "Value": result["features"]}
    )
    st.dataframe(feat_df, hide_index=True, use_container_width=True, height=280)
