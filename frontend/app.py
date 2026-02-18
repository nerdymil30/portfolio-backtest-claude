"""PV Backtest Engine — Streamlit Frontend."""

import streamlit as st

st.set_page_config(
    page_title="PV Backtest Engine",
    layout="wide",
)

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")
    st.info("Portfolio configuration will appear here.")

# --- Main Area ---
st.title("PV Backtest Engine")
st.markdown("Configure and run a backtest")
